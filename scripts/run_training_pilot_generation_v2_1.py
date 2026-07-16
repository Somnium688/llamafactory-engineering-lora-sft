#!/usr/bin/env python3
"""Generate V2.1 pilot candidates one at a time through a JSON-mode API."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.training_pilot_common_v2_1 import (
    AUDIT_PATH,
    BLUEPRINT_PATH,
    PILOT_DIR,
    REPORT_DIR,
    ROOT,
    append_jsonl_fsync,
    distinct_model_ids,
    endpoint_from_base_url,
    ensure_unique_ids,
    load_json,
    load_jsonl,
    model_call,
    sha256_file,
    sha256_text,
    utc_now,
    validate_candidate_schema,
    verify_generation_preflight,
    write_json_atomic,
)


RAW_PATH = PILOT_DIR / "pilot_candidates_raw.jsonl"
CANDIDATES_PATH = PILOT_DIR / "pilot_candidates.jsonl"
METADATA_PATH = REPORT_DIR / "generation_run_metadata.json"
SMOKE_METADATA_PATH = REPORT_DIR / "smoke/smoke_run_metadata.json"

SYSTEM_PROMPT = """You design one original engineering instruction-tuning candidate from an abstract blueprint. Do not recall, imitate, request, or mention any evaluation set. The blueprint contains no evaluation text. Create a self-contained synthetic or properly sourced technical task. Do not invent undocumented thresholds, registers, APIs, version behavior, or hidden facts. Never emit destructive unconditional deletion commands. Return exactly one strict JSON object and no Markdown outside JSON."""

PROMPT_TEMPLATE = """Create exactly one candidate for this abstract blueprint:
{blueprint}

Return exactly these substantive fields:
{{
  "id": "must exactly equal blueprint candidate_id",
  "instruction": "non-empty",
  "input": "use non-empty evidence unless this is explicitly a concept explanation",
  "output": "concise complete reference answer",
  "rubric": {{
    "required_concepts": [{{"name": "one atomic concept", "any_of": ["true synonyms only"]}}],
    "optional_concepts": [],
    "forbidden_claims": [],
    "expected_format": {{"type": "free_text|json|steps|checklist|fixed_fields", "min_items": 0, "required_fields": []}},
    "should_abstain": false,
    "scoring_notes": ""
  }},
  "provenance": {{
    "source_type": "synthetic|official_documentation|project_case",
    "source_locator": "required for non-synthetic sources, otherwise empty",
    "synthetic_design_note": "required for synthetic sources, otherwise empty",
    "license_note": "usage or license basis"
  }}
}}

For insufficient_information, should_abstain must be true and the output must identify the missing evidence, why it matters, and a safe next action. For every other primary category it must be false. For structured_output, expected_format.type must exactly equal the blueprint output type, output must be valid in that format, and JSON/fixed_fields tasks must declare at least one required field. Required concepts must be independently scorable and each any_of list must contain only genuine synonymous expressions. The answer must distinguish known evidence, hypotheses, a minimum validation, and its conclusion boundary using a natural organization rather than fixed repeated headings."""


def generation_prompt(blueprint: dict[str, Any]) -> str:
    return PROMPT_TEMPLATE.format(blueprint=json.dumps(blueprint, ensure_ascii=False, indent=2))


def normalize_candidate(model_value: dict[str, Any], blueprint: dict[str, Any], model: str) -> dict[str, Any]:
    allowed = {"id", "instruction", "input", "output", "rubric", "provenance"}
    if set(model_value) != allowed:
        raise ValueError("generator response fields are invalid")
    if model_value.get("id") != blueprint["candidate_id"]:
        raise ValueError("generator returned an incorrect candidate id")
    provenance = model_value.get("provenance")
    expected_provenance = {"source_type", "source_locator", "synthetic_design_note", "license_note"}
    if not isinstance(provenance, dict) or set(provenance) != expected_provenance:
        raise ValueError("generator provenance fields are invalid")
    prompt = generation_prompt(blueprint)
    candidate = {
        "id": model_value["id"],
        "dataset_version": "engineering_train_v2_1_pilot",
        "domain": blueprint["domain"],
        "primary_category": blueprint["primary_category"],
        "task_type": blueprint["task_type"],
        "difficulty": blueprint["difficulty"],
        "scenario_family_id": blueprint["scenario_family_id"],
        "instruction": model_value["instruction"],
        "input": model_value["input"],
        "output": model_value["output"],
        "rubric": model_value["rubric"],
        "provenance": {
            **provenance,
            "generated_by": model,
            "generated_at": utc_now(),
        },
        "quality_metadata": {
            "generation_prompt_sha256": sha256_text(SYSTEM_PROMPT + "\n" + prompt),
            "generator_model": model,
            "review_status": "pending",
            "technical_review_status": "pending",
            "leakage_status": "pending",
        },
    }
    errors = validate_candidate_schema(candidate, blueprint)
    expected_abstain = blueprint["primary_category"] == "insufficient_information"
    if candidate.get("rubric", {}).get("should_abstain") is not expected_abstain:
        errors.append(f"{candidate['id']}: should_abstain does not match primary category")
    if errors:
        raise ValueError("; ".join(errors))
    return candidate


def _validate_resume(rows: list[dict[str, Any]], blueprint: list[dict[str, Any]]) -> set[str]:
    ensure_unique_ids(rows)
    by_id = {row["candidate_id"]: row for row in blueprint}
    for row in rows:
        expected = by_id.get(row.get("id"))
        if expected is None:
            raise ValueError("candidate checkpoint contains an unknown id")
        errors = validate_candidate_schema(row, expected)
        if errors:
            raise ValueError("invalid candidate checkpoint: " + "; ".join(errors))
    return {row["id"] for row in rows}


def execute_generation(
    blueprint: list[dict[str, Any]],
    *,
    raw_path: Path,
    candidates_path: Path,
    metadata_path: Path,
    base_url: str,
    api_key: str,
    generator_model: str,
    reviewer_model: str,
    require_smoke: bool,
) -> dict[str, Any]:
    preflight = verify_generation_preflight()
    distinct_model_ids(generator_model, reviewer_model)
    if require_smoke:
        smoke = load_json(SMOKE_METADATA_PATH)
        if smoke.get("status") != "pass":
            raise ValueError("smoke gate has not passed")
    ensure_unique_ids(blueprint, "candidate_id")
    completed = _validate_resume(load_jsonl(candidates_path), blueprint)
    metadata = {
        "schema_version": "v2_1_1b_generation",
        "status": "running",
        "started_at": utc_now(),
        "completed_at": None,
        "candidate_target": len(blueprint),
        "completed_count": len(completed),
        "generator_model": generator_model,
        "reviewer_model": reviewer_model,
        "reviewer_model_distinct": True,
        "temperature": 0.4,
        "max_tokens": 2600,
        "max_retries": 3,
        "json_mode": True,
        "one_record_per_call": True,
        "preflight": preflight,
    }
    write_json_atomic(metadata_path, metadata)
    endpoint = endpoint_from_base_url(base_url)
    try:
        for item in blueprint:
            candidate_id = item["candidate_id"]
            if candidate_id in completed:
                continue
            prompt = generation_prompt(item)
            candidate = model_call(
                item_id=candidate_id,
                model=generator_model,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=0.4,
                max_tokens=2600,
                endpoint=endpoint,
                api_key=api_key,
                raw_path=raw_path,
                response_validator=lambda value, blueprint_item=item: normalize_candidate(value, blueprint_item, generator_model),
            )
            append_jsonl_fsync(candidates_path, candidate)
            completed.add(candidate_id)
            metadata["completed_count"] = len(completed)
            write_json_atomic(metadata_path, metadata)
    except Exception as exc:
        metadata["status"] = "failed"
        metadata["completed_at"] = utc_now()
        metadata["error"] = str(exc).replace(api_key, "[REDACTED]") if api_key else str(exc)
        write_json_atomic(metadata_path, metadata)
        raise
    metadata["status"] = "complete"
    metadata["completed_at"] = utc_now()
    write_json_atomic(metadata_path, metadata)
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, default=BLUEPRINT_PATH)
    parser.add_argument("--raw-output", type=Path, default=RAW_PATH)
    parser.add_argument("--candidate-output", type=Path, default=CANDIDATES_PATH)
    parser.add_argument("--metadata-output", type=Path, default=METADATA_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if load_json(AUDIT_PATH).get("status") != "pass":
        raise ValueError("generation input audit has not passed")
    if sha256_file(args.blueprint) != load_json(AUDIT_PATH).get("blueprint_sha256"):
        raise ValueError("blueprint hash differs from the audited blueprint")
    runtime = {
        "base_url": os.environ.get("DATA_GEN_BASE_URL", ""),
        "api_key": os.environ.get("DATA_GEN_API_KEY", ""),
        "generator_model": os.environ.get("DATA_GENERATOR_MODEL", ""),
        "reviewer_model": os.environ.get("DATA_REVIEWER_MODEL", ""),
    }
    missing = [name for name, value in runtime.items() if not value]
    if missing:
        raise ValueError("missing runtime environment: " + ", ".join(missing))
    blueprint = load_json(args.blueprint)
    execute_generation(
        blueprint,
        raw_path=args.raw_output,
        candidates_path=args.candidate_output,
        metadata_path=args.metadata_output,
        **runtime,
        require_smoke=True,
    )
    print(f"generation_status=complete candidates={len(blueprint)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
