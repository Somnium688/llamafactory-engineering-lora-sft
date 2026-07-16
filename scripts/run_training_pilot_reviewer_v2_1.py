#!/usr/bin/env python3
"""Independently review V2.1 pilot candidates through a distinct JSON-mode model."""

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
    PILOT_DIR,
    REPORT_DIR,
    append_jsonl_fsync,
    distinct_model_ids,
    endpoint_from_base_url,
    ensure_unique_ids,
    load_jsonl,
    model_call,
    utc_now,
    validate_candidate_schema,
    validate_reviewer_score,
    verify_generation_preflight,
    write_json_atomic,
)


CANDIDATES_PATH = PILOT_DIR / "pilot_candidates.jsonl"
SCORES_PATH = REPORT_DIR / "reviewer_scores.jsonl"
RAW_PATH = REPORT_DIR / "reviewer_raw.jsonl"
METADATA_PATH = REPORT_DIR / "reviewer_run_metadata.json"

SYSTEM_PROMPT = """You are an independent technical reviewer of one synthetic engineering training candidate. Do not assume its answer is correct. Check instruction clarity, input sufficiency, technical correctness, rubric atomicity, target-format validity, evidence boundaries, unsupported thresholds/APIs/registers/version claims, unsafe commands, and template risk. You are not performing human review or certification. Return exactly one strict JSON object and no Markdown."""

PROMPT_TEMPLATE = """Review this candidate independently. No generator rationale, evaluation reference, evaluation neighbor text, or other candidate review is present.

{candidate}

Return exactly:
{{
  "id": "candidate id",
  "technical_status": "pass|revise|reject|uncertain",
  "instruction_quality": "pass|revise",
  "input_quality": "pass|revise",
  "output_correctness": "pass|revise|reject|uncertain",
  "rubric_quality": "pass|revise|reject",
  "format_quality": "pass|revise",
  "evidence_boundary_quality": "pass|revise|reject",
  "template_risk": "low|medium|high",
  "issue_summary": "concise evidence-based issue summary",
  "recommended_action": "review action only; do not rewrite the candidate",
  "confidence": "low|medium|high"
}}

Do not reject merely because wording differs from a familiar template. Do not silently repair the candidate."""


def reviewer_view(candidate: dict[str, Any]) -> dict[str, Any]:
    view = {key: value for key, value in candidate.items() if key != "quality_metadata"}
    provenance = dict(view.get("provenance", {}))
    provenance.pop("generated_by", None)
    provenance.pop("generated_at", None)
    view["provenance"] = provenance
    return view


def reviewer_prompt(candidate: dict[str, Any]) -> str:
    return PROMPT_TEMPLATE.format(candidate=json.dumps(reviewer_view(candidate), ensure_ascii=False, indent=2))


def execute_reviews(
    candidates: list[dict[str, Any]],
    *,
    raw_path: Path,
    scores_path: Path,
    metadata_path: Path,
    base_url: str,
    api_key: str,
    generator_model: str,
    reviewer_model: str,
) -> dict[str, Any]:
    preflight = verify_generation_preflight()
    distinct_model_ids(generator_model, reviewer_model)
    ensure_unique_ids(candidates)
    for row in candidates:
        errors = validate_candidate_schema(row)
        if errors:
            raise ValueError("candidate input is invalid: " + "; ".join(errors))
    existing = load_jsonl(scores_path)
    ensure_unique_ids(existing)
    expected_ids = {row["id"] for row in candidates}
    for score in existing:
        if score["id"] not in expected_ids:
            raise ValueError("review checkpoint contains an unknown id")
        validate_reviewer_score(score, score["id"])
    completed = {row["id"] for row in existing}
    metadata = {
        "schema_version": "v2_1_1b_reviewer",
        "status": "running",
        "started_at": utc_now(),
        "completed_at": None,
        "candidate_target": len(candidates),
        "completed_count": len(completed),
        "reviewer_model": reviewer_model,
        "generator_model": generator_model,
        "generator_model_distinct": True,
        "temperature": 0,
        "max_tokens": 2600,
        "max_retries": 3,
        "json_mode": True,
        "preflight": preflight,
    }
    write_json_atomic(metadata_path, metadata)
    endpoint = endpoint_from_base_url(base_url)
    try:
        for candidate in candidates:
            sample_id = candidate["id"]
            if sample_id in completed:
                continue
            def validate_score(value: dict[str, Any], expected_id: str = sample_id) -> dict[str, Any]:
                validate_reviewer_score(value, expected_id)
                return value

            model_value = model_call(
                item_id=sample_id,
                model=reviewer_model,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=reviewer_prompt(candidate),
                temperature=0,
                max_tokens=2600,
                endpoint=endpoint,
                api_key=api_key,
                raw_path=raw_path,
                response_validator=validate_score,
            )
            append_jsonl_fsync(scores_path, model_value)
            completed.add(sample_id)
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
    parser.add_argument("--candidates", type=Path, default=CANDIDATES_PATH)
    parser.add_argument("--raw-output", type=Path, default=RAW_PATH)
    parser.add_argument("--scores-output", type=Path, default=SCORES_PATH)
    parser.add_argument("--metadata-output", type=Path, default=METADATA_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    candidates = load_jsonl(args.candidates)
    if len(candidates) != 120:
        raise ValueError(f"review requires exactly 120 candidates, got {len(candidates)}")
    runtime = {
        "base_url": os.environ.get("DATA_GEN_BASE_URL", ""),
        "api_key": os.environ.get("DATA_GEN_API_KEY", ""),
        "generator_model": os.environ.get("DATA_GENERATOR_MODEL", ""),
        "reviewer_model": os.environ.get("DATA_REVIEWER_MODEL", ""),
    }
    missing = [name for name, value in runtime.items() if not value]
    if missing:
        raise ValueError("missing runtime environment: " + ", ".join(missing))
    execute_reviews(candidates, raw_path=args.raw_output, scores_path=args.scores_output, metadata_path=args.metadata_output, **runtime)
    print("review_status=complete candidates=120")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
