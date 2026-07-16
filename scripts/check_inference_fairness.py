#!/usr/bin/env python3
"""Check Base/LoRA experimental parity without scoring response quality."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_model_inference import (
    FORBIDDEN_RESULT_FIELDS,
    REQUIRED_RESULT_FIELDS,
    load_jsonl_strict,
)
from src.evaluation.inference_contract import (
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS,
    GENERATION_CONFIG,
    HOLDOUT_SCORING_POLICY,
    PRIMARY_HOLDOUT_POLICY,
    SECONDARY_HOLDOUT_POLICY,
    adapter_weights_sha256,
    sha256_file,
    sha256_json,
)
from src.evaluation.prompt_builder import (
    FORBIDDEN_SOURCE_FIELDS,
    MESSAGE_ROLES,
    MODEL_SOURCE_FIELDS,
    build_prompt,
)


def _duplicate_ids(rows: list[dict[str, Any]]) -> list[str]:
    ids = [row.get("sample_id") for row in rows]
    return sorted({str(sample_id) for sample_id in ids if ids.count(sample_id) > 1})


def _track_from_dataset(dataset_records: list[dict[str, Any]]) -> str:
    tracks = {item.get("evaluation_track") for item in dataset_records}
    if tracks == {"domain_coverage"}:
        return "coverage"
    if tracks == {"held_out_generalization"}:
        return "holdout"
    raise ValueError("dataset track is not uniquely coverage or holdout")


def validate_fairness(
    base_rows: list[dict[str, Any]],
    lora_rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    dataset_records: list[dict[str, Any]],
    expected_ids: list[str] | None = None,
    *,
    dataset_path: Path | None = None,
) -> list[str]:
    errors: list[str] = []
    try:
        track = _track_from_dataset(dataset_records)
    except ValueError as exc:
        return [str(exc)]
    common = metadata.get("common", {})
    track_contract = common.get("datasets", {}).get(track, {})
    # Compatibility with unit fixtures is intentionally narrow and does not
    # weaken real-run checks because production metadata always has datasets.
    expected = expected_ids or list(track_contract.get("sample_ids", common.get("sample_ids", [])))
    base_ids = [row.get("sample_id") for row in base_rows]
    lora_ids = [row.get("sample_id") for row in lora_rows]

    for label, rows, ids in (("base", base_rows, base_ids), ("lora", lora_rows, lora_ids)):
        duplicates = _duplicate_ids(rows)
        if duplicates:
            errors.append(f"{label}: duplicate sample ids: {', '.join(duplicates)}")
        missing = [sample_id for sample_id in expected if sample_id not in ids]
        extras = [sample_id for sample_id in ids if sample_id not in expected]
        if missing:
            errors.append(f"{label}: missing sample ids: {', '.join(missing)}")
        if extras:
            errors.append(f"{label}: unexpected sample ids: {', '.join(str(value) for value in extras)}")
        for row in rows:
            sample_id = row.get("sample_id", "<unknown>")
            missing_fields = REQUIRED_RESULT_FIELDS - set(row)
            leaked_fields = FORBIDDEN_RESULT_FIELDS & set(row)
            if missing_fields:
                errors.append(f"{label}:{sample_id}: required result fields missing")
            if leaked_fields:
                errors.append(f"{label}:{sample_id}: reference/rubric result-field leakage")
            if row.get("variant") != label:
                errors.append(f"{label}:{sample_id}: variant label mismatch")
            if row.get("dataset_track") != track:
                errors.append(f"{label}:{sample_id}: dataset track mismatch")
            response = row.get("response")
            if not isinstance(response, str) or not response.strip():
                errors.append(f"{label}:{sample_id}: response is empty")
            elif row.get("response_sha256") != hashlib.sha256(response.encode("utf-8")).hexdigest():
                errors.append(f"{label}:{sample_id}: response SHA-256 mismatch")
            if row.get("error") is not None:
                errors.append(f"{label}:{sample_id}: inference error: {row.get('error')}")
            if row.get("termination_reason") not in {"eos", "max_new_tokens"}:
                errors.append(f"{label}:{sample_id}: invalid successful termination")
    if base_ids != lora_ids:
        errors.append("Base/LoRA sample id order differs")
    if base_ids != expected or lora_ids != expected:
        errors.append("result sample order does not match the fixed expected order")
    if [row.get("prompt_sha256") for row in base_rows] != [row.get("prompt_sha256") for row in lora_rows]:
        errors.append("Base/LoRA prompt SHA-256 sequence differs")

    dataset_by_id = {item.get("id"): item for item in dataset_records}
    if len(dataset_by_id) != len(dataset_records):
        errors.append("dataset contains duplicate sample ids")
    for row in base_rows + lora_rows:
        sample = dataset_by_id.get(row.get("sample_id"))
        if sample is not None and row.get("prompt_sha256") != build_prompt(sample)[2]:
            errors.append(f"{row.get('variant')}:{row.get('sample_id')}: prompt hash is not from instruction/input")

    if common.get("base_model_id") != BASE_MODEL_ID:
        errors.append("base model name differs from the fixed model")
    if common.get("base_model_revision") != BASE_MODEL_REVISION:
        errors.append("base model revision differs from the fixed revision")
    if common.get("tokenizer_id") != BASE_MODEL_ID or common.get("tokenizer_revision") != BASE_MODEL_REVISION:
        errors.append("tokenizer identity/revision differs from the fixed Base tokenizer")
    if common.get("message_roles") != list(MESSAGE_ROLES):
        errors.append("chat messages are not user-only")
    if common.get("prompt_source_fields") != list(MODEL_SOURCE_FIELDS):
        errors.append("prompt source fields are not exactly instruction/input")
    if set(common.get("prompt_source_fields", [])) & FORBIDDEN_SOURCE_FIELDS:
        errors.append("reference/rubric field injection detected")
    if common.get("generation_config") != GENERATION_CONFIG:
        errors.append("generation config differs from the frozen contract")
    if common.get("generation_config_sha256") != sha256_json(GENERATION_CONFIG):
        errors.append("generation config SHA-256 mismatch")
    if common.get("generation_calibration_exposed_sample_ids") != list(GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS):
        errors.append("generation calibration exposed sample ids mismatch")
    if common.get("primary_holdout_policy") != PRIMARY_HOLDOUT_POLICY:
        errors.append("primary holdout policy mismatch")
    if common.get("secondary_holdout_policy") != SECONDARY_HOLDOUT_POLICY:
        errors.append("secondary holdout policy mismatch")
    if common.get("holdout_scoring_policy") != HOLDOUT_SCORING_POLICY:
        errors.append("holdout scoring policy mismatch")
    if not isinstance(common.get("chat_template_sha256"), str) or len(common["chat_template_sha256"]) != 64:
        errors.append("chat template fingerprint is missing")
    if not isinstance(common.get("max_input_tokens"), int) or common["max_input_tokens"] < 1:
        errors.append("max input length is missing or invalid")
    if common.get("local_files_only") is not True:
        errors.append("local-files-only constraint is not enabled")
    if common.get("offline_environment") != {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
    }:
        errors.append("offline environment is incomplete")
    if common.get("adapter_sha256") != adapter_weights_sha256():
        errors.append("fixed Adapter SHA-256 mismatch")
    if dataset_path is not None and track_contract.get("dataset_file_sha256") != sha256_file(dataset_path):
        errors.append("dataset SHA-256 differs from metadata")

    variants = metadata.get("variants", {})
    base_meta = variants.get("base", {})
    lora_meta = variants.get("lora", {})
    if not base_meta or not lora_meta:
        errors.append("Base or LoRA run metadata is missing")
    else:
        if base_meta.get("process_id") == lora_meta.get("process_id"):
            errors.append("Base and LoRA were not run in independent processes")
        if base_meta.get("device_type") != lora_meta.get("device_type") or base_meta.get("device_type") != common.get("device_type"):
            errors.append("Base/LoRA device type differs")
        if base_meta.get("dtype") != lora_meta.get("dtype") or base_meta.get("dtype") != common.get("dtype"):
            errors.append("Base/LoRA dtype differs")
        if base_meta.get("adapter_loaded") is not False or base_meta.get("adapter_sha256") is not None:
            errors.append("Base unexpectedly loaded an Adapter")
        if lora_meta.get("adapter_loaded") is not True or lora_meta.get("adapter_sha256") != adapter_weights_sha256():
            errors.append("LoRA did not load the fixed Adapter SHA-256")
        if any("PeftModel" in step for step in base_meta.get("load_plan", [])):
            errors.append("Base load plan contains PeftModel")
        if not any("PeftModel" in step for step in lora_meta.get("load_plan", [])):
            errors.append("LoRA load plan does not contain PeftModel")
        if base_meta.get("load_status") != "success" or lora_meta.get("load_status") != "success":
            errors.append("Base or LoRA model load did not succeed")
    return errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--expected-sample-ids", nargs="+")
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        base_rows = load_jsonl_strict(args.base)
        lora_rows = load_jsonl_strict(args.lora)
        metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
        dataset_records = json.loads(args.dataset.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or not isinstance(dataset_records, list):
            raise ValueError("metadata must be an object and dataset must be an array")
        errors = validate_fairness(
            base_rows,
            lora_rows,
            metadata,
            dataset_records,
            args.expected_sample_ids,
            dataset_path=args.dataset,
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        print(f"[FAIL] fairness input: {exc}", file=sys.stderr)
        return 2
    report = {
        "status": "pass" if not errors else "fail",
        "checks_only_experimental_conditions": True,
        "response_quality_compared": False,
        "dataset_track": _track_from_dataset(dataset_records),
        "base_count": len(base_rows),
        "lora_count": len(lora_rows),
        "prompt_sha256_match": [row.get("prompt_sha256") for row in base_rows]
        == [row.get("prompt_sha256") for row in lora_rows],
        "errors": errors,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.report.with_name(args.report.name + ".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
