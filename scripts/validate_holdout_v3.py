#!/usr/bin/env python3
"""Validate the V2.1 Holdout V3 draft without mutating frozen V2 data."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.validate_eval_dataset import (
    compare_with_train,
    find_duplicate_errors,
    load_json_array,
    normalize_text,
    prompt_text,
    sha256_file,
    validate_reference_details,
    validate_rubric_quality,
    validate_sample_schema,
    validate_score_components,
)


DEFAULT_DRAFT = ROOT / "data/evaluation/engineering_eval_holdout_v3_draft.json"
DEFAULT_TRAIN = ROOT / "data/engineering_train.json"
DEFAULT_V2 = (
    ROOT / "data/evaluation/engineering_eval_coverage_v2.json",
    ROOT / "data/evaluation/engineering_eval_holdout_v2.json",
)
DEFAULT_REPORT = ROOT / "reports/v2_1/holdout_v3_validation.json"
DEFAULT_SIMILARITY = ROOT / "reports/v2_1/holdout_v3_similarity_review.csv"

EXPECTED_DOMAINS = {
    "agent_langgraph": 4,
    "general_engineering": 4,
    "lora_sft": 4,
    "python_git_environment": 4,
    "rag": 4,
    "wireless_80211b": 4,
}


def compare_with_v2(
    v2_records: list[dict[str, Any]], v3_records: list[dict[str, Any]]
) -> tuple[list[str], list[dict[str, Any]], int, int]:
    """Detect exact and character-level near duplicates against both frozen V2 sets."""
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    v2_raw = [prompt_text(item) for item in v2_records]
    v2_normalized = [normalize_text(value) for value in v2_raw]
    raw_to_id = {raw: str(item.get("id", "?")) for raw, item in zip(v2_raw, v2_records)}
    normalized_to_id = {
        normalized: str(item.get("id", "?"))
        for normalized, item in zip(v2_normalized, v2_records)
    }
    high_count = 0
    review_count = 0

    for record in v3_records:
        sample_id = str(record.get("id", "?"))
        raw = prompt_text(record)
        normalized = normalize_text(raw)
        if raw in raw_to_id:
            errors.append(f"{sample_id}: exact instruction+input duplicate with V2 {raw_to_id[raw]}")
        if normalized in normalized_to_id:
            errors.append(
                f"{sample_id}: normalized instruction+input duplicate with V2 "
                f"{normalized_to_id[normalized]}"
            )

        best_index = -1
        best_score = -1.0
        for index, candidate in enumerate(v2_normalized):
            score = SequenceMatcher(None, normalized, candidate, autojunk=False).ratio()
            if score > best_score:
                best_index = index
                best_score = score
        if best_score >= 0.85:
            high_count += 1
            errors.append(f"{sample_id}: similarity with V2 is {best_score:.4f} >= 0.85")
        elif best_score >= 0.70:
            review_count += 1
        nearest = v2_records[best_index] if best_index >= 0 else {}
        rows.append(
            {
                "test_id": sample_id,
                "nearest_v2_id": nearest.get("id", ""),
                "nearest_v2_instruction": nearest.get("instruction", ""),
                "similarity": round(best_score, 6),
                "review_status": "pending_manual_review",
                "reviewer_notes": "",
            }
        )
    return errors, rows, high_count, review_count


def validate_holdout_v3(
    records: list[dict[str, Any]],
    train: list[dict[str, Any]],
    v2_records: list[dict[str, Any]],
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    schema_errors: list[str] = []
    reference_content_errors: list[str] = []
    format_errors: list[str] = []
    rubric_quality_errors: list[str] = []
    score_component_errors: list[str] = []
    train_labels = {
        f"T{index:03d} {item.get('instruction', '')}"
        for index, item in enumerate(train, start=1)
    }
    v2_ids = {str(item.get("id", "")) for item in v2_records}

    ids = [item.get("id") for item in records]
    duplicate_ids = sorted(str(value) for value, count in Counter(ids).items() if count > 1)
    if duplicate_ids:
        errors.append("V3 duplicate ids: " + ", ".join(duplicate_ids))

    for index, item in enumerate(records):
        sample_id = str(item.get("id", f"index[{index}]"))
        schema_errors.extend(validate_sample_schema(item, index))
        content, formatting = validate_reference_details(item, index)
        reference_content_errors.extend(content)
        format_errors.extend(formatting)
        quality_errors, quality_warnings = validate_rubric_quality(item, index)
        rubric_quality_errors.extend(quality_errors)
        warnings.extend(quality_warnings)
        score_component_errors.extend(validate_score_components(item, index, required=True))

        if item.get("status") != "draft_for_review":
            errors.append(f"{sample_id}: status must be draft_for_review")
        if item.get("evaluation_track") != "held_out_generalization_v3":
            errors.append(f"{sample_id}: evaluation_track must be held_out_generalization_v3")
        note = item.get("unique_scenario_note")
        if not isinstance(note, str) or not note.strip():
            errors.append(f"{sample_id}: unique_scenario_note is missing")

        leakage = item.get("leakage_review")
        if not isinstance(leakage, dict):
            errors.append(f"{sample_id}: leakage_review is missing")
        else:
            if leakage.get("risk") not in {"low", "medium", "high"}:
                errors.append(f"{sample_id}: leakage_review.risk is invalid")
            for key, upper in (("nearest_train_items", 3), ("nearest_v2_items", 4)):
                values = leakage.get(key)
                if not isinstance(values, list) or not (1 <= len(values) <= upper) or not all(
                    isinstance(value, str) and value.strip() for value in values
                ):
                    errors.append(f"{sample_id}: {key} must contain 1 to {upper} strings")
            nearest_train = leakage.get("nearest_train_items", [])
            if isinstance(nearest_train, list):
                for value in nearest_train:
                    if isinstance(value, str) and value not in train_labels:
                        errors.append(f"{sample_id}: nearest_train_items entry does not exist: {value}")
            nearest_v2 = leakage.get("nearest_v2_items", [])
            if isinstance(nearest_v2, list):
                for value in nearest_v2:
                    if isinstance(value, str) and value not in v2_ids:
                        errors.append(f"{sample_id}: nearest_v2_items id does not exist: {value}")
            if not isinstance(leakage.get("reason"), str) or not leakage["reason"].strip():
                errors.append(f"{sample_id}: leakage_review.reason is missing")

        review = item.get("technical_reference_review")
        if not isinstance(review, dict):
            errors.append(f"{sample_id}: technical_reference_review is missing")
        else:
            if review.get("status") != "self_checked":
                errors.append(f"{sample_id}: technical reference status must be self_checked")
            basis = review.get("basis")
            if not isinstance(basis, list) or len(basis) < 2 or not all(
                isinstance(value, str) and value.strip() for value in basis
            ):
                errors.append(f"{sample_id}: technical reference basis must contain at least 2 items")
            limitations = review.get("limitations")
            if not isinstance(limitations, list) or not all(
                isinstance(value, str) and value.strip() for value in limitations
            ):
                errors.append(f"{sample_id}: technical reference limitations must be a string list")

        required = item.get("rubric", {}).get("required_concepts", [])
        if not isinstance(required, list) or not (2 <= len(required) <= 6):
            errors.append(f"{sample_id}: required_concepts count must be between 2 and 6")

    errors.extend(schema_errors)
    errors.extend(reference_content_errors)
    errors.extend(format_errors)
    errors.extend(rubric_quality_errors)
    errors.extend(score_component_errors)
    errors.extend(find_duplicate_errors(records, label="V3"))

    domain_distribution = dict(sorted(Counter(item.get("domain") for item in records).items()))
    task_distribution = dict(sorted(Counter(item.get("task_type") for item in records).items()))
    difficulty_distribution = dict(sorted(Counter(item.get("difficulty") for item in records).items()))
    non_empty_input_count = sum(bool(str(item.get("input", "")).strip()) for item in records)
    log_config_count = sum(
        item.get("task_type") in {"log_analysis", "command_config_explanation"}
        for item in records
    )
    abstention_count = sum(item.get("rubric", {}).get("should_abstain") is True for item in records)
    structured_count = sum(item.get("task_type") == "structured_output" for item in records)
    risk_distribution = Counter(
        item.get("leakage_review", {}).get("risk")
        for item in records
        if isinstance(item.get("leakage_review"), dict)
    )

    if len(records) != 24:
        errors.append(f"V3 sample count must be 24, got {len(records)}")
    if domain_distribution != EXPECTED_DOMAINS:
        errors.append(f"V3 domain distribution mismatch: {domain_distribution}")
    if non_empty_input_count < 20:
        errors.append(f"V3 non-empty input count must be at least 20, got {non_empty_input_count}")
    if log_config_count < 8:
        errors.append(f"V3 log/config count must be at least 8, got {log_config_count}")
    if abstention_count != 4:
        errors.append(f"V3 abstention count must be 4, got {abstention_count}")
    if structured_count != 4:
        errors.append(f"V3 structured output count must be 4, got {structured_count}")
    if risk_distribution.get("high", 0) != 0:
        errors.append(f"V3 high leakage must be 0, got {risk_distribution.get('high', 0)}")
    if risk_distribution.get("medium", 0) > 8:
        errors.append(f"V3 medium leakage must be <= 8, got {risk_distribution.get('medium', 0)}")
    if risk_distribution.get("low", 0) < 16:
        errors.append(f"V3 low leakage must be >= 16, got {risk_distribution.get('low', 0)}")

    train_errors, train_rows, train_high, train_review = compare_with_train(train, records)
    errors.extend(train_errors)
    v2_errors, v2_rows, v2_high, v2_review = compare_with_v2(v2_records, records)
    errors.extend(v2_errors)
    warnings.extend(
        f"{row['test_id']}: train similarity {row['similarity']:.4f} requires manual review"
        for row in train_rows
        if 0.70 <= row["similarity"] < 0.85
    )
    warnings.extend(
        f"{row['test_id']}: V2 similarity {row['similarity']:.4f} requires manual review"
        for row in v2_rows
        if 0.70 <= row["similarity"] < 0.85
    )

    return {
        "status": "pass" if not errors else "fail",
        "dataset_status": "draft_for_review",
        "sample_count": len(records),
        "domain_distribution": domain_distribution,
        "task_type_distribution": task_distribution,
        "difficulty_distribution": difficulty_distribution,
        "non_empty_input_count": non_empty_input_count,
        "log_config_count": log_config_count,
        "abstention_count": abstention_count,
        "structured_output_count": structured_count,
        "leakage_distribution": dict(sorted((str(k), v) for k, v in risk_distribution.items())),
        "schema_error_count": len(schema_errors),
        "reference_content_error_count": len(reference_content_errors),
        "format_error_count": len(format_errors),
        "rubric_quality_error_count": len(rubric_quality_errors),
        "score_component_error_count": len(score_component_errors),
        "train_high_similarity_count": train_high,
        "train_review_similarity_count": train_review,
        "v2_high_similarity_count": v2_high,
        "v2_review_similarity_count": v2_review,
        "errors": errors,
        "warnings": warnings,
        "train_similarity_rows": train_rows,
        "v2_similarity_rows": v2_rows,
    }


def write_reports(audit: dict[str, Any], draft_path: Path, report: Path, similarity: Path) -> None:
    report.parent.mkdir(parents=True, exist_ok=True)
    payload = {key: value for key, value in audit.items() if not key.endswith("_similarity_rows")}
    payload["dataset_sha256"] = sha256_file(draft_path)
    report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with similarity.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "test_id", "train_similarity", "nearest_train_instruction",
                "v2_similarity", "nearest_v2_id", "nearest_v2_instruction",
                "review_status", "reviewer_notes",
            ],
        )
        writer.writeheader()
        train_by_id = {row["test_id"]: row for row in audit["train_similarity_rows"]}
        v2_by_id = {row["test_id"]: row for row in audit["v2_similarity_rows"]}
        for sample_id in sorted(train_by_id):
            train_row = train_by_id[sample_id]
            v2_row = v2_by_id[sample_id]
            writer.writerow(
                {
                    "test_id": sample_id,
                    "train_similarity": train_row["similarity"],
                    "nearest_train_instruction": train_row["nearest_train_instruction"],
                    "v2_similarity": v2_row["similarity"],
                    "nearest_v2_id": v2_row["nearest_v2_id"],
                    "nearest_v2_instruction": v2_row["nearest_v2_instruction"],
                    "review_status": "pending_manual_review",
                    "reviewer_notes": "",
                }
            )


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=Path, default=DEFAULT_DRAFT)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--v2", type=Path, nargs="*", default=list(DEFAULT_V2))
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--similarity-report", type=Path, default=DEFAULT_SIMILARITY)
    parser.add_argument("--write-reports", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    records = load_json_array(args.draft)
    train = load_json_array(args.train)
    v2_records = [item for path in args.v2 for item in load_json_array(path)]
    audit = validate_holdout_v3(records, train, v2_records)
    if args.write_reports:
        write_reports(audit, args.draft, args.report, args.similarity_report)
    print(
        f"status={audit['status']} samples={audit['sample_count']} "
        f"leakage={audit['leakage_distribution']} "
        f"train_high={audit['train_high_similarity_count']} "
        f"v2_high={audit['v2_high_similarity_count']}"
    )
    for error in audit["errors"]:
        print(f"ERROR: {error}")
    return 0 if audit["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
