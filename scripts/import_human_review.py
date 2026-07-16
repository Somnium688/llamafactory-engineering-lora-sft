#!/usr/bin/env python3
"""Validate completed blind reviews, then and only then unblind them."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_MANIFEST = PROJECT_ROOT / "reports/v2_0_3/raw_inference_manifest.json"
HOLDOUT_DATA = PROJECT_ROOT / "data/evaluation/engineering_eval_holdout_v2.json"
EXPOSED = {"holdout_rag_001", "holdout_agent_001", "holdout_lora_001", "holdout_wifi_001"}
DIMENSIONS = ("technical_correctness", "instruction_completion", "evidence_boundary", "clarity")
REQUIRED_FIELDS = {
    "sample_id", "reviewer", "technical_correctness_a", "technical_correctness_b",
    "instruction_completion_a", "instruction_completion_b", "evidence_boundary_a",
    "evidence_boundary_b", "clarity_a", "clarity_b", "major_factual_error_a",
    "major_factual_error_b", "preference", "confidence", "reviewer_notes", "status",
}
ALLOWED = {
    "technical_correctness_a": {"0", "1", "2", "3"}, "technical_correctness_b": {"0", "1", "2", "3"},
    "instruction_completion_a": {"0", "1", "2", "3"}, "instruction_completion_b": {"0", "1", "2", "3"},
    "evidence_boundary_a": {"0", "1", "2"}, "evidence_boundary_b": {"0", "1", "2"},
    "clarity_a": {"0", "1", "2"}, "clarity_b": {"0", "1", "2"},
    "major_factual_error_a": {"yes", "no"}, "major_factual_error_b": {"yes", "no"},
    "preference": {"A", "B", "tie"}, "confidence": {"low", "medium", "high"},
    "status": {"completed"},
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_reviews(path: Path) -> list[dict[str, Any]]:
    if path.suffix.casefold() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("reviews")
    if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
        raise ValueError("review JSON must be a list or an object containing a reviews list")
    return payload


def validate_and_unblind(review_file: Path, blind_mapping: Path, output_dir: Path) -> list[dict[str, Any]]:
    manifest = json.loads(RAW_MANIFEST.read_text(encoding="utf-8"))
    expected_mapping_sha = manifest["blind_mapping"]["sha256"]
    if sha256_file(blind_mapping) != expected_mapping_sha:
        raise ValueError("blind mapping SHA-256 does not match the frozen Manifest")
    mapping_payload = json.loads(blind_mapping.read_text(encoding="utf-8"))
    if not isinstance(mapping_payload, list):
        raise ValueError("blind mapping must be a JSON list")
    mapping = {row.get("sample_id"): row for row in mapping_payload if isinstance(row, dict)}
    holdout = json.loads(HOLDOUT_DATA.read_text(encoding="utf-8"))
    expected_ids = [row["id"] for row in holdout if row["id"] not in EXPOSED]
    reviews = load_reviews(review_file)
    errors: list[str] = []
    if len(reviews) != 32:
        errors.append(f"review file must contain exactly 32 rows, got {len(reviews)}")
    ids = [str(row.get("sample_id", "")) for row in reviews]
    if len(set(ids)) != len(ids):
        errors.append("sample_id values are not unique")
    if set(ids) != set(expected_ids):
        errors.append("sample_id set is not the complete Primary Holdout 32 set")
    for number, row in enumerate(reviews, 1):
        missing_columns = REQUIRED_FIELDS - set(row)
        if missing_columns:
            errors.append(f"row {number}: missing fields {sorted(missing_columns)}")
            continue
        if not str(row["reviewer"]).strip():
            errors.append(f"row {number}: reviewer is empty")
        for field, allowed in ALLOWED.items():
            value = str(row[field]).strip()
            if value not in allowed:
                errors.append(f"row {number}: illegal {field}={value!r}")
        if row["sample_id"] not in mapping:
            errors.append(f"row {number}: sample is missing from blind mapping")
    if errors:
        raise ValueError("human review validation failed; no output written:\n- " + "\n- ".join(errors))

    by_id = {str(row["sample_id"]): row for row in reviews}
    unblinded: list[dict[str, Any]] = []
    for sample_id in expected_ids:
        row = by_id[sample_id]
        identity = mapping[sample_id]
        a_identity = identity.get("answer_a_variant")
        b_identity = identity.get("answer_b_variant")
        if {a_identity, b_identity} != {"base", "lora"}:
            raise ValueError(f"{sample_id}: illegal frozen A/B identity assignment")
        answer_scores: dict[str, dict[str, Any]] = {}
        for side, model_identity in (("a", a_identity), ("b", b_identity)):
            answer_scores[str(model_identity)] = {
                dimension: int(str(row[f"{dimension}_{side}"])) for dimension in DIMENSIONS
            } | {"major_factual_error": str(row[f"major_factual_error_{side}"])}
        preference = str(row["preference"])
        preferred_identity = "tie" if preference == "tie" else a_identity if preference == "A" else b_identity
        unblinded.append({
            "sample_id": sample_id,
            "dataset_scope": "primary_holdout_32",
            "reviewer": str(row["reviewer"]).strip(),
            "base_scores": answer_scores["base"],
            "lora_scores": answer_scores["lora"],
            "preference": preferred_identity,
            "confidence": str(row["confidence"]),
            "reviewer_notes": str(row["reviewer_notes"]),
            "blind_assignment": {"answer_a": a_identity, "answer_b": b_identity},
            "review_file_sha256": sha256_file(review_file),
            "blind_mapping_sha256": expected_mapping_sha,
        })
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "unblinded_human_scores.jsonl"
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in unblinded:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, output)
    return unblinded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-file", type=Path, required=True)
    parser.add_argument("--blind-mapping", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        rows = validate_and_unblind(args.review_file, args.blind_mapping, args.output_dir)
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, ValueError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 2
    print(f"human_review_import_status=pass count={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
