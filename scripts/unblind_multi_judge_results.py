#!/usr/bin/env python3
"""Validate frozen V2.0.3d-2 artifacts and unblind the 32 Primary Holdout rows."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MULTI_DIR = PROJECT_ROOT / "reports/v2_0_3/multi_judge"
RAW_MANIFEST_PATH = PROJECT_ROOT / "reports/v2_0_3/raw_inference_manifest.json"
OUTPUT_PATH = PROJECT_ROOT / "reports/v2_0_3/final/unblinded_multi_judge_scores.jsonl"
EXPECTED_STATUS = "blind_multi_judge_results_frozen_before_unblinding"
DIMENSIONS = ("technical_correctness", "instruction_completion", "evidence_boundary", "clarity")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def unique_index(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"{label}: every row needs a non-empty sample_id")
        if sample_id in result:
            raise ValueError(f"{label}: duplicate sample_id {sample_id}")
        result[sample_id] = row
    return result


def validate_frozen_inputs() -> dict[str, Any]:
    manifest_path = MULTI_DIR / "multi_judge_manifest.json"
    final_path = MULTI_DIR / "final_blind_scores.jsonl"
    manifest = load_json(manifest_path)
    raw_manifest = load_json(RAW_MANIFEST_PATH)
    mapping_path = PROJECT_ROOT / raw_manifest["run_directory"] / "blind_mapping.json"

    expected = {
        "status": EXPECTED_STATUS,
        "sample_count": 32,
        "disagreement_sample_count": 26,
        "still_uncertain_count": 3,
        "api_error_count": 0,
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise ValueError(f"multi_judge_manifest {field}: expected {value!r}, got {manifest.get(field)!r}")
    if sha256_file(final_path) != manifest["artifact_sha256"]["final_blind_scores"]:
        raise ValueError("final_blind_scores SHA-256 mismatch")
    if sha256_file(mapping_path) != raw_manifest["blind_mapping"]["sha256"]:
        raise ValueError("blind_mapping SHA-256 mismatch")

    final_rows = load_jsonl(final_path)
    final_by_id = unique_index(final_rows, "final_blind_scores")
    mapping_rows = load_json(mapping_path)
    mapping_by_id = unique_index(mapping_rows, "blind_mapping")
    if len(final_by_id) != 32:
        raise ValueError(f"Primary Holdout must contain 32 rows, got {len(final_by_id)}")
    missing_mapping = sorted(set(final_by_id) - set(mapping_by_id))
    if missing_mapping:
        raise ValueError(f"blind_mapping is missing Primary IDs: {missing_mapping}")
    exposed = set(raw_manifest["generation_calibration_exposed_sample_ids"])
    leaked = sorted(set(final_by_id) & exposed)
    if leaked:
        raise ValueError(f"Primary Holdout contains generation-calibration exposed IDs: {leaked}")
    if sum(bool(row.get("still_uncertain")) for row in final_rows) != 3:
        raise ValueError("final_blind_scores still_uncertain count mismatch")
    return {
        "manifest": manifest,
        "raw_manifest": raw_manifest,
        "mapping_path": mapping_path,
        "final_rows": final_rows,
        "mapping_by_id": mapping_by_id,
    }


def map_preference(preference: str | None, mapping: dict[str, Any], still_uncertain: bool) -> str:
    if still_uncertain:
        return "uncertain"
    if preference == "tie":
        return "tie"
    if preference not in {"A", "B"}:
        raise ValueError(f"resolved row has invalid final_preference {preference!r}")
    return mapping[f"answer_{preference.lower()}_variant"]


def map_side_scores(scores: dict[str, Any], mapping: dict[str, Any], variant: str) -> dict[str, int]:
    side = "a" if mapping["answer_a_variant"] == variant else "b"
    return {dimension: int(scores[f"{dimension}_{side}"]) for dimension in DIMENSIONS}


def map_major_error(scores: dict[str, Any], mapping: dict[str, Any], variant: str) -> bool:
    side = "a" if mapping["answer_a_variant"] == variant else "b"
    value = scores[f"major_factual_error_{side}"]
    if value not in {"yes", "no"}:
        raise ValueError(f"invalid major factual error value {value!r}")
    return value == "yes"


def unblind_rows(
    final_rows: list[dict[str, Any]],
    mapping_by_id: dict[str, dict[str, Any]],
    metadata_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in final_rows:
        sample_id = row["sample_id"]
        mapping = mapping_by_id[sample_id]
        if {mapping.get("answer_a_variant"), mapping.get("answer_b_variant")} != {"base", "lora"}:
            raise ValueError(f"{sample_id}: mapping must be bidirectional Base/LoRA")
        scores = row["final_blind_scores"]
        still_uncertain = bool(row["still_uncertain"])
        preference_variant = map_preference(row.get("final_preference"), mapping, still_uncertain)
        meta = metadata_by_id[sample_id]
        output.append(
            {
                "sample_id": sample_id,
                "domain": meta["domain"],
                "task_type": meta["task_type"],
                "difficulty": meta["difficulty"],
                "base_scores": map_side_scores(scores, mapping, "base"),
                "lora_scores": map_side_scores(scores, mapping, "lora"),
                "base_major_factual_error": map_major_error(scores, mapping, "base"),
                "lora_major_factual_error": map_major_error(scores, mapping, "lora"),
                "final_preference_blind": row.get("final_preference"),
                "final_preference_variant": preference_variant,
                "resolution_method": row["resolution_method"],
                "reviewer_count": int(row["reviewer_count"]),
                "still_uncertain": still_uncertain,
                "judge1_preference": row["judge1"]["preference"],
                "judge2_preference": row["judge2"]["preference"],
                "adjudicator_preference": (row.get("adjudicator") or {}).get("preference"),
            }
        )
    return output


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main() -> None:
    validated = validate_frozen_inputs()
    run_dir = PROJECT_ROOT / validated["raw_manifest"]["run_directory"]
    base_rows = load_jsonl(run_dir / "base_holdout.jsonl")
    lora_rows = load_jsonl(run_dir / "lora_holdout.jsonl")
    base_by_id = unique_index(base_rows, "base_holdout")
    lora_by_id = unique_index(lora_rows, "lora_holdout")
    primary_ids = {row["sample_id"] for row in validated["final_rows"]}
    if not primary_ids <= set(base_by_id) or not primary_ids <= set(lora_by_id):
        raise ValueError("raw holdout outputs do not cover every Primary ID")
    for sample_id in primary_ids:
        left, right = base_by_id[sample_id], lora_by_id[sample_id]
        for field in ("domain", "task_type", "difficulty", "prompt_sha256"):
            if left[field] != right[field]:
                raise ValueError(f"{sample_id}: Base/LoRA {field} mismatch")
    rows = unblind_rows(validated["final_rows"], validated["mapping_by_id"], base_by_id)
    write_jsonl_atomic(OUTPUT_PATH, rows)
    print(f"wrote {len(rows)} validated rows to {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
