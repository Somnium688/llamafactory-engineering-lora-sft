#!/usr/bin/env python3
"""Freeze the leakage-safe Primary Holdout input for the second blind judge."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.multi_judge_common import (
    JUDGE_INPUT_FIELDS,
    REPORT_DIR,
    ensure_unique_ids,
    load_jsonl,
    sha256_file,
    validate_judge_input,
    write_jsonl_atomic,
)


DEFAULT_MANIFEST = PROJECT_ROOT / "reports/v2_0_3/raw_inference_manifest.json"
DEFAULT_DATASET = PROJECT_ROOT / "data/evaluation/engineering_eval_holdout_v2.json"
DEFAULT_OUTPUT = REPORT_DIR / "judge2_input.jsonl"


def build_records(manifest_path: Path = DEFAULT_MANIFEST, dataset_path: Path = DEFAULT_DATASET) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_directory = manifest.get("run_directory")
    if not isinstance(run_directory, str) or Path(run_directory).is_absolute():
        raise ValueError("manifest run_directory must be a relative path")
    blind_path = PROJECT_ROOT / run_directory / "blind_holdout.jsonl"
    frozen = manifest["blind_files"]["blind_holdout.jsonl"]
    if sha256_file(blind_path) != frozen["sha256"]:
        raise ValueError("frozen blind holdout SHA-256 mismatch")
    if frozen.get("count") != 36:
        raise ValueError("frozen blind holdout count must be 36")

    exposed = set(manifest["generation_calibration_exposed_sample_ids"])
    if len(exposed) != 4:
        raise ValueError("expected four generation-calibration exclusions")
    blind_rows = [row for row in load_jsonl(blind_path) if row.get("sample_id") not in exposed]
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    samples = {row["id"]: row for row in dataset if row["id"] not in exposed}
    ensure_unique_ids(blind_rows, expected_count=32)
    if set(samples) != {row["sample_id"] for row in blind_rows}:
        raise ValueError("Primary Holdout IDs do not match the frozen dataset")

    records: list[dict[str, Any]] = []
    for blind in blind_rows:
        sample = samples[blind["sample_id"]]
        if blind["instruction"] != sample["instruction"] or blind["input"] != sample["input"]:
            raise ValueError(f"frozen prompt mismatch for {blind['sample_id']}")
        row = {
            "sample_id": blind["sample_id"],
            "instruction": blind["instruction"],
            "input": blind["input"],
            "reference_answer": sample["reference_answer"],
            "required_concepts": sample["rubric"]["required_concepts"],
            "forbidden_claims": sample["rubric"]["forbidden_claims"],
            "expected_format": sample["rubric"]["expected_format"],
            "answer_a": blind["answer_a"],
            "answer_b": blind["answer_b"],
        }
        if tuple(row) != JUDGE_INPUT_FIELDS:
            raise AssertionError("internal judge input field order mismatch")
        validate_judge_input(row)
        records.append(row)
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        rows = build_records(args.manifest, args.dataset)
        write_jsonl_atomic(args.output, rows)
        digest = sha256_file(args.output)
        args.output.with_suffix(".sha256").write_text(f"{digest}  {args.output.name}\n", encoding="ascii")
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, ValueError) as exc:
        print(f"[FAIL] judge input freeze: {exc}", file=sys.stderr)
        return 2
    print(f"judge2_input_status=pass samples={len(rows)} sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
