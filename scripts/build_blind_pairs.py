#!/usr/bin/env python3
"""Build deterministic, leakage-safe A/B reviewer files after fairness passes."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_model_inference import load_jsonl_strict
from src.evaluation.inference_contract import COVERAGE_PATH, HOLDOUT_PATH, validate_frozen_inputs


BLIND_SEED = 20260715
REVIEWER_FIELDS = {"blind_id", "sample_id", "instruction", "input", "answer_a", "answer_b"}


def build_track_pairs(
    dataset: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    lora_rows: list[dict[str, Any]],
    track: str,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    ids = [item["id"] for item in dataset]
    if [row.get("sample_id") for row in base_rows] != ids or [row.get("sample_id") for row in lora_rows] != ids:
        raise ValueError(f"{track}: result order does not match frozen dataset")
    reviewer: list[dict[str, Any]] = []
    mapping: list[dict[str, str]] = []
    for index, (sample, base, lora) in enumerate(zip(dataset, base_rows, lora_rows), 1):
        base_is_a = bool(rng.getrandbits(1))
        a, b = (base, lora) if base_is_a else (lora, base)
        reviewer.append(
            {
                "blind_id": f"{track}_{index:03d}",
                "sample_id": sample["id"],
                "instruction": sample["instruction"],
                "input": sample["input"],
                "answer_a": a["response"],
                "answer_b": b["response"],
            }
        )
        mapping.append(
            {
                "sample_id": sample["id"],
                "answer_a_variant": "base" if base_is_a else "lora",
                "answer_b_variant": "lora" if base_is_a else "base",
            }
        )
    if {row["answer_a_variant"] for row in mapping} != {"base", "lora"}:
        raise ValueError(f"{track}: deterministic A/B assignment did not include both variants as A")
    return reviewer, mapping


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            if set(row) != REVIEWER_FIELDS:
                raise ValueError("reviewer row schema contains a leaked or missing field")
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    errors = validate_frozen_inputs()
    if errors:
        for error in errors:
            print(f"[FAIL] frozen input validation: {error}", file=sys.stderr)
        return 2
    run_dir = args.run_dir.resolve()
    try:
        for track in ("coverage", "holdout"):
            fairness = json.loads((run_dir / f"fairness_{track}.json").read_text(encoding="utf-8"))
            if fairness.get("status") != "pass":
                raise ValueError(f"{track}: fairness has not passed")
        datasets = {
            "coverage": json.loads(COVERAGE_PATH.read_text(encoding="utf-8")),
            "holdout": json.loads(HOLDOUT_PATH.read_text(encoding="utf-8")),
        }
        rng = random.Random(BLIND_SEED)
        all_mapping: list[dict[str, str]] = []
        for track in ("coverage", "holdout"):
            reviewer, mapping = build_track_pairs(
                datasets[track],
                load_jsonl_strict(run_dir / f"base_{track}.jsonl"),
                load_jsonl_strict(run_dir / f"lora_{track}.jsonl"),
                track,
                rng,
            )
            _write_jsonl_atomic(run_dir / f"blind_{track}.jsonl", reviewer)
            all_mapping.extend(mapping)
        mapping_path = run_dir / "blind_mapping.json"
        temporary = mapping_path.with_name(mapping_path.name + ".tmp")
        temporary.write_text(json.dumps(all_mapping, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, mapping_path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        print(f"[FAIL] blind pair generation: {exc}", file=sys.stderr)
        return 3
    print(f"blind_pairs_status=pass coverage=60 holdout=36 seed={BLIND_SEED}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
