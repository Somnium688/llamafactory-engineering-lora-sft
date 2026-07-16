#!/usr/bin/env python3
"""Read-only repetition diagnostics for an already completed full inference run."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from scripts.diagnose_length_gate import analyze_row
from scripts.run_model_inference import load_jsonl_strict
from src.evaluation.inference_contract import BASE_MODEL_ID, BASE_MODEL_REVISION, sha256_file


FILES = {
    ("base", "coverage"): "base_coverage.jsonl",
    ("base", "holdout"): "base_holdout.jsonl",
    ("lora", "coverage"): "lora_coverage.jsonl",
    ("lora", "holdout"): "lora_holdout.jsonl",
}


def _atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    try:
        metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
        for (_, _), name in FILES.items():
            expected = metadata["result_files"][name]["sha256"]
            if sha256_file(run_dir / name) != expected:
                raise ValueError(f"raw result changed before diagnostics: {name}")
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            BASE_MODEL_ID,
            revision=BASE_MODEL_REVISION,
            local_files_only=True,
            trust_remote_code=False,
        )
        records: list[dict[str, Any]] = []
        summary: dict[str, Any] = {}
        for (variant, track), name in FILES.items():
            rows = load_jsonl_strict(run_dir / name)
            analyses = [analyze_row(row, tokenizer, True) for row in rows]
            records.extend(analyses)
            key = f"{variant}_{track}"
            summary[key] = {
                "count": len(analyses),
                "obvious_repetition_count": sum(row["obvious_repetition"] for row in analyses),
                "obvious_repetition_sample_ids": [
                    row["sample_id"] for row in analyses if row["obvious_repetition"]
                ],
                "max_new_tokens_count": sum(
                    row["termination_reason"] == "max_new_tokens" for row in analyses
                ),
                "capped_classifications": [
                    {"sample_id": row["sample_id"], "classification": row["classification"]}
                    for row in analyses
                    if row["termination_reason"] == "max_new_tokens"
                ],
            }
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, ValueError) as exc:
        print(f"[FAIL] full repetition diagnostics: {exc}", file=sys.stderr)
        return 2
    payload = {
        "schema_version": "v2_0_3b_2",
        "run_id": metadata["run_id"],
        "analysis_only_no_model_generation": True,
        "raw_result_sha256": {
            name: sha256_file(run_dir / name) for name in FILES.values()
        },
        "summary": summary,
        "records": records,
    }
    output = run_dir / "full_inference_repetition_diagnostics.json"
    _atomic_json(output, payload)
    print(f"full_repetition_diagnostics_status=pass run_id={metadata['run_id']}")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
