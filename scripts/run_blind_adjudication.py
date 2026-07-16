#!/usr/bin/env python3
"""Run a distinct third blind judge only for precomputed disagreement cases."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.multi_judge_common import JUDGE_INPUT_FIELDS, REPORT_DIR, execute_reviews, load_jsonl, prompt_template_sha256


DEFAULT_CONFIG = PROJECT_ROOT / "configs/evaluation/external_judges.example.json"
DEFAULT_INPUT = REPORT_DIR / "disagreement_cases.jsonl"
DEFAULT_RAW = REPORT_DIR / "adjudicator_raw.jsonl"
DEFAULT_SCORES = REPORT_DIR / "adjudicator_scores.jsonl"
DEFAULT_METADATA = REPORT_DIR / "adjudicator_run_metadata.json"
REVIEWER_TYPE = "independent_llm_blind_adjudicator"


def validate_distinct_model_ids(judge_model: str, adjudicator_model: str) -> None:
    if judge_model.strip().casefold() == adjudicator_model.strip().casefold():
        raise ValueError("JUDGE_MODEL and ADJUDICATOR_MODEL must use different model IDs")


def adjudicator_inputs(cases: list[dict]) -> list[dict]:
    """Project cases to the nine allowed fields; prior judgments and reasons never enter prompts."""
    return [{field: case[field] for field in JUDGE_INPUT_FIELDS} for case in cases]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    metadata = {
        "schema_version": "v2_0_3d_2",
        "status": "started",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "completed_at": None,
        "sample_count": 0,
        "completed_count": 0,
        "api_error_count": 0,
        "adjudicator_model_id": None,
        "prompt_template_sha256": prompt_template_sha256(),
        "run_parameters": {},
        "error": None,
    }
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        names = {
            "base_url": config["base_url_env"],
            "api_key": config["api_key_env"],
            "judge_model": config["judge_model_env"],
            "model": config["adjudicator_model_env"],
        }
        runtime = {name: os.environ.get(env_name, "") for name, env_name in names.items()}
        missing = [names[name] for name, value in runtime.items() if not value]
        if missing:
            raise ValueError("missing environment variables: " + ", ".join(missing))
        validate_distinct_model_ids(runtime["judge_model"], runtime["model"])
        rows = adjudicator_inputs(load_jsonl(args.input))
        metadata["sample_count"] = len(rows)
        metadata["adjudicator_model_id"] = runtime["model"]
        metadata["run_parameters"] = {
            "temperature": config["temperature"],
            "max_tokens": config["max_tokens"],
            "timeout_seconds": config["timeout_seconds"],
            "max_retries": config["max_retries"],
            "stream": False,
        }
        result = execute_reviews(
            rows,
            args.raw,
            args.scores,
            model=runtime["model"],
            reviewer_type=REVIEWER_TYPE,
            base_url=runtime["base_url"],
            api_key=runtime["api_key"],
            temperature=config["temperature"],
            max_tokens=config["max_tokens"],
            timeout_seconds=config["timeout_seconds"],
            max_retries=config["max_retries"],
        )
        metadata.update(result)
        metadata["status"] = "complete" if result["completed_count"] == len(rows) else "incomplete"
        if metadata["status"] != "complete":
            raise ValueError("adjudication is incomplete")
        args.raw.parent.mkdir(parents=True, exist_ok=True)
        args.raw.touch(exist_ok=True)
        args.scores.touch(exist_ok=True)
    except Exception as exc:
        metadata["status"] = "blocked_missing_configuration" if isinstance(exc, ValueError) and "missing environment variables" in str(exc) else "failed"
        if args.scores.exists():
            try:
                metadata["completed_count"] = len(load_jsonl(args.scores))
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
                pass
        if isinstance(exc, RuntimeError):
            metadata["api_error_count"] = max(1, metadata["api_error_count"])
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
        args.metadata.parent.mkdir(parents=True, exist_ok=True)
        args.metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[FAIL] blind adjudication: {metadata['error']}", file=sys.stderr)
        return 2
    metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"adjudicator_status=complete samples={metadata['completed_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
