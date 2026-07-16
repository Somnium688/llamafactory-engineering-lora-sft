#!/usr/bin/env python3
"""Run the independent second blind judge through an OpenAI-compatible endpoint."""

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

from scripts.multi_judge_common import REPORT_DIR, execute_reviews, load_jsonl, prompt_template_sha256


DEFAULT_CONFIG = PROJECT_ROOT / "configs/evaluation/external_judges.example.json"
DEFAULT_INPUT = REPORT_DIR / "judge2_input.jsonl"
DEFAULT_RAW = REPORT_DIR / "judge2_raw.jsonl"
DEFAULT_SCORES = REPORT_DIR / "judge2_scores.jsonl"
DEFAULT_METADATA = REPORT_DIR / "judge2_run_metadata.json"
REVIEWER_TYPE = "independent_llm_blind_judge"


def load_runtime(config_path: Path) -> tuple[dict, dict[str, str]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    env_names = {
        "base_url": config["base_url_env"],
        "api_key": config["api_key_env"],
        "model": config["judge_model_env"],
    }
    values = {name: os.environ.get(env_name, "") for name, env_name in env_names.items()}
    missing = [env_names[name] for name, value in values.items() if not value]
    if missing:
        raise ValueError("missing environment variables: " + ", ".join(missing))
    return config, values


def write_metadata(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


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
    started = datetime.now(timezone.utc).isoformat()
    metadata = {
        "schema_version": "v2_0_3d_2",
        "status": "started",
        "started_at": started,
        "completed_at": None,
        "input_file": "reports/v2_0_3/multi_judge/judge2_input.jsonl",
        "sample_count": 0,
        "completed_count": 0,
        "api_error_count": 0,
        "judge_model_id": None,
        "prompt_template_sha256": prompt_template_sha256(),
        "run_parameters": {},
        "error": None,
    }
    try:
        rows = load_jsonl(args.input)
        metadata["sample_count"] = len(rows)
        config, runtime = load_runtime(args.config)
        metadata["judge_model_id"] = runtime["model"]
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
        metadata["status"] = "complete" if result["completed_count"] == len(rows) == 32 else "incomplete"
        if metadata["status"] != "complete":
            raise ValueError("second judge did not complete exactly 32 samples")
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
        write_metadata(args.metadata, metadata)
        print(f"[FAIL] second blind judge: {metadata['error']}", file=sys.stderr)
        return 2
    metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
    write_metadata(args.metadata, metadata)
    print(f"judge2_status=complete samples={metadata['completed_count']} api_errors={metadata['api_error_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
