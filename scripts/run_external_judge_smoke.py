#!/usr/bin/env python3
"""Call the second blind judge exactly once on the first frozen input as a smoke gate."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.multi_judge_common import (
    REPORT_DIR,
    execute_reviews,
    extract_response_parts,
    load_jsonl,
    prompt_template_sha256,
    scan_identity_leak,
    validate_external_model_id,
    validate_score,
)
from scripts.run_blind_adjudication import validate_distinct_model_ids


DEFAULT_CONFIG = PROJECT_ROOT / "configs/evaluation/external_judges.example.json"
DEFAULT_INPUT = REPORT_DIR / "judge2_input.jsonl"
DEFAULT_SMOKE_DIR = REPORT_DIR / "smoke"
REVIEWER_TYPE = "independent_llm_blind_judge"


def _summary(value: str, secret: str, limit: int = 300) -> str:
    redacted = value.replace(secret, "[REDACTED]") if secret else value
    compact = re.sub(r"\s+", " ", redacted).strip()
    return compact[:limit]


def _last_raw_failure(raw_path: Path, api_key: str) -> tuple[int | None, str, str]:
    if not raw_path.exists():
        return None, "request_error", "No HTTP response body was recorded."
    rows = load_jsonl(raw_path)
    if not rows:
        return None, "request_error", "No HTTP response body was recorded."
    row = rows[-1]
    error = str(row.get("error") or "request_error")
    category = error.split(":", 1)[0]
    response = str(row.get("raw_response") or "")
    summary_source = response if response.strip() else error
    return row.get("http_status"), category, _summary(summary_source, api_key)


def validate_smoke_artifacts(raw_path: Path, scores_path: Path, sample_id: str, api_key: str) -> dict[str, Any]:
    raw_rows = load_jsonl(raw_path)
    score_rows = load_jsonl(scores_path)
    if len(raw_rows) != 1:
        raise ValueError(f"smoke must make exactly one API call, observed {len(raw_rows)}")
    if raw_rows[0].get("http_status") is None or not 200 <= raw_rows[0]["http_status"] < 300:
        raise ValueError("smoke HTTP request did not succeed")
    response = raw_rows[0].get("raw_response")
    if not isinstance(response, str) or not response.strip():
        raise ValueError("smoke API response is empty")
    content, finish_reason = extract_response_parts(response)
    if finish_reason != "stop":
        raise ValueError("smoke finish_reason must be stop")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("smoke message content must be a non-empty strict JSON string")
    decoded = json.loads(content)
    if not isinstance(decoded, dict):
        raise ValueError("smoke message content must decode to one JSON object")
    if len(score_rows) != 1:
        raise ValueError("smoke must produce exactly one validated score")
    score = score_rows[0]
    validate_score(score, sample_id, REVIEWER_TYPE)
    if scan_identity_leak(score):
        raise ValueError("identity assertion or mapping leak detected in smoke score")
    for path in (raw_path, scores_path):
        if api_key and api_key in path.read_text(encoding="utf-8"):
            raise ValueError("API credential leaked into smoke artifact")
    return {
        "api_request_success": True,
        "response_nonempty": True,
        "strict_json_valid": True,
        "sample_id_valid": True,
        "score_ranges_valid": True,
        "reviewer_type_valid": True,
        "identity_leak_detected": False,
        "api_key_leak_detected": False,
        "http_status": raw_rows[0]["http_status"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--smoke-dir", type=Path, default=DEFAULT_SMOKE_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raw_path = args.smoke_dir / "judge2_smoke_raw.jsonl"
    scores_path = args.smoke_dir / "judge2_smoke_scores.jsonl"
    metadata_path = args.smoke_dir / "judge2_smoke_metadata.json"
    metadata: dict[str, Any] = {
        "schema_version": "v2_0_3d_2_smoke",
        "status": "started",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "completed_at": None,
        "sample_id": None,
        "api_call_count": 0,
        "environment_present": {},
        "model_ids_distinct": False,
        "judge_is_independent_non_qwen": False,
        "adjudicator_is_independent_non_qwen": False,
        "prompt_template_sha256": prompt_template_sha256(),
        "checks": {},
        "http_status": None,
        "error_category": None,
        "response_summary": None,
    }
    api_key = ""
    try:
        if raw_path.exists() or scores_path.exists() or metadata_path.exists():
            raise ValueError("smoke artifacts already exist; use a fresh smoke directory")
        config = json.loads(args.config.read_text(encoding="utf-8"))
        env_names = {
            "base_url": config["base_url_env"],
            "api_key": config["api_key_env"],
            "judge_model": config["judge_model_env"],
            "adjudicator_model": config["adjudicator_model_env"],
        }
        runtime = {key: os.environ.get(env_name, "") for key, env_name in env_names.items()}
        metadata["environment_present"] = {env_name: bool(runtime[key]) for key, env_name in env_names.items()}
        missing = [env_names[key] for key, value in runtime.items() if not value]
        if missing:
            raise ValueError("missing environment variables: " + ", ".join(missing))
        api_key = runtime["api_key"]
        validate_distinct_model_ids(runtime["judge_model"], runtime["adjudicator_model"])
        metadata["model_ids_distinct"] = True
        validate_external_model_id(runtime["judge_model"], "second judge")
        metadata["judge_is_independent_non_qwen"] = True
        validate_external_model_id(runtime["adjudicator_model"], "adjudicator")
        metadata["adjudicator_is_independent_non_qwen"] = True
        rows = load_jsonl(args.input)
        if len(rows) != 32:
            raise ValueError("frozen judge input must contain exactly 32 samples")
        first = rows[0]
        metadata["sample_id"] = first["sample_id"]
        execute_reviews(
            [first],
            raw_path,
            scores_path,
            model=runtime["judge_model"],
            reviewer_type=REVIEWER_TYPE,
            base_url=runtime["base_url"],
            api_key=api_key,
            temperature=config["temperature"],
            max_tokens=config["max_tokens"],
            timeout_seconds=config["timeout_seconds"],
            max_retries=0,
        )
        checks = validate_smoke_artifacts(raw_path, scores_path, first["sample_id"], api_key)
        metadata["checks"] = checks
        metadata["http_status"] = checks["http_status"]
        metadata["api_call_count"] = 1
        metadata["status"] = "pass"
    except Exception as exc:
        status, category, response_summary = _last_raw_failure(raw_path, api_key)
        metadata["status"] = "blocked_missing_configuration" if isinstance(exc, ValueError) and "missing environment variables" in str(exc) else "fail"
        metadata["api_call_count"] = len(load_jsonl(raw_path)) if raw_path.exists() else 0
        metadata["http_status"] = status
        metadata["error_category"] = category if status is not None or raw_path.exists() else type(exc).__name__
        metadata["response_summary"] = response_summary if status is not None or raw_path.exists() else _summary(str(exc), api_key)
        metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
        args.smoke_dir.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
        if api_key and api_key in serialized:
            raise RuntimeError("refusing to write smoke metadata containing API credential") from None
        metadata_path.write_text(serialized, encoding="utf-8")
        print(
            f"smoke_status={metadata['status']} http_status={metadata['http_status']} "
            f"error_category={metadata['error_category']} response_summary={metadata['response_summary']}",
            file=sys.stderr,
        )
        return 2
    metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
    serialized = json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    if api_key and api_key in serialized:
        raise RuntimeError("refusing to write smoke metadata containing API credential")
    args.smoke_dir.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(serialized, encoding="utf-8")
    print("smoke_status=pass api_calls=1 strict_json=pass identity_leak=none api_key_leak=none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
