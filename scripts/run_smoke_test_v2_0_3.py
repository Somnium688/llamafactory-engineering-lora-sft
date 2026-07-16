#!/usr/bin/env python3
"""Run exactly four Base and four LoRA holdout smoke samples in isolated processes."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.inference_contract import HOLDOUT_PATH, SMOKE_SAMPLE_IDS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--run-id")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _run(command: list[str]) -> int:
    print("running:", " ".join(command), flush=True)
    return subprocess.run(command, cwd=PROJECT_ROOT, check=False).returncode


def main() -> int:
    args = parse_args()
    preflight_command = [sys.executable, "scripts/preflight_v2_0_3.py"]
    if _run(preflight_command) != 0:
        print("[FAIL] preflight did not pass; no model inference was started", file=sys.stderr)
        return 2
    preflight = json.loads((PROJECT_ROOT / "reports/v2_0_3/preflight.json").read_text(encoding="utf-8"))
    if preflight.get("status") != "pass":
        print("[FAIL] preflight status is not pass; no model inference was started", file=sys.stderr)
        return 2

    run_id = args.run_id or datetime.now(timezone.utc).strftime("smoke_%Y%m%dT%H%M%SZ")
    run_dir = PROJECT_ROOT / "runs/v2_0_3" / run_id
    if run_dir.exists() and not args.overwrite:
        print(f"[FAIL] run directory exists (use --overwrite): {run_dir}", file=sys.stderr)
        return 3
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = run_dir / "run_metadata.json"
    common_args = [
        "--job",
        "holdout",
        str(HOLDOUT_PATH),
        "OUTPUT",
        "--sample-ids",
        *SMOKE_SAMPLE_IDS,
        "--device",
        args.device,
        "--run-id",
        run_id,
        "--metadata",
        str(metadata),
    ]
    if args.overwrite:
        common_args.append("--overwrite")

    base_output = run_dir / "smoke_base.jsonl"
    lora_output = run_dir / "smoke_lora.jsonl"
    base_command = [value if value != "OUTPUT" else str(base_output) for value in [
        sys.executable,
        "scripts/run_model_inference.py",
        "--variant",
        "base",
        *common_args,
    ]]
    if _run(base_command) != 0:
        print("[FAIL] Base smoke inference failed; LoRA was not started", file=sys.stderr)
        return 4

    lora_command = [value if value != "OUTPUT" else str(lora_output) for value in [
        sys.executable,
        "scripts/run_model_inference.py",
        "--variant",
        "lora",
        *common_args,
    ]]
    if _run(lora_command) != 0:
        print("[FAIL] LoRA smoke inference failed", file=sys.stderr)
        return 5

    fairness_report = run_dir / "fairness.json"
    fairness_command = [
        sys.executable,
        "scripts/check_inference_fairness.py",
        "--base",
        str(base_output),
        "--lora",
        str(lora_output),
        "--metadata",
        str(metadata),
        "--dataset",
        str(HOLDOUT_PATH),
        "--expected-sample-ids",
        *SMOKE_SAMPLE_IDS,
        "--report",
        str(fairness_report),
    ]
    if _run(fairness_command) != 0:
        print("[FAIL] smoke fairness validation failed", file=sys.stderr)
        return 6

    payload = json.loads(metadata.read_text(encoding="utf-8"))
    payload["smoke_test"] = {
        "status": "pass",
        "fixed_sample_ids": list(SMOKE_SAMPLE_IDS),
        "total_generated_responses": 8,
        "fairness_report": fairness_report.name,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "full_batch_was_not_run": True,
    }
    base_ms = payload["variants"]["base"]["average_elapsed_ms"]
    lora_ms = payload["variants"]["lora"]["average_elapsed_ms"]
    payload["estimated_full_192_inference"] = {
        "definition": "96 frozen samples x 2 variants",
        "estimated_seconds": (base_ms * 96 + lora_ms * 96) / 1000,
        "method": "linear extrapolation from four smoke samples per variant; excludes process/model load overhead",
    }
    metadata.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"smoke_status=pass run_id={run_id}")
    print(f"run_directory={run_dir.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
