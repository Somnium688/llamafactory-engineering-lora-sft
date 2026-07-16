#!/usr/bin/env python3
"""Orchestrate the frozen 192-response V2.0.3b run after a passed gate."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from src.evaluation.calibration_policy import assert_frozen_generation_config
from src.evaluation.inference_contract import COVERAGE_PATH, GENERATION_CONFIG_PATH, HOLDOUT_PATH


def _run(command: list[str]) -> int:
    print("running:", " ".join(command), flush=True)
    return subprocess.run(command, cwd=PROJECT_ROOT, check=False, env=os.environ.copy()).returncode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-run-dir", type=Path, required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        calibration_metadata = json.loads(
            (args.calibration_run_dir / "calibration_metadata.json").read_text(encoding="utf-8")
        )
        if calibration_metadata.get("final_calibration_gate", {}).get("status") != "pass":
            raise ValueError("final calibration gate status is not pass")
        if calibration_metadata.get("generation_config_frozen") is not True:
            raise ValueError("generation config was not frozen by the final calibration gate")
        assert_frozen_generation_config(
            GENERATION_CONFIG_PATH, calibration_metadata["generation_config_sha256"]
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        print(f"[FAIL] final calibration evidence: {exc}", file=sys.stderr)
        return 2
    if _run([sys.executable, "scripts/preflight_v2_0_3.py"]) != 0:
        print("[FAIL] preflight did not pass; full inference was not started", file=sys.stderr)
        return 3

    run_id = args.run_id or datetime.now(timezone.utc).strftime("full_%Y%m%dT%H%M%SZ")
    run_dir = PROJECT_ROOT / "runs/v2_0_3" / run_id
    if run_dir.exists() and not args.resume:
        print(f"[FAIL] run directory exists (use --resume): {run_dir}", file=sys.stderr)
        return 4
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = run_dir / "run_metadata.json"
    for variant in ("base", "lora"):
        command = [
            sys.executable,
            "scripts/run_model_inference.py",
            "--variant", variant,
            "--job", "coverage", str(COVERAGE_PATH), str(run_dir / f"{variant}_coverage.jsonl"),
            "--job", "holdout", str(HOLDOUT_PATH), str(run_dir / f"{variant}_holdout.jsonl"),
            "--device", args.device,
            "--run-id", run_id,
            "--metadata", str(metadata),
        ]
        if args.resume:
            command.append("--resume")
        if _run(command) != 0:
            print(f"[FAIL] {variant} full inference failed", file=sys.stderr)
            return 5

    for track, dataset in (("coverage", COVERAGE_PATH), ("holdout", HOLDOUT_PATH)):
        command = [
            sys.executable,
            "scripts/check_inference_fairness.py",
            "--base", str(run_dir / f"base_{track}.jsonl"),
            "--lora", str(run_dir / f"lora_{track}.jsonl"),
            "--metadata", str(metadata),
            "--dataset", str(dataset),
            "--report", str(run_dir / f"fairness_{track}.json"),
        ]
        if _run(command) != 0:
            print(f"[FAIL] {track} fairness failed; blind files were not created", file=sys.stderr)
            return 6
    if _run(
        [
            sys.executable,
            "scripts/diagnose_full_inference_repetition.py",
            "--run-dir", str(run_dir),
        ]
    ) != 0:
        print("[FAIL] full repetition diagnostics failed", file=sys.stderr)
        return 7
    if _run([sys.executable, "scripts/build_blind_pairs.py", "--run-dir", str(run_dir)]) != 0:
        return 8
    freeze_command = [
        sys.executable,
        "scripts/freeze_raw_inference.py",
        "--run-dir", str(run_dir),
        "--calibration-run-dir", str(args.calibration_run_dir),
    ]
    if _run(freeze_command) != 0:
        return 9
    print(f"full_inference_status=pass run_id={run_id}")
    print(f"run_directory={run_dir.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
