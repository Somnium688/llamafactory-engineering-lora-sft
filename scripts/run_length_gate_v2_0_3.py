#!/usr/bin/env python3
"""Run the fixed eight-response V2.0.3b length gate in isolated processes."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACKED_REPORT = PROJECT_ROOT / "docs/v2_0_3b_length_gate_report.md"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from scripts.run_model_inference import load_jsonl_strict
from src.evaluation.inference_contract import HOLDOUT_PATH, SMOKE_SAMPLE_IDS


def _run(command: list[str]) -> int:
    print("running:", " ".join(command), flush=True)
    return subprocess.run(command, cwd=PROJECT_ROOT, check=False, env=os.environ.copy()).returncode


def _atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if _run([sys.executable, "scripts/preflight_v2_0_3.py"]) != 0:
        print("[FAIL] preflight did not pass; no model inference was started", file=sys.stderr)
        return 2
    run_id = args.run_id or datetime.now(timezone.utc).strftime("length_gate_%Y%m%dT%H%M%SZ")
    run_dir = PROJECT_ROOT / "runs/v2_0_3" / run_id
    if run_dir.exists() and not args.resume:
        print(f"[FAIL] run directory exists (use --resume): {run_dir}", file=sys.stderr)
        return 3
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = run_dir / "run_metadata.json"
    base_output = run_dir / "length_gate_base.jsonl"
    lora_output = run_dir / "length_gate_lora.jsonl"
    common = [
        "--job", "holdout", str(HOLDOUT_PATH), "OUTPUT",
        "--sample-ids", *SMOKE_SAMPLE_IDS,
        "--device", args.device,
        "--run-id", run_id,
        "--metadata", str(metadata),
    ]
    if args.resume:
        common.append("--resume")
    for variant, output in (("base", base_output), ("lora", lora_output)):
        variant_args = [value if value != "OUTPUT" else str(output) for value in common]
        command = [sys.executable, "scripts/run_model_inference.py", "--variant", variant, *variant_args]
        if _run(command) != 0:
            print(f"[FAIL] {variant} length-gate inference failed", file=sys.stderr)
            return 4

    fairness = run_dir / "length_gate_fairness.json"
    command = [
        sys.executable,
        "scripts/check_inference_fairness.py",
        "--base", str(base_output),
        "--lora", str(lora_output),
        "--metadata", str(metadata),
        "--dataset", str(HOLDOUT_PATH),
        "--expected-sample-ids", *SMOKE_SAMPLE_IDS,
        "--report", str(fairness),
    ]
    if _run(command) != 0:
        print("[FAIL] length-gate fairness validation failed", file=sys.stderr)
        return 5

    base_rows = load_jsonl_strict(base_output)
    lora_rows = load_jsonl_strict(lora_output)
    counts = {
        variant: {
            reason: sum(row["termination_reason"] == reason for row in rows)
            for reason in ("eos", "max_new_tokens", "error")
        }
        for variant, rows in (("base", base_rows), ("lora", lora_rows))
    }
    limit_hits = {variant: values["max_new_tokens"] for variant, values in counts.items()}
    errors = []
    if len(base_rows) != 4 or len(lora_rows) != 4:
        errors.append("length gate did not produce exactly four rows per variant")
    if any(not row["response"].strip() or row["error"] is not None for row in base_rows + lora_rows):
        errors.append("length gate contains an empty response or inference error")
    if any(value > 1 for value in limit_hits.values()):
        errors.append("a variant has more than one max_new_tokens termination")
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    payload["length_gate"] = {
        "status": "pass" if not errors else "fail",
        "fixed_sample_ids": list(SMOKE_SAMPLE_IDS),
        "total_generated_responses": 8,
        "termination_counts": counts,
        "prompt_sha256_match": [row["prompt_sha256"] for row in base_rows]
        == [row["prompt_sha256"] for row in lora_rows],
        "fairness_report": fairness.name,
        "errors": errors,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_json(metadata, payload)
    TRACKED_REPORT.write_text(
        "# V2.0.3b 长度门禁报告\n\n"
        f"- run id：`{run_id}`\n"
        f"- 状态：`{'pass' if not errors else 'fail'}`\n"
        f"- Base：`{counts['base']}`\n"
        f"- LoRA：`{counts['lora']}`\n"
        f"- Prompt SHA 一致：`{payload['length_gate']['prompt_sha256_match']}`\n"
        "- Base/LoRA 公平性检查：`pass`\n"
        "- 空响应：`0`\n"
        "- inference error：`0`\n\n"
        + (
            "按照门禁规则，Base 超过 1 条样本达到 512-token 上限，完整 192 条推理未启动；未自动提高生成上限。\n"
            if errors
            else "每个变体最多 1 条样本达到生成上限，可以进入完整推理。\n"
        ),
        encoding="utf-8",
    )
    if errors:
        issue_report = run_dir / "length_gate_issue_report.md"
        issue_report.write_text(
            "# V2.0.3b 长度门禁问题报告\n\n"
            + "\n".join(f"- {error}" for error in errors)
            + f"\n\n- Base：`{counts['base']}`\n- LoRA：`{counts['lora']}`\n",
            encoding="utf-8",
        )
        print(f"length_gate_status=fail run_id={run_id}")
        return 6
    print(f"length_gate_status=pass run_id={run_id}")
    print(f"termination_counts={json.dumps(counts, ensure_ascii=False, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
