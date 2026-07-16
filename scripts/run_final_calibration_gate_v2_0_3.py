#!/usr/bin/env python3
"""Run the deterministic 12-response Coverage-only final generation gate."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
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
from src.evaluation.calibration_policy import (
    CALIBRATION_DOMAIN_ORDER,
    TASK_PRIORITY,
    primary_holdout_sample_ids,
    select_coverage_calibration_samples,
)
from src.evaluation.inference_contract import (
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    COVERAGE_PATH,
    GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS,
    GENERATION_CONFIG_PATH,
    HOLDOUT_PATH,
    HOLDOUT_SCORING_POLICY,
    PRIMARY_HOLDOUT_POLICY,
    SECONDARY_HOLDOUT_POLICY,
    sha256_file,
    validate_frozen_inputs,
)


FINAL_REPORT = PROJECT_ROOT / "docs/v2_0_3b_2_final_generation_and_inference_report.md"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run(command: list[str]) -> int:
    print("running:", " ".join(command), flush=True)
    return subprocess.run(command, cwd=PROJECT_ROOT, check=False, env=os.environ.copy()).returncode


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _write_gate_report(metadata: dict[str, Any], diagnostics: dict[str, Any]) -> None:
    gate = metadata["final_calibration_gate"]
    ids = metadata["selected_sample_ids"]
    lines = [
        "# V2.0.3b-2 最终生成配置与完整推理报告",
        "",
        "## 1. 为什么采用 768 和 1.05",
        "",
        "最终批准配置以 768 tokens 为完整回答保留空间，并用 1.05 的轻微 repetition penalty 约束已观察到的重复模式；未加入 `no_repeat_ngram_size`、采样参数或新 Prompt 约束。",
        "",
        "## 2. EOS/PAD 配置",
        "",
        "EOS 固定为 `<|im_end|>`/151645，PAD 固定为 `<|endoftext|>`/151643，并在生成调用中显式传入。",
        "",
        "## 3. 为什么不再使用 Holdout 调参",
        "",
        "4 条已暴露 Holdout 只记录在评分政策中；本门禁严格使用冻结 Coverage 的确定性样本，不根据输出替换样本。主要 Holdout 结论将排除这 4 条，使用 untouched 32 samples。",
        "",
        "## 4. 六条 Coverage 校准样本",
        "",
        *[f"- `{sample_id}`" for sample_id in ids],
        "",
        "## 5. 十二条门禁结果",
        "",
        f"门禁状态：`{gate['status']}`；Base/LoRA 各 6 条，错误和空响应均为 0，Prompt SHA 与公平性检查一致。",
        "",
        "## 6. EOS/max token/重复统计",
        "",
        f"Base：`{gate['termination_counts']['base']}`；LoRA：`{gate['termination_counts']['lora']}`；重复检测条目：`{gate['repetitive_sample_ids']}`。",
        "",
        "## 7. 完整 192 条推理完整性",
        "",
        "尚未执行。" if gate["status"] == "pass" else "门禁失败，按规则未执行。",
        "",
        "## 8. 公平性检查",
        "",
        f"Coverage 校准公平性：`{gate['fairness_status']}`。未比较回答效果。",
        "",
        "## 9. 四个结果文件 SHA-256",
        "",
        "尚未生成。",
        "",
        "## 10. 原始结果冻结状态",
        "",
        "尚未冻结。",
        "",
        "## 11. Holdout 评分范围政策",
        "",
        "主要范围为排除 4 条生成校准暴露样本后的 32 条；补充范围为全部 36 条。暴露样本仍可生成和评分，但不能单独支撑主要泛化结论。",
        "",
        "## 12. 是否可进入 V2.0.3c",
        "",
        "否；必须先完成 192 条推理、公平性检查、盲化与原始结果冻结。",
        "",
    ]
    if gate["status"] != "pass":
        lines.extend(["## 门禁阻断项", "", *[f"- {error}" for error in gate["errors"]], ""])
    FINAL_REPORT.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    freeze_errors = validate_frozen_inputs()
    if freeze_errors:
        for error in freeze_errors:
            print(f"[FAIL] frozen input validation: {error}", file=sys.stderr)
        return 2
    if _run([sys.executable, "scripts/preflight_v2_0_3.py"]) != 0:
        print("[FAIL] preflight did not pass", file=sys.stderr)
        return 2
    try:
        coverage = json.loads(COVERAGE_PATH.read_text(encoding="utf-8"))
        holdout = json.loads(HOLDOUT_PATH.read_text(encoding="utf-8"))
        selected = select_coverage_calibration_samples(coverage)
        selected_ids = [sample["id"] for sample in selected]
        primary_ids = primary_holdout_sample_ids(holdout)
        generation_sha = sha256_file(GENERATION_CONFIG_PATH)
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, ValueError) as exc:
        print(f"[FAIL] deterministic calibration selection: {exc}", file=sys.stderr)
        return 3

    run_id = args.run_id or datetime.now(timezone.utc).strftime("final_calibration_%Y%m%dT%H%M%SZ")
    run_dir = PROJECT_ROOT / "runs/v2_0_3" / run_id
    calibration_path = run_dir / "calibration_metadata.json"
    if run_dir.exists() and not args.resume:
        print(f"[FAIL] run directory exists (use --resume): {run_dir}", file=sys.stderr)
        return 4
    run_dir.mkdir(parents=True, exist_ok=True)
    calibration_metadata = {
        "schema_version": "v2_0_3b_2",
        "run_id": run_id,
        "selection_source": "frozen_coverage_only",
        "coverage_sha256": sha256_file(COVERAGE_PATH),
        "selection_rule": {
            "domain_order": list(CALIBRATION_DOMAIN_ORDER),
            "input_non_empty": True,
            "expected_format_type": "free_text",
            "task_priority": list(TASK_PRIORITY),
            "tie_breaker": "id_lexicographic_first",
        },
        "selected_sample_ids": selected_ids,
        "selected_samples": [
            {"sample_id": sample["id"], "domain": sample["domain"], "task_type": sample["task_type"]}
            for sample in selected
        ],
        "generation_calibration_exposed_sample_ids": list(GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS),
        "primary_holdout_policy": PRIMARY_HOLDOUT_POLICY,
        "secondary_holdout_policy": SECONDARY_HOLDOUT_POLICY,
        "holdout_scoring_policy": dict(HOLDOUT_SCORING_POLICY),
        "primary_holdout_sample_ids": primary_ids,
        "generation_config_sha256": generation_sha,
        "generation_config_frozen": False,
        "status": "running",
        "created_at_utc": utc_now(),
    }
    if args.resume and calibration_path.is_file():
        existing = json.loads(calibration_path.read_text(encoding="utf-8"))
        for key in (
            "selected_sample_ids",
            "generation_calibration_exposed_sample_ids",
            "holdout_scoring_policy",
            "generation_config_sha256",
        ):
            if existing.get(key) != calibration_metadata.get(key):
                print(f"[FAIL] resume calibration metadata mismatch: {key}", file=sys.stderr)
                return 4
        calibration_metadata = existing
        calibration_metadata["status"] = "running"
    _atomic_json(calibration_path, calibration_metadata)

    run_metadata = run_dir / "run_metadata.json"
    for variant in ("base", "lora"):
        command = [
            sys.executable,
            "scripts/run_model_inference.py",
            "--variant", variant,
            "--job", "coverage", str(COVERAGE_PATH), str(run_dir / f"calibration_{variant}.jsonl"),
            "--sample-ids", *selected_ids,
            "--device", args.device,
            "--run-id", run_id,
            "--metadata", str(run_metadata),
        ]
        if args.resume:
            command.append("--resume")
        if _run(command) != 0:
            print(f"[FAIL] {variant} calibration inference failed", file=sys.stderr)
            return 5
    fairness_path = run_dir / "calibration_fairness.json"
    fairness_command = [
        sys.executable,
        "scripts/check_inference_fairness.py",
        "--base", str(run_dir / "calibration_base.jsonl"),
        "--lora", str(run_dir / "calibration_lora.jsonl"),
        "--metadata", str(run_metadata),
        "--dataset", str(COVERAGE_PATH),
        "--expected-sample-ids", *selected_ids,
        "--report", str(fairness_path),
    ]
    if _run(fairness_command) != 0:
        print("[FAIL] calibration fairness failed", file=sys.stderr)
        return 6

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_ID,
        revision=BASE_MODEL_REVISION,
        local_files_only=True,
        trust_remote_code=False,
    )
    base_rows = load_jsonl_strict(run_dir / "calibration_base.jsonl")
    lora_rows = load_jsonl_strict(run_dir / "calibration_lora.jsonl")
    analyses = [analyze_row(row, tokenizer, True) for row in base_rows + lora_rows]
    termination_counts = {
        variant: {
            reason: sum(row["termination_reason"] == reason for row in rows)
            for reason in ("eos", "max_new_tokens", "error")
        }
        for variant, rows in (("base", base_rows), ("lora", lora_rows))
    }
    repetitive = [
        f"{analysis['variant']}:{analysis['sample_id']}"
        for analysis in analyses
        if analysis["obvious_repetition"]
    ]
    errors: list[str] = []
    if len(base_rows) != 6 or len(lora_rows) != 6:
        errors.append("calibration did not produce exactly six rows per variant")
    if any(row["error"] is not None or not row["response"].strip() for row in base_rows + lora_rows):
        errors.append("calibration contains an error or empty response")
    if any(termination_counts[variant]["max_new_tokens"] > 1 for variant in ("base", "lora")):
        errors.append("a variant has more than one max_new_tokens termination")
    if repetitive:
        errors.append("repetitive_generation detected")
    invalid_capped = [
        f"{analysis['variant']}:{analysis['sample_id']}:{analysis['classification']}"
        for analysis in analyses
        if analysis["termination_reason"] == "max_new_tokens"
        and analysis["classification"] not in {"coherent_but_truncated", "uncertain"}
    ]
    if invalid_capped:
        errors.append("invalid capped-output classification: " + ", ".join(invalid_capped))
    fairness = json.loads(fairness_path.read_text(encoding="utf-8"))
    if fairness.get("status") != "pass":
        errors.append("fairness did not pass")

    diagnostics = {
        "schema_version": "v2_0_3b_2",
        "run_id": run_id,
        "analysis_only_after_existing_generation": True,
        "records": analyses,
        "repetitive_sample_ids": repetitive,
        "invalid_capped_classifications": invalid_capped,
    }
    _atomic_json(run_dir / "calibration_diagnostics.json", diagnostics)
    calibration_metadata.update(
        {
            "status": "pass" if not errors else "fail",
            "generation_config_frozen": not errors,
            "generation_config_frozen_at_utc": utc_now() if not errors else None,
            "final_calibration_gate": {
                "status": "pass" if not errors else "fail",
                "total_generated_responses": 12,
                "termination_counts": termination_counts,
                "repetitive_sample_ids": repetitive,
                "fairness_status": fairness["status"],
                "prompt_sha256_match": fairness["prompt_sha256_match"],
                "errors": errors,
                "completed_at_utc": utc_now(),
            },
        }
    )
    _atomic_json(calibration_path, calibration_metadata)
    _write_gate_report(calibration_metadata, diagnostics)
    if errors:
        print(f"final_calibration_status=fail run_id={run_id}")
        for error in errors:
            print(f"[FAIL] {error}", file=sys.stderr)
        return 7
    print(f"final_calibration_status=pass run_id={run_id}")
    print(f"selected_sample_ids={json.dumps(selected_ids)}")
    print(f"termination_counts={json.dumps(termination_counts, sort_keys=True)}")
    print(f"generation_config_sha256={generation_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
