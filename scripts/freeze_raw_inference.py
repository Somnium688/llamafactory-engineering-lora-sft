#!/usr/bin/env python3
"""Finalize metadata, freeze V2.0.3b raw outputs, and write the factual report."""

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

from scripts.run_model_inference import load_jsonl_strict
from src.evaluation.calibration_policy import assert_frozen_generation_config
from src.evaluation.inference_contract import (
    FROZEN_HASHES,
    GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS,
    GENERATION_CONFIG,
    GENERATION_CONFIG_PATH,
    HOLDOUT_SCORING_POLICY,
    PRIMARY_HOLDOUT_POLICY,
    SECONDARY_HOLDOUT_POLICY,
    adapter_weights_sha256,
    sha256_file,
    validate_frozen_inputs,
)


RAW_MANIFEST = PROJECT_ROOT / "reports/v2_0_3/raw_inference_manifest.json"
FULL_REPORT = PROJECT_ROOT / "docs/v2_0_3b_2_final_generation_and_inference_report.md"
EXPECTED_COUNTS = {
    "base_coverage.jsonl": 60,
    "base_holdout.jsonl": 36,
    "lora_coverage.jsonl": 60,
    "lora_holdout.jsonl": 36,
}
BLIND_COUNTS = {"blind_coverage.jsonl": 60, "blind_holdout.jsonl": 36}


def _git_value(args: list[str], cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=cwd, check=False, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else None


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def verify_manifest_hashes(manifest: dict[str, Any], project_root: Path = PROJECT_ROOT) -> list[str]:
    errors: list[str] = []
    run_dir = project_root / manifest.get("run_directory", "")
    for group in ("raw_result_files", "blind_files"):
        for name, details in manifest.get(group, {}).items():
            path = run_dir / name
            if not path.is_file() or sha256_file(path) != details.get("sha256"):
                errors.append(f"{group}.{name}: SHA-256 mismatch")
    mapping = run_dir / "blind_mapping.json"
    if not mapping.is_file() or sha256_file(mapping) != manifest.get("blind_mapping", {}).get("sha256"):
        errors.append("blind_mapping: SHA-256 mismatch")
    metadata = run_dir / "run_metadata.json"
    if not metadata.is_file() or sha256_file(metadata) != manifest.get("run_metadata", {}).get("sha256"):
        errors.append("run_metadata: SHA-256 mismatch")
    return errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--calibration-run-dir", type=Path, required=True)
    parser.add_argument("--overwrite-manifest", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    freeze_errors = validate_frozen_inputs()
    if freeze_errors:
        for error in freeze_errors:
            print(f"[FAIL] frozen input validation: {error}", file=sys.stderr)
        return 2
    if RAW_MANIFEST.exists() and not args.overwrite_manifest:
        print("[FAIL] frozen manifest already exists; use a new run and --overwrite-manifest", file=sys.stderr)
        return 3
    run_dir = args.run_dir.resolve()
    calibration_dir = args.calibration_run_dir.resolve()
    try:
        calibration_metadata = json.loads(
            (calibration_dir / "calibration_metadata.json").read_text(encoding="utf-8")
        )
        gate = calibration_metadata.get("final_calibration_gate", {})
        if gate.get("status") != "pass":
            raise ValueError("final calibration gate did not pass")
        if calibration_metadata.get("generation_config_frozen") is not True:
            raise ValueError("generation config is not frozen")
        assert_frozen_generation_config(
            GENERATION_CONFIG_PATH, calibration_metadata["generation_config_sha256"]
        )
        metadata_path = run_dir / "run_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        raw_rows = {name: load_jsonl_strict(run_dir / name) for name in EXPECTED_COUNTS}
        for name, expected in EXPECTED_COUNTS.items():
            if len(raw_rows[name]) != expected:
                raise ValueError(f"{name}: expected {expected} rows")
            if any(row.get("error") is not None or not str(row.get("response", "")).strip() for row in raw_rows[name]):
                raise ValueError(f"{name}: contains error or empty response")
        blind_rows = {name: load_jsonl_strict(run_dir / name) for name in BLIND_COUNTS}
        for name, expected in BLIND_COUNTS.items():
            if len(blind_rows[name]) != expected:
                raise ValueError(f"{name}: expected {expected} rows")
        mapping = json.loads((run_dir / "blind_mapping.json").read_text(encoding="utf-8"))
        if not isinstance(mapping, list) or len(mapping) != 96:
            raise ValueError("blind_mapping.json must contain 96 mappings")
        fairness = {
            track: json.loads((run_dir / f"fairness_{track}.json").read_text(encoding="utf-8"))
            for track in ("coverage", "holdout")
        }
        if any(report.get("status") != "pass" for report in fairness.values()):
            raise ValueError("fairness did not pass for both tracks")
        repetition_path = run_dir / "full_inference_repetition_diagnostics.json"
        repetition = json.loads(repetition_path.read_text(encoding="utf-8"))
        for name, expected in repetition.get("raw_result_sha256", {}).items():
            if sha256_file(run_dir / name) != expected:
                raise ValueError(f"repetition diagnostics raw hash mismatch: {name}")
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        print(f"[FAIL] raw freeze validation: {exc}", file=sys.stderr)
        return 4

    variants = metadata["variants"]
    starts = [datetime.fromisoformat(value["started_at_utc"]) for value in variants.values()]
    finishes = [datetime.fromisoformat(value["finished_at_utc"]) for value in variants.values()]
    started = min(starts)
    finished = max(finishes)
    raw_file_info = {
        name: {"sha256": sha256_file(run_dir / name), "count": expected}
        for name, expected in EXPECTED_COUNTS.items()
    }
    blind_file_info = {
        name: {"sha256": sha256_file(run_dir / name), "count": expected}
        for name, expected in BLIND_COUNTS.items()
    }
    metadata.update(
        {
            "started_at_utc": started.isoformat(),
            "finished_at_utc": finished.isoformat(),
            "total_runtime_seconds": round((finished - started).total_seconds(), 3),
            "repository": {
                "git_commit": _git_value(["rev-parse", "HEAD"], PROJECT_ROOT),
                "git_tag": _git_value(["describe", "--tags", "--always"], PROJECT_ROOT),
                "llama_factory_commit": _git_value(
                    ["-c", f"safe.directory={(PROJECT_ROOT / 'LLaMA-Factory').as_posix()}", "rev-parse", "HEAD"],
                    PROJECT_ROOT / "LLaMA-Factory",
                ),
            },
            "frozen_input_sha256": dict(FROZEN_HASHES),
            "result_files": raw_file_info,
            "totals": {
                variant: {
                    "success": variants[variant]["success_count"],
                    "error": variants[variant]["error_count"],
                    "termination_counts": variants[variant]["termination_counts"],
                }
                for variant in ("base", "lora")
            },
            "peak_cuda_memory_allocated_bytes": max(
                int(value.get("peak_cuda_memory_allocated_bytes") or 0) for value in variants.values()
            ),
            "final_calibration_run_id": calibration_metadata["run_id"],
            "generation_calibration_exposed_sample_ids": list(
                GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS
            ),
            "primary_holdout_policy": PRIMARY_HOLDOUT_POLICY,
            "secondary_holdout_policy": SECONDARY_HOLDOUT_POLICY,
            "holdout_scoring_policy": dict(HOLDOUT_SCORING_POLICY),
        }
    )
    _atomic_json(metadata_path, metadata)
    metadata_sha = sha256_file(metadata_path)
    frozen_at = datetime.now(timezone.utc).isoformat()
    manifest = {
        "schema_version": "v2_0_3b",
        "run_id": metadata["run_id"],
        "run_directory": run_dir.relative_to(PROJECT_ROOT).as_posix(),
        "raw_result_files": raw_file_info,
        "blind_files": blind_file_info,
        "blind_mapping": {"sha256": sha256_file(run_dir / "blind_mapping.json"), "count": 96},
        "run_metadata": {"sha256": metadata_sha},
        "fairness": {
            track: {
                "status": report["status"],
                "prompt_sha256_match": report["prompt_sha256_match"],
                "errors": report["errors"],
            }
            for track, report in fairness.items()
        },
        "result_counts": dict(EXPECTED_COUNTS),
        "generation_config": dict(GENERATION_CONFIG),
        "generation_config_file_sha256": calibration_metadata["generation_config_sha256"],
        "generation_config_canonical_json_sha256": metadata["common"]["generation_config_sha256"],
        "adapter_sha256": adapter_weights_sha256(),
        "generation_calibration_exposed_sample_ids": list(
            GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS
        ),
        "holdout_scoring_policy": dict(HOLDOUT_SCORING_POLICY),
        "final_calibration": {
            "run_id": calibration_metadata["run_id"],
            "selected_sample_ids": calibration_metadata["selected_sample_ids"],
            "status": gate["status"],
            "termination_counts": gate["termination_counts"],
            "repetitive_sample_ids": gate["repetitive_sample_ids"],
        },
        "full_inference_repetition_diagnostics": {
            "sha256": sha256_file(repetition_path),
            "summary": repetition["summary"],
        },
        "frozen_at": frozen_at,
        "status": "raw_outputs_frozen_before_scoring",
    }
    _atomic_json(RAW_MANIFEST, manifest)
    hash_errors = verify_manifest_hashes(manifest)
    if hash_errors:
        print(f"[FAIL] frozen manifest self-check: {'; '.join(hash_errors)}", file=sys.stderr)
        return 5

    base = variants["base"]
    lora = variants["lora"]
    repetition_counts = {
        key: value["obvious_repetition_count"] for key, value in repetition["summary"].items()
    }
    capped_repetition = {
        key: value["capped_classifications"] for key, value in repetition["summary"].items()
        if value["capped_classifications"]
    }
    report_lines = [
        "# V2.0.3b-2 最终生成配置与完整推理报告",
        "",
        "## 1. 为什么采用 768 和 1.05",
        "",
        "最终批准配置以 768 tokens 为完整回答保留空间，并使用 1.05 的轻微 repetition penalty 约束先前诊断出的重复模式。未增加 system prompt、采样参数、`no_repeat_ngram_size` 或其他生成约束。",
        "",
        "## 2. EOS/PAD 配置",
        "",
        f"EOS=`<|im_end|>`/`{GENERATION_CONFIG['eos_token_id']}`，PAD=`<|endoftext|>`/`{GENERATION_CONFIG['pad_token_id']}`；两者均在生成调用中显式传入。",
        "",
        "## 3. 为什么不再使用 Holdout 调参",
        "",
        "4 条已用于 Smoke/长度诊断的 Holdout 已记录为 generation calibration exposed。最终门禁改用 Coverage 确定性样本；主要 Holdout 政策排除这 4 条，补充政策仍报告全部 36 条。",
        "",
        "## 4. 六条 Coverage 校准样本",
        "",
        *[f"- `{sample_id}`" for sample_id in calibration_metadata["selected_sample_ids"]],
        "",
        "## 5. 十二条门禁结果",
        "",
        f"最终校准门禁 `{calibration_metadata['run_id']}` 通过；Base/LoRA 各 6 条全部成功，错误与空响应均为 0，Prompt SHA 和公平性检查通过。冻结生成配置 SHA-256 为 `{calibration_metadata['generation_config_sha256']}`。",
        "",
        "## 6. EOS/max token/重复统计",
        "",
        f"门禁 Base/LoRA：`{gate['termination_counts']['base']}` / `{gate['termination_counts']['lora']}`，重复检测为 `{gate['repetitive_sample_ids']}`。",
        f"完整推理 Base：`{base['termination_counts']}`；LoRA：`{lora['termination_counts']}`。",
        f"冻结后只读重复检测数量：`{repetition_counts}`。触顶分类：`{capped_repetition}`。该统计描述生成行为，不是效果评分。",
        "",
        "## 7. 完整 192 条推理完整性",
        "",
        f"Base Coverage/Holdout 为 60/36，LoRA Coverage/Holdout 为 60/36，共 192 条；Base 成功/错误={base['success_count']}/{base['error_count']}，LoRA={lora['success_count']}/{lora['error_count']}，空响应 0。完整推理墙钟耗时 {metadata['total_runtime_seconds']:.3f} 秒，峰值 CUDA 已分配显存 {metadata['peak_cuda_memory_allocated_bytes']} bytes。",
        "",
        "## 8. 公平性检查",
        "",
        "Coverage 与 Holdout 均通过；样本数量/顺序、Prompt SHA、生成配置、tokenizer/template、dtype/device、离线合同与 Adapter 加载边界一致。未执行效果比较。",
        "",
        "## 9. 四个结果文件 SHA-256",
        "",
        *[f"- `{name}`：`{details['sha256']}`" for name, details in raw_file_info.items()],
        "",
        "## 10. 原始结果冻结状态",
        "",
        f"状态为 `raw_outputs_frozen_before_scoring`。盲化文件与 mapping 已生成；mapping 独立保存。Manifest 冻结时间为 `{frozen_at}`。",
        "",
        "## 11. Holdout 32 条主要指标与 36 条补充指标政策",
        "",
        f"`primary_holdout_policy={PRIMARY_HOLDOUT_POLICY}`：排除 `{list(GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS)}` 后的 32 条；`secondary_holdout_policy={SECONDARY_HOLDOUT_POLICY}`：全部 36 条。暴露样本仍可生成和评分，但不能单独支撑主要泛化结论。",
        "",
        "## 12. 是否可进入 V2.0.3c",
        "",
        "原始输出已按 `raw_outputs_frozen_before_scoring` 冻结，可以进入 V2.0.3c 的规则评分与盲化人工评分。本报告不包含效果判断、技术得分、胜率或提升结论。",
        "",
    ]
    FULL_REPORT.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"raw_freeze_status=pass run_id={metadata['run_id']}")
    print(f"manifest={RAW_MANIFEST.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
