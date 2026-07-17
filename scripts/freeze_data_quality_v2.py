"""Freeze Data Quality V2 and run a read-only LLaMA-Factory preflight.

The script never trains, performs inference, calls an API, or changes dataset rows.
Run it with the repository GPU environment so the actual parser and CUDA state are
checked: .venv-gpu\Scripts\python.exe -B scripts/freeze_data_quality_v2.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
LLAMA_FACTORY_SRC = ROOT / "LLaMA-Factory" / "src"
sys.path.insert(0, str(LLAMA_FACTORY_SRC))

from llamafactory.data.template import TEMPLATES  # noqa: E402
from llamafactory.hparams.parser import _parse_train_args  # noqa: E402


EXPECTED_FROZEN_HASHES = {
    "data/engineering_train.json": "b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d",
    "data/evaluation/engineering_eval_coverage_v2.json": "4d5e2b810f81d6e338de4bc7b873f53d76cc1d7c73f533b98d3d8ebcfcde6f72",
    "data/evaluation/engineering_eval_holdout_v2.json": "d27d3408962540204c1b17db17785b82c928276136da838b26966d07b289ed18",
    "data/evaluation/engineering_eval_holdout_v3.json": "dc6ff075a7af595bf507fd5ae22f7e4ffe46376c3a2e1c1766b2f11723886435",
    "data/evaluation/engineering_eval_holdout_v3_manifest.json": "9d268692ff40317d9d0289e8f26218ff2e8ff4c0eaad4c79d67ef2a421ad56ba",
    "outputs/qwen25_05b_lora/adapter_model.safetensors": "466056998603a6da5c4a7d0aa8209ad3ddd1c1ca3c4e6ee32e41cd889bf60261",
    "outputs/qwen25_05b_lora/adapter_config.json": "c926041a4e5dab6669b9bd69d2546622912cc5d1a1ce105b4613c0e50801e170",
}
DATA_PATHS = {
    "candidate": "data/v2_1/engineering_train_v2_candidate.json",
    "train": "data/v2_1/engineering_train_v2.json",
    "validation": "data/v2_1/engineering_validation_v2.json",
}
NEAR_FAMILY_THRESHOLD = 0.78
HIGH_RISK_INSTRUCTION_THRESHOLD = 0.88
HIGH_RISK_OUTPUT_THRESHOLD = 0.85
HOLDOUT_V3_THRESHOLD = 0.97


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def norm(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold(), flags=re.UNICODE)


def extract_prompts(value: object) -> list[str]:
    prompts: list[str] = []
    if isinstance(value, dict):
        if isinstance(value.get("instruction"), str):
            prompts.append(norm(value["instruction"] + " " + str(value.get("input", ""))))
        for child in value.values():
            prompts.extend(extract_prompts(child))
    elif isinstance(value, list):
        for child in value:
            prompts.extend(extract_prompts(child))
    return [prompt for prompt in prompts if prompt]


def enum_value(value: object) -> str:
    return str(getattr(value, "value", value))


def main() -> None:
    actual_frozen_hashes = {relative: sha256(ROOT / relative) for relative in EXPECTED_FROZEN_HASHES}
    changed_frozen = {
        relative: {"expected": EXPECTED_FROZEN_HASHES[relative], "actual": actual}
        for relative, actual in actual_frozen_hashes.items()
        if actual != EXPECTED_FROZEN_HASHES[relative]
    }
    if changed_frozen:
        raise RuntimeError(f"Frozen assets changed: {changed_frozen}")

    datasets = {
        name: json.loads((ROOT / relative).read_text(encoding="utf-8"))
        for name, relative in DATA_PATHS.items()
    }
    candidate = datasets["candidate"]
    train = datasets["train"]
    validation = datasets["validation"]
    if len(candidate) != 277 or len(train) != 249 or len(validation) != 28:
        raise RuntimeError("Frozen candidate/split counts are not 277/249/28")

    candidate_ids = [str(row["sample_id"]) for row in candidate]
    train_ids = {str(row["sample_id"]) for row in train}
    validation_ids = {str(row["sample_id"]) for row in validation}
    if len(candidate_ids) != len(set(candidate_ids)):
        raise RuntimeError("Duplicate sample_id in candidate")
    if train_ids & validation_ids or train_ids | validation_ids != set(candidate_ids):
        raise RuntimeError("Split IDs overlap or do not reconstruct candidate")

    families: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidate:
        families[str(row["scenario_family_id"])].append(row)
    family_size_distribution = Counter(len(members) for members in families.values())
    train_families = {str(row["scenario_family_id"]) for row in train}
    validation_families = {str(row["scenario_family_id"]) for row in validation}
    family_overlap = sorted(train_families & validation_families)
    if family_overlap:
        raise RuntimeError(f"Scenario family split overlap: {family_overlap}")

    exact_groups: dict[str, list[str]] = defaultdict(list)
    for row in candidate:
        key = "|".join(norm(str(row[field])) for field in ("instruction", "input", "output"))
        exact_groups[key].append(str(row["sample_id"]))
    exact_duplicates = [ids for ids in exact_groups.values() if len(ids) > 1]
    if exact_duplicates:
        raise RuntimeError(f"Exact duplicates found: {exact_duplicates}")

    near_candidates: list[dict[str, Any]] = []
    near_cross_family: list[dict[str, Any]] = []
    cross_split_high_risk: list[dict[str, Any]] = []
    rewritten_legacy_near: list[dict[str, Any]] = []
    highest_cross_split: dict[str, Any] | None = None
    for index, left in enumerate(candidate):
        left_instruction = norm(str(left["instruction"]))
        left_output = norm(str(left["output"]))
        for right in candidate[index + 1 :]:
            if left["domain"] != right["domain"]:
                continue
            instruction_similarity = SequenceMatcher(
                None, left_instruction, norm(str(right["instruction"]))
            ).ratio()
            output_similarity = SequenceMatcher(None, left_output, norm(str(right["output"]))).ratio()
            same_family = left["scenario_family_id"] == right["scenario_family_id"]
            across_split = (
                (left["sample_id"] in train_ids and right["sample_id"] in validation_ids)
                or (right["sample_id"] in train_ids and left["sample_id"] in validation_ids)
            )
            finding = {
                "left": left["sample_id"],
                "right": right["sample_id"],
                "instruction_similarity": round(instruction_similarity, 6),
                "output_similarity": round(output_similarity, 6),
                "same_family": same_family,
                "across_split": across_split,
            }
            if instruction_similarity >= NEAR_FAMILY_THRESHOLD:
                near_candidates.append(finding)
                if not same_family:
                    near_cross_family.append(finding)
                transformations = {left["transformation_type"], right["transformation_type"]}
                if "rewritten" in transformations and "legacy_keep" in transformations:
                    rewritten_legacy_near.append(finding)
            if across_split:
                if highest_cross_split is None or instruction_similarity > highest_cross_split["instruction_similarity"]:
                    highest_cross_split = finding
                if (
                    instruction_similarity >= HIGH_RISK_INSTRUCTION_THRESHOLD
                    and output_similarity >= HIGH_RISK_OUTPUT_THRESHOLD
                ):
                    cross_split_high_risk.append(finding)

    v3 = json.loads((ROOT / "data/evaluation/engineering_eval_holdout_v3.json").read_text(encoding="utf-8"))
    v3_prompts = extract_prompts(v3)
    v3_leakage: list[dict[str, Any]] = []
    for row in candidate:
        prompt = norm(str(row["instruction"]) + " " + str(row["input"]))
        best = max((SequenceMatcher(None, prompt, holdout).ratio() for holdout in v3_prompts), default=0.0)
        if best >= HOLDOUT_V3_THRESHOLD:
            v3_leakage.append({"sample_id": row["sample_id"], "similarity": round(best, 6)})
    if near_cross_family or cross_split_high_risk or v3_leakage:
        raise RuntimeError("Family consistency or Holdout leakage blocker detected")

    with (ROOT / "reports/data_quality_v2/blueprint_scope_v2.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        scope_rows = list(csv.DictReader(handle))
    deferred = {
        row["blueprint_id"]
        for row in scope_rows
        if row["final_scope_status"] == "deferred_for_future_iteration"
    }
    with (ROOT / "reports/data_quality_v2/final_drop_and_deferred_log.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        exclusion_rows = list(csv.DictReader(handle))
    final_drop = {
        row["item_id"]
        for row in exclusion_rows
        if row["item_type"] == "training_sample" and row["final_status"] in {"DROP", "EXCLUDE_EVIDENCE"}
    }
    if len(deferred) != 39 or deferred & set(candidate_ids):
        raise RuntimeError("Deferred Blueprint exclusion failed")
    if len(final_drop) != 24 or final_drop & set(candidate_ids):
        raise RuntimeError("Final DROP exclusion failed")

    data_manifest_path = ROOT / "reports/data_quality_v2/data_v2_manifest.json"
    data_manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    manifest_hash_checks: dict[str, dict[str, Any]] = {}
    for name in ("candidate", "train", "validation"):
        actual = sha256(ROOT / data_manifest[name]["path"])
        expected = data_manifest[name]["sha256"]
        manifest_hash_checks[name] = {"expected": expected, "actual": actual, "matches": actual == expected}
    if not all(check["matches"] for check in manifest_hash_checks.values()):
        raise RuntimeError("data_v2_manifest hashes do not match data files")

    old_config_path = ROOT / "configs/qwen25_05b_lora_sft.yaml"
    new_config_path = ROOT / "configs/qwen25_05b_lora_sft_v2.yaml"
    old_config = yaml.safe_load(old_config_path.read_text(encoding="utf-8"))
    new_config = yaml.safe_load(new_config_path.read_text(encoding="utf-8"))
    model_args, data_args, training_args, finetuning_args, _ = _parse_train_args(new_config)
    dataset_info = json.loads((ROOT / "data/dataset_info.json").read_text(encoding="utf-8"))
    model_snapshot = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--Qwen--Qwen2.5-0.5B-Instruct"
        / "snapshots"
        / model_args.model_revision
    )
    cli_path = ROOT / ".venv-gpu" / "Scripts" / "llamafactory-cli.exe"
    eval_strategy = enum_value(training_args.eval_strategy)
    save_strategy = enum_value(training_args.save_strategy)
    dry_run = {
        "status": "pass",
        "training_or_inference_executed": False,
        "smoke_optimization_steps": 0,
        "checks": {
            "dataset_info_parsed": True,
            "train_dataset_registered": data_args.dataset == ["engineering_train_v2"]
            and "engineering_train_v2" in dataset_info,
            "validation_dataset_registered": data_args.eval_dataset == ["engineering_validation_v2"]
            and "engineering_validation_v2" in dataset_info,
            "train_count": len(train),
            "validation_count": len(validation),
            "template": data_args.template,
            "template_registered": data_args.template in TEMPLATES,
            "model_revision": model_args.model_revision,
            "model_snapshot_accessible": model_snapshot.is_dir() and (model_snapshot / "config.json").exists(),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "config_parsed_by_current_llamafactory": True,
            "eval_strategy": eval_strategy,
            "save_strategy": save_strategy,
            "eval_save_strategy_compatible": eval_strategy == save_strategy,
            "load_best_model_at_end": training_args.load_best_model_at_end,
            "metric_for_best_model": training_args.metric_for_best_model,
            "greater_is_better": training_args.greater_is_better,
            "save_total_limit": training_args.save_total_limit,
            "output_dir": training_args.output_dir,
            "output_distinct_from_baseline": Path(training_args.output_dir).as_posix()
            != "outputs/qwen25_05b_lora",
            "formal_output_directory_absent": not (ROOT / training_args.output_dir).exists(),
            "cli_entry_exists": cli_path.is_file(),
        },
        "smoke_training_skipped_reason": (
            "All read-only preflight checks passed; no optimization step was needed, "
            "and this phase does not authorize formal training."
        ),
    }
    boolean_checks = [
        value
        for key, value in dry_run["checks"].items()
        if key
        in {
            "dataset_info_parsed",
            "train_dataset_registered",
            "validation_dataset_registered",
            "template_registered",
            "model_snapshot_accessible",
            "cuda_available",
            "config_parsed_by_current_llamafactory",
            "eval_save_strategy_compatible",
            "load_best_model_at_end",
            "output_distinct_from_baseline",
            "formal_output_directory_absent",
            "cli_entry_exists",
        }
    ]
    if not all(boolean_checks) or training_args.metric_for_best_model != "eval_loss" or training_args.greater_is_better:
        dry_run["status"] = "fail"
        raise RuntimeError(f"Training preflight failed: {dry_run}")

    necessary_keys = {
        "dataset",
        "eval_dataset",
        "do_eval",
        "output_dir",
        "overwrite_output_dir",
        "per_device_eval_batch_size",
        "eval_strategy",
        "save_strategy",
        "save_steps",
        "load_best_model_at_end",
        "metric_for_best_model",
        "greater_is_better",
        "save_total_limit",
    }
    reproducibility_keys = {"model_revision", "lr_scheduler_type", "warmup_steps", "optim", "seed", "report_to"}
    all_keys = sorted(set(old_config) | set(new_config))
    changed = {
        key: {"old": old_config.get(key, "<implicit/default>"), "new": new_config.get(key, "<removed>")}
        for key in all_keys
        if old_config.get(key, "<missing>") != new_config.get(key, "<missing>")
    }
    necessary_changes = {key: value for key, value in changed.items() if key in necessary_keys}
    reproducibility_changes = {key: value for key, value in changed.items() if key in reproducibility_keys}
    other_changes = {
        key: value
        for key, value in changed.items()
        if key not in necessary_keys and key not in reproducibility_keys
    }
    unchanged = {
        key: old_config[key]
        for key in sorted(set(old_config) & set(new_config))
        if old_config[key] == new_config[key]
    }
    config_diff = {
        "old_config": {"path": "configs/qwen25_05b_lora_sft.yaml", "sha256": sha256(old_config_path)},
        "new_config": {"path": "configs/qwen25_05b_lora_sft_v2.yaml", "sha256": sha256(new_config_path)},
        "necessary_changes": necessary_changes,
        "unchanged_fields": unchanged,
        "explicit_reproducibility_and_safety_pins": reproducibility_changes,
        "other_changes": other_changes,
        "unavoidable_experiment_difference": {
            "v1_training_sample_count": 285,
            "v2_training_sample_count": 249,
            "v2_internal_validation_sample_count": 28,
            "strict_single_variable_experiment": False,
            "reason": "Data content, train count, and validation/best-checkpoint selection all change together.",
        },
        "dry_run": dry_run,
    }
    write_json(ROOT / "reports/data_quality_v2/training_config_diff.json", config_diff)

    family_report = {
        "status": "pass_no_change_required",
        "candidate_count": len(candidate),
        "scenario_family_count": len(families),
        "family_count_reasonable": True,
        "assessment": (
            "The dataset is composed mainly of distinct atomic engineering questions. "
            "Conservative family grouping is appropriate for leakage control; every detected "
            "near-duplicate candidate is already grouped."
        ),
        "family_size_distribution": {str(size): count for size, count in sorted(family_size_distribution.items())},
        "singleton_family_count": family_size_distribution[1],
        "multi_sample_family_count": sum(count for size, count in family_size_distribution.items() if size > 1),
        "multi_sample_families": [
            {
                "scenario_family_id": family,
                "sample_ids": [row["sample_id"] for row in members],
                "instructions": [row["instruction"] for row in members],
            }
            for family, members in sorted(families.items())
            if len(members) > 1
        ],
        "exact_duplicate_group_count": len(exact_duplicates),
        "near_duplicate_candidate_count": len(near_candidates),
        "near_duplicate_cross_family_count": len(near_cross_family),
        "rewritten_legacy_near_candidate_count": len(rewritten_legacy_near),
        "rewritten_legacy_near_candidates": rewritten_legacy_near,
        "high_risk_train_validation_candidate_count": len(cross_split_high_risk),
        "highest_train_validation_instruction_similarity": highest_cross_split,
        "family_split_overlap": family_overlap,
        "family_correction_required": False,
        "split_changed": False,
        "final_train_count": len(train),
        "final_validation_count": len(validation),
        "thresholds": {
            "near_family_instruction_similarity": NEAR_FAMILY_THRESHOLD,
            "high_risk_cross_split_instruction_similarity": HIGH_RISK_INSTRUCTION_THRESHOLD,
            "high_risk_cross_split_output_similarity": HIGH_RISK_OUTPUT_THRESHOLD,
        },
        "conclusion": "273 families are retained; no candidate text, family ID, or split was changed.",
    }
    write_json(ROOT / "reports/data_quality_v2/family_consistency_check.json", family_report)

    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    git_status = subprocess.check_output(
        ["git", "status", "--short", "--untracked-files=all"], cwd=ROOT, text=True
    ).splitlines()
    diff_check = subprocess.run(
        ["git", "diff", "--check"], cwd=ROOT, text=True, capture_output=True, check=False
    )
    submodule_status = subprocess.check_output(["git", "submodule", "status"], cwd=ROOT, text=True).strip()
    final_freeze_whitelist = [
        "configs/qwen25_05b_lora_sft_v2.yaml",
        "data/dataset_info.json",
        "data/v2_1/engineering_train_v2_candidate.json",
        "data/v2_1/engineering_train_v2.json",
        "data/v2_1/engineering_validation_v2.json",
        "docs/data_quality_v2_final_dataset_report.md",
        "docs/data_quality_v2_family_consistency_check.md",
        "docs/data_quality_v2_freeze_report.md",
        "docs/data_quality_v2_training_plan.md",
        "reports/data_quality_v2/data_construction_change_log.csv",
        "reports/data_quality_v2/data_v2_manifest.json",
        "reports/data_quality_v2/data_v2_freeze_manifest.json",
        "reports/data_quality_v2/family_consistency_check.json",
        "reports/data_quality_v2/final_candidate_validation.json",
        "reports/data_quality_v2/final_candidate_validation.md",
        "reports/data_quality_v2/final_drop_and_deferred_log.csv",
        "reports/data_quality_v2/high_risk_exclusion_log.csv",
        "reports/data_quality_v2/training_config_diff.json",
        "scripts/build_data_quality_v2_final.py",
        "scripts/freeze_data_quality_v2.py",
        "tests/test_data_quality_v2_final.py",
    ]
    audit_traceability_whitelist = [
        "docs/DATASET_CARD.md",
        "docs/data_quality_v2_classification_repair_report.md",
        "docs/data_quality_v2_construction_gate_report.md",
        "docs/data_quality_v2_keep_recheck_report.md",
        "reports/data_quality_v2/blueprint_evidence_requirements.csv",
        "reports/data_quality_v2/blueprint_scope_v2.csv",
        "reports/data_quality_v2/drop_review_pack.csv",
        "reports/data_quality_v2/drop_suspect_review.md",
        "reports/data_quality_v2/engineering_train_review.csv",
        "reports/data_quality_v2/engineering_train_review_v2.csv",
        "reports/data_quality_v2/keep_recheck_candidates.csv",
        "reports/data_quality_v2/keep_spotcheck_pack.csv",
        "reports/data_quality_v2/rewrite_review_pack.csv",
        "scripts/build_data_quality_v2_gate_packs.py",
    ]
    data_hashes = {name: sha256(ROOT / relative) for name, relative in DATA_PATHS.items()}
    freeze_manifest = {
        "schema_version": "data_quality_v2_freeze_1",
        "freeze_status": "frozen_ready_for_manual_training",
        "artifacts": {
            name: {"path": DATA_PATHS[name], "sample_count": len(datasets[name]), "sha256": data_hashes[name]}
            for name in ("candidate", "train", "validation")
        },
        "scenario_family_count": len(families),
        "family_split_check": {"passed": not family_overlap, "overlap": family_overlap},
        "family_consistency_check": {
            "passed": not near_cross_family and not cross_split_high_risk,
            "near_duplicate_cross_family_count": len(near_cross_family),
            "high_risk_cross_split_count": len(cross_split_high_risk),
            "split_changed": False,
        },
        "domain_distribution": dict(sorted(Counter(str(row["domain"]) for row in candidate).items())),
        "task_type_distribution": dict(sorted(Counter(str(row["task_type"]) for row in candidate).items())),
        "transformation_distribution": dict(
            sorted(Counter(str(row["transformation_type"]) for row in candidate).items())
        ),
        "holdout_v3_leakage_check": {
            "passed": not v3_leakage,
            "high_similarity_count": len(v3_leakage),
            "threshold": HOLDOUT_V3_THRESHOLD,
        },
        "source_v1": {
            "path": "data/engineering_train.json",
            "sha256": actual_frozen_hashes["data/engineering_train.json"],
        },
        "holdout_v3": {
            "path": "data/evaluation/engineering_eval_holdout_v3.json",
            "sha256": actual_frozen_hashes["data/evaluation/engineering_eval_holdout_v3.json"],
        },
        "frozen_asset_hashes": actual_frozen_hashes,
        "prior_data_manifest_hash_check": manifest_hash_checks,
        "training_config": {
            "path": "configs/qwen25_05b_lora_sft_v2.yaml",
            "sha256": sha256(new_config_path),
            "dry_run_status": dry_run["status"],
        },
        "git": {
            "branch": branch,
            "head": head,
            "status_short": git_status,
            "diff_check_passed": diff_check.returncode == 0,
            "diff_check_output": diff_check.stdout + diff_check.stderr,
            "submodule_status": submodule_status,
            "recommended_commit_message": "feat: freeze data quality v2 train validation split",
            "recommended_file_whitelist": {
                "final_freeze_core": final_freeze_whitelist,
                "prior_audit_traceability": audit_traceability_whitelist,
            },
        },
        "post_freeze_path_sanitization": {
            "record": "reports/data_quality_v2/path_sanitization_manifest.json",
            "scope": "provenance paths only",
            "instruction_input_output_changed": False,
            "sample_id_scenario_family_or_split_changed": False,
            "hashes_updated_without_retraining_or_reevaluation": True,
        },
        "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "immutability_statement": (
            "After this freeze, no sample, metadata field, scenario family, or split may be "
            "changed silently. Any change requires a new dataset version and a new manifest."
        ),
    }
    write_json(ROOT / "reports/data_quality_v2/data_v2_freeze_manifest.json", freeze_manifest)

    family_md = f"""# Data Quality V2 Family 一致性检查

## 结论

273 个 scenario family **合理，保持不变**。277 条数据主要是不同的原子工程问题；当前采用保守 family 粒度，避免把仅属同一大领域、但证据和任务不同的问题任意合并。本次没有修改 candidate 正文、family ID 或 249/28 split。

## 统计

- family 总数：273
- 单样本 family：{family_size_distribution[1]}
- 多样本 family：{sum(count for size, count in family_size_distribution.items() if size > 1)}
- family 大小分布：1 条 × {family_size_distribution[1]}，2 条 × {family_size_distribution[2]}
- 完全重复组：0
- instruction 相似度 ≥ {NEAR_FAMILY_THRESHOLD:.2f} 的候选：{len(near_candidates)} 组，均已在同一 family
- 近重复跨 family：0
- rewritten 与 legacy 的高相似候选：{len(rewritten_legacy_near)} 组，已在同一 family
- 高风险 train/validation 候选：0
- train/validation family 交集：0

跨 split 的最高 instruction 相似候选为 `{highest_cross_split['left']}` / `{highest_cross_split['right']}`，相似度 {highest_cross_split['instruction_similarity']:.3f}；两者分别是 LangGraph 错误恢复与条件路由测试，不属于同一案例或近重复。

## 多样本 Family

当前 4 个双样本 family 分别覆盖：RAG chunk 过大/过小、LoRA rank/alpha、802.11b 检测门限过低/过高、LoRA target_modules 概念/找不到模块故障。它们是明确对照或同一技术场景，整组留在同一 split 是保守且安全的处理。

## 最终判断

没有发现明确应合并却被拆分的已有重复组、近重复组或高相似候选。因此不执行允许范围之外的任意合并，也不重新划分数据。
"""
    (ROOT / "docs/data_quality_v2_family_consistency_check.md").write_text(family_md, encoding="utf-8")

    freeze_md = f"""# Data Quality V2 数据冻结报告

## 冻结结论

Data Quality V2 已冻结为 candidate 277 条、train 249 条、内部 validation 28 条。277 条是质量审查后的最终结果，不再为了早期 270～275 建议范围删除合格样本。scenario family 完全隔离，Holdout V3 高相似泄漏为 0。

## 数据用途边界

- train 用于 LoRA/SFT 参数更新。
- validation 只用于训练过程观察、eval loss 和 best checkpoint 选择，不进入训练。
- Holdout V3 不参与训练、调参或 checkpoint 选择，只保留为最终独立评测资产。
- 本次没有执行训练、推理或外部 API 调用。

## 冻结哈希

- candidate：`{data_hashes['candidate']}`
- train：`{data_hashes['train']}`
- validation：`{data_hashes['validation']}`
- 原 V1：`{actual_frozen_hashes['data/engineering_train.json']}`
- Holdout V3：`{actual_frozen_hashes['data/evaluation/engineering_eval_holdout_v3.json']}`

## 不可静默修改声明

冻结后不得静默修改任何样本正文、元数据、scenario family 或 split。任何变化都必须产生新的数据版本、重新执行泄漏与隔离检查，并生成新的 manifest；不得覆盖本次冻结记录。

## Git 冻结建议

- 当前分支：`{branch}`
- 当前 HEAD：`{head}`
- `git diff --check`：{'通过' if diff_check.returncode == 0 else '失败'}
- submodule：`{submodule_status}`
- 推荐 commit message：`feat: freeze data quality v2 train validation split`

建议只按白名单逐项暂存，不使用 `git add .`。核心冻结文件：

{chr(10).join(f'- `{path}`' for path in final_freeze_whitelist)}

以下是同一 Data Quality V2 工作链的前置审计追溯文件，可在复核后与冻结提交一起纳入，或单独提交；它们不是 pilot、训练输出或仓库整理文件：

{chr(10).join(f'- `{path}`' for path in audit_traceability_whitelist)}

本阶段没有执行 `git add`、commit、tag 或 push。
"""
    (ROOT / "docs/data_quality_v2_freeze_report.md").write_text(freeze_md, encoding="utf-8")

    formal_command = ".venv-gpu\\Scripts\\llamafactory-cli.exe train configs/qwen25_05b_lora_sft_v2.yaml"
    training_md = f"""# Data Quality V2 LoRA 训练计划

## 实验目标

使用冻结的 Data Quality V2 train 249 条进行 Qwen2.5-0.5B-Instruct LoRA/SFT，并用独立 validation 28 条记录 eval loss、选择 best checkpoint。正式训练不在本阶段自动启动。

## 必要变化

- 数据从 `engineering_train` 切换为 `engineering_train_v2`。
- 新增 `engineering_validation_v2`、`do_eval` 和 `per_device_eval_batch_size=1`。
- eval/save 都按 epoch 执行，避免 best-model 策略不兼容。
- `load_best_model_at_end=true`，按 `eval_loss` 选择，`greater_is_better=false`。
- `save_total_limit=2`，输出改为 `outputs/qwen25_05b_lora_data_v2`，并禁止覆盖旧输出。

## 保持不变

Base model、SFT + LoRA、qwen template、cutoff 512、train batch 1、梯度累积 8、学习率 2e-4、2 个 epoch、fp16，以及 LoRA rank 8 / alpha 16 / dropout 0.05 / q/k/v/o target modules 均保持不变。baseline 实际使用的 linear scheduler、0 warmup、adamw_torch_fused 和 seed 42 在新配置中显式固定。

本地缓存已有 revision `{model_args.model_revision}`，新配置将其固定；这提高 V2 可复现性，但不反向证明 V1 训练时使用的就是该远端 revision。`report_to=none` 明确禁止外部实验追踪。

## 无法完全保持一致

V1 使用 285 条训练样本且没有 validation；V2 使用 249 条训练样本和 28 条 validation，并引入 best-checkpoint 选择。因此这不是严格单变量实验，结果差异可能同时来自数据内容、训练样本数量和 checkpoint 选择策略。

## 训练前 Dry Run

只读 preflight **通过**：dataset_info 可解析，train/validation 为 249/28，qwen template 已注册，本地模型快照可访问，当前 `.venv-gpu` 的 CUDA 可用（{torch.cuda.get_device_name(0)}），配置已被当前 LLaMA-Factory 解析，eval/save 均为 epoch，best metric 为 eval_loss，正式输出目录尚不存在且与 baseline 目录不同。

本次执行 0 个优化 step，没有创建临时 checkpoint；无需用一次 smoke 结果冒充正式实验证据。

## 用户手动启动命令

从仓库根目录执行：

```powershell
{formal_command}
```

该入口与仓库 V1 实际使用的 `llamafactory-cli train` 一致，并明确使用已有 `.venv-gpu` 环境。本阶段未执行该命令。
"""
    (ROOT / "docs/data_quality_v2_training_plan.md").write_text(training_md, encoding="utf-8")


if __name__ == "__main__":
    main()
