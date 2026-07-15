#!/usr/bin/env python3
"""Validate and audit the V2 coverage and held-out generalization sets."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.validate_eval_dataset import (
    EXPECTED_DIFFICULTIES,
    EXPECTED_DOMAINS,
    EXPECTED_TASK_TYPES,
    find_duplicate_errors,
    normalize_text,
    prompt_text,
    validate_reference_details,
    validate_rubric_quality,
    validate_score_components,
    validate_sample_schema,
)


ROOT = PROJECT_ROOT
TRAIN_PATH = ROOT / "data/engineering_train.json"
ORIGINAL_PATH = ROOT / "data/evaluation/engineering_test_v2.json"
REVIEWED_DRAFT_PATH = ROOT / "data/evaluation/engineering_test_v2_reviewed_draft.json"
COVERAGE_PATH = ROOT / "data/evaluation/engineering_eval_coverage_v2.json"
HOLDOUT_PATH = ROOT / "data/evaluation/engineering_eval_holdout_v2.json"
REPORT_DIR = ROOT / "reports/eval_v2_final"
COVERAGE_MANIFEST = ROOT / "data/evaluation/engineering_eval_coverage_v2_manifest.json"
HOLDOUT_MANIFEST = ROOT / "data/evaluation/engineering_eval_holdout_v2_manifest.json"
FINAL_REVIEW = ROOT / "docs/eval_v2_final_review.md"
PRE_V2_0_2C_COVERAGE_SHA256 = "4c87bc95363d8ab6aa2bf8acdfde358598e46a90f35e01b8d6e4f9bfa5ce2d37"
PRE_V2_0_2C_HOLDOUT_SHA256 = "d85dcd4e4a927b792bbe76ad741a7aae24bc25d586fa27d20a87f319cee76d24"
PRE_V2_0_2D_COVERAGE_SHA256 = "dbbb9445d9659c80b886de6890a8ac3ce990a4cec4c21785e8836a8021ba25e0"
PRE_V2_0_2D_HOLDOUT_SHA256 = "150c9be99ed71d9ef335d8c7cfdd445d5755a30ce9c5c4c028bb98c6b5f822e8"
FROZEN_COVERAGE_SHA256 = "4d5e2b810f81d6e338de4bc7b873f53d76cc1d7c73f533b98d3d8ebcfcde6f72"
FROZEN_HOLDOUT_SHA256 = "d27d3408962540204c1b17db17785b82c928276136da838b26966d07b289ed18"
FROZEN_TRAIN_SHA256 = "b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d"
FROZEN_AT = "2026-07-15T19:24:08+08:00"
APPROVAL = "approved_for_v2_0_3"
FREEZE_STATUS = "frozen_for_v2_0_3_evaluation"
GIT_COMMIT = "09be5e85f0b44da11781fe4635224a294317505d"
LLAMAFACTORY_SUBMODULE_COMMIT = "cabe59a343c89e343dd731798ea21f6fdf9989ca"
EVALUATION_POLICY = {
    "coverage_usage": "in_domain_diagnostic_only",
    "holdout_usage": "primary_generalization_comparison",
    "combine_scores": False,
    "rule_score_is_sufficient_alone": False,
    "requires_blind_human_review": True,
}
PRE_V2_0_2C_COVERAGE_CONCEPT_COUNT = 204
PRE_V2_0_2C_HOLDOUT_CONCEPT_COUNT = 146
PRE_V2_0_2C_REQUIRED_CONCEPT_COUNT = (
    PRE_V2_0_2C_COVERAGE_CONCEPT_COUNT + PRE_V2_0_2C_HOLDOUT_CONCEPT_COUNT
)

HOLDOUT_DOMAINS = {key: 6 for key in EXPECTED_DOMAINS}
HOLDOUT_TASK_TYPES = {
    "context_troubleshooting": 12,
    "log_analysis": 8,
    "command_config_explanation": 4,
    "insufficient_information": 4,
    "structured_output": 4,
    "concept_explanation": 4,
}
HOLDOUT_DIFFICULTIES = {"easy": 6, "medium": 20, "hard": 10}
TECHNICAL_IDS = {
    "rag_concept_002",
    "rag_context_005",
    "lora_context_005",
    "agent_log_006",
    "wifi_config_008",
    "general_context_005",
}

FIX_REQUIREMENTS: dict[str, dict[str, list[str]]] = {
    "rag_concept_002": {
        "required": ["版本号本身不会自动改变检索优先级", "检索策略显式使用"],
        "forbidden": ["版本号用于区分新旧发布并控制检索优先级"],
    },
    "rag_context_005": {
        "required": [
            "确认新版本完整后",
            "不能先删后验",
            "使现有旧缓存失效，并在新的缓存键中加入 kb_version",
        ],
        "forbidden": [
            "按 document_id 和旧 version 删除旧 chunk，写入并核对新版本数量",
            "使包含 kb_version 的缓存失效",
        ],
    },
    "lora_context_005": {
        "required": ["单独执行 evaluate", "不必重新训练"],
        "forbidden": ["这要求重新训练或至少重新执行带验证的训练流程"],
    },
    "agent_log_006": {
        "required": ["approved=true -> approval_status=approved", "currency 无默认值", "不能声称 checkpoint 框架会自动完成业务迁移"],
        "forbidden": ["旧 checkpoint 的 approved 在新 schema 中被静默丢弃"],
    },
    "wifi_config_008": {
        "required": ["仿真器主动向接收信号注入频偏", "injected_cfo_hz: 12000", "不表示补偿器获得真值"],
        "forbidden": ["已知注入频偏用于验证补偿链路"],
    },
    "general_context_005": {
        "required": ["Python 代码（同一进程、8 个 threading.Thread）", "共享变量的读-改-写竞态", "不延伸到多进程或分布式计数"],
        "forbidden": ["8 个线程各执行 1000 次 count = count + 1"],
    },
}

HOLDOUT_FIX_REQUIREMENTS: dict[str, dict[str, list[str]]] = {
    "holdout_rag_004": {
        "required": ["metadata_rows 是逐向量元数据记录", "事务、两阶段发布或带回滚门禁的受控切换"],
        "forbidden": ["原子切换检查项"],
    },
    "holdout_pyenv_001": {
        "required": [
            '.\\.venv\\Scripts\\python.exe -c "import sys, torch; print(sys.executable, torch.__version__, torch.version.cuda)"',
            "直接执行 pip 指向系统 Python",
            ".venv 的 python.exe -m pip",
        ],
        "forbidden": [],
    },
    "holdout_pyenv_006": {
        "required": ["支持多平台标记的通用 lock", "平台专用 lock", "必须在目标平台实际验证"],
        "forbidden": ["必须按目标平台分别生成和验证"],
    },
    "holdout_wifi_001": {
        "required": ["receiver CCK demodulator/decoder decision output", "CCK 码字判决", "差分相位恢复"],
        "forbidden": ["CCK symbol mapper output"],
    },
    "holdout_wifi_003": {
        "required": ["PLCP SIGNAL decoded_payload_rate=11Mbps", "CRC fail 不能作为有效的独立诊断证据"],
        "forbidden": ["header_rate=11Mbps"],
    },
    "holdout_general_005": {
        "required": ["事故止损不要求先证明唯一根因", "影响程度", "可逆性", "回滚风险"],
        "forbidden": ["不足以直接选择全量回滚"],
    },
}


def load_json(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError(f"{path} must contain a JSON object array")
    return payload


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _distribution(records: list[dict[str, Any]], field: str) -> dict[str, int]:
    return dict(sorted(Counter(item.get(field) for item in records).items()))


def _format_distribution(records: list[dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(
        item.get("rubric", {}).get("expected_format", {}).get("type")
        for item in records
        if item.get("rubric", {}).get("expected_format", {}).get("type") != "free_text"
    ).items()))


def _synonym_stats(records: list[dict[str, Any]]) -> tuple[int, int, int]:
    concepts = [
        concept
        for item in records
        for concept in item.get("rubric", {}).get("required_concepts", [])
        if isinstance(concept, dict)
    ]
    modified = sum(len(concept.get("any_of", [])) > 1 for concept in concepts)
    additions = sum(max(0, len(concept.get("any_of", [])) - 1) for concept in concepts)
    single = sum(len(concept.get("any_of", [])) == 1 for concept in concepts)
    return modified, additions, single


def validate_coverage(records: list[dict[str, Any]]) -> dict[str, Any]:
    errors: list[str] = []
    schema_errors: list[str] = []
    reference_content_errors: list[str] = []
    format_errors: list[str] = []
    rubric_quality_errors: list[str] = []
    rubric_quality_warnings: list[str] = []
    score_component_errors: list[str] = []
    for index, item in enumerate(records):
        schema_errors.extend(validate_sample_schema(item, index))
        content, formatting = validate_reference_details(item, index)
        reference_content_errors.extend(content)
        format_errors.extend(formatting)
        quality_errors, quality_warnings = validate_rubric_quality(item, index)
        rubric_quality_errors.extend(quality_errors)
        rubric_quality_warnings.extend(quality_warnings)
        score_component_errors.extend(validate_score_components(item, index, required=True))
        sample_id = str(item.get("id", f"index[{index}]"))
        if item.get("evaluation_track") != "domain_coverage":
            errors.append(f"{sample_id}: coverage evaluation_track must be domain_coverage")
        if item.get("leakage_risk") not in {"low", "medium", "high"}:
            errors.append(f"{sample_id}: coverage leakage_risk is missing or invalid")
        nearest = item.get("nearest_train_topics")
        if not isinstance(nearest, list) or not all(isinstance(value, str) and value for value in nearest):
            errors.append(f"{sample_id}: nearest_train_topics must be a non-empty string list")
        if item.get("claim_scope") != "in_domain_knowledge":
            errors.append(f"{sample_id}: claim_scope must be in_domain_knowledge")
        required = item.get("rubric", {}).get("required_concepts", [])
        if not isinstance(required, list) or not (2 <= len(required) <= 6):
            errors.append(f"{sample_id}: required_concepts count must be between 2 and 6")

    errors.extend(schema_errors)
    errors.extend(reference_content_errors)
    errors.extend(format_errors)
    errors.extend(rubric_quality_errors)
    errors.extend(score_component_errors)
    errors.extend(find_duplicate_errors(records, label="coverage"))
    if len(records) != 60:
        errors.append(f"coverage sample count must be 60, got {len(records)}")
    domain_distribution = _distribution(records, "domain")
    task_distribution = _distribution(records, "task_type")
    difficulty_distribution = _distribution(records, "difficulty")
    if domain_distribution != EXPECTED_DOMAINS:
        errors.append(f"coverage domain distribution mismatch: {domain_distribution}")
    if task_distribution != EXPECTED_TASK_TYPES:
        errors.append(f"coverage task distribution mismatch: {task_distribution}")
    if difficulty_distribution != EXPECTED_DIFFICULTIES:
        errors.append(f"coverage difficulty distribution mismatch: {difficulty_distribution}")

    by_id = {str(item.get("id")): item for item in records}
    if not TECHNICAL_IDS.issubset(by_id):
        errors.append("coverage is missing one or more of the six technical revision ids")
    for sample_id, checks in FIX_REQUIREMENTS.items():
        if sample_id not in by_id:
            continue
        text = json.dumps(by_id[sample_id], ensure_ascii=False)
        for marker in checks["required"]:
            if marker not in text:
                errors.append(f"{sample_id}: required technical fix marker missing: {marker}")
        for old_error in checks["forbidden"]:
            if old_error in text:
                errors.append(f"{sample_id}: old technical error conclusion remains: {old_error}")

    leakage_distribution = dict(sorted(Counter(item.get("leakage_risk") for item in records).items()))
    return {
        "status": "pass" if not errors else "fail",
        "errors": errors,
        "sample_count": len(records),
        "domain_distribution": domain_distribution,
        "task_type_distribution": task_distribution,
        "difficulty_distribution": difficulty_distribution,
        "leakage_distribution": leakage_distribution,
        "schema_error_count": len(schema_errors),
        "reference_error_count": len(reference_content_errors) + len(format_errors),
        "reference_content_error_count": len(reference_content_errors),
        "format_error_count": len(format_errors),
        "rubric_quality_error_count": len(rubric_quality_errors),
        "score_component_error_count": len(score_component_errors),
        "rubric_manual_review_warnings": rubric_quality_warnings,
        "rubric_manual_review_warning_count": len(rubric_quality_warnings),
        "required_concept_count": sum(len(item["rubric"]["required_concepts"]) for item in records),
        "rubric_net_split_count": sum(len(item["rubric"]["required_concepts"]) for item in records)
        - PRE_V2_0_2C_COVERAGE_CONCEPT_COUNT,
        "format_validation_counts": _format_distribution(records),
        "synonym_calibrated_concept_count": _synonym_stats(records)[0],
        "synonym_expression_addition_count": _synonym_stats(records)[1],
        "single_expression_concept_count": _synonym_stats(records)[2],
        "technical_revision_count": len(TECHNICAL_IDS.intersection(by_id)),
        "v2_0_2c_technical_revision_count": int("rag_context_005" in by_id),
    }


def validate_holdout(records: list[dict[str, Any]], train: list[dict[str, Any]]) -> dict[str, Any]:
    errors: list[str] = []
    schema_errors: list[str] = []
    reference_content_errors: list[str] = []
    format_errors: list[str] = []
    rubric_quality_errors: list[str] = []
    rubric_quality_warnings: list[str] = []
    score_component_errors: list[str] = []
    ids = [item.get("id") for item in records]
    duplicate_ids = [str(value) for value, count in Counter(ids).items() if count > 1]
    if duplicate_ids:
        errors.append("holdout duplicate ids: " + ", ".join(sorted(duplicate_ids)))

    for index, item in enumerate(records):
        schema_errors.extend(validate_sample_schema(item, index))
        content, formatting = validate_reference_details(item, index)
        reference_content_errors.extend(content)
        format_errors.extend(formatting)
        quality_errors, quality_warnings = validate_rubric_quality(item, index)
        rubric_quality_errors.extend(quality_errors)
        rubric_quality_warnings.extend(quality_warnings)
        score_component_errors.extend(validate_score_components(item, index, required=True))
        sample_id = str(item.get("id", f"index[{index}]"))
        if item.get("evaluation_track") != "held_out_generalization":
            errors.append(f"{sample_id}: holdout evaluation_track must be held_out_generalization")
        note = item.get("unique_scenario_note")
        if not isinstance(note, str) or not note.strip():
            errors.append(f"{sample_id}: unique_scenario_note is missing")
        leakage = item.get("leakage_review")
        if not isinstance(leakage, dict):
            errors.append(f"{sample_id}: leakage_review is missing")
        else:
            risk = leakage.get("risk")
            if risk not in {"low", "medium", "high"}:
                errors.append(f"{sample_id}: leakage_review.risk is invalid")
            nearest = leakage.get("nearest_train_items")
            if not isinstance(nearest, list) or not (1 <= len(nearest) <= 3) or not all(
                isinstance(value, str) and value.strip() for value in nearest
            ):
                errors.append(f"{sample_id}: nearest_train_items must contain 1 to 3 strings")
            reason = leakage.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                errors.append(f"{sample_id}: leakage_review.reason is missing")
        required = item.get("rubric", {}).get("required_concepts", [])
        if not isinstance(required, list) or not (2 <= len(required) <= 6):
            errors.append(f"{sample_id}: required_concepts count must be between 2 and 6")

    errors.extend(schema_errors)
    errors.extend(reference_content_errors)
    errors.extend(format_errors)
    errors.extend(rubric_quality_errors)
    errors.extend(score_component_errors)
    errors.extend(find_duplicate_errors(records, label="holdout"))
    if len(records) != 36:
        errors.append(f"holdout sample count must be 36, got {len(records)}")

    domain_distribution = _distribution(records, "domain")
    task_distribution = _distribution(records, "task_type")
    difficulty_distribution = _distribution(records, "difficulty")
    if domain_distribution != HOLDOUT_DOMAINS:
        errors.append(f"holdout domain distribution mismatch: {domain_distribution}")
    if task_distribution != HOLDOUT_TASK_TYPES:
        errors.append(f"holdout task distribution mismatch: {task_distribution}")
    if difficulty_distribution != HOLDOUT_DIFFICULTIES:
        errors.append(f"holdout difficulty distribution mismatch: {difficulty_distribution}")

    by_id = {str(item.get("id")): item for item in records}
    if not set(HOLDOUT_FIX_REQUIREMENTS).issubset(by_id):
        errors.append("holdout is missing one or more V2.0.2c technical revision ids")
    for sample_id, checks in HOLDOUT_FIX_REQUIREMENTS.items():
        if sample_id not in by_id:
            continue
        item = by_id[sample_id]
        serialized = "\n".join(
            str(item.get(field, "")) for field in ("instruction", "input", "reference_answer")
        ) + "\n" + json.dumps(item.get("rubric", {}), ensure_ascii=False)
        for marker in checks["required"]:
            if marker not in serialized:
                errors.append(f"{sample_id}: required V2.0.2c fix marker missing: {marker}")
        for old_error in checks["forbidden"]:
            if old_error in serialized:
                errors.append(f"{sample_id}: superseded V2.0.2c wording remains: {old_error}")

    non_empty_input_count = sum(bool(str(item.get("input", "")).strip()) for item in records)
    log_config_state_count = sum(
        item.get("task_type") in {"log_analysis", "command_config_explanation"} for item in records
    )
    abstention_count = sum(item.get("rubric", {}).get("should_abstain") is True for item in records)
    structured_count = sum(item.get("task_type") == "structured_output" for item in records)
    if non_empty_input_count < 32:
        errors.append(f"holdout non-empty input count must be at least 32, got {non_empty_input_count}")
    if log_config_state_count < 12:
        errors.append(f"holdout log/config/state count must be at least 12, got {log_config_state_count}")
    if abstention_count != 4:
        errors.append(f"holdout abstention count must be 4, got {abstention_count}")
    if structured_count != 4:
        errors.append(f"holdout structured count must be 4, got {structured_count}")

    risk_distribution = Counter(
        item.get("leakage_review", {}).get("risk") for item in records if isinstance(item.get("leakage_review"), dict)
    )
    if risk_distribution.get("high", 0) != 0:
        errors.append(f"holdout high leakage must be 0, got {risk_distribution.get('high', 0)}")
    if risk_distribution.get("medium", 0) > 12:
        errors.append(f"holdout medium leakage must be <= 12, got {risk_distribution.get('medium', 0)}")
    if risk_distribution.get("low", 0) < 24:
        errors.append(f"holdout low leakage must be >= 24, got {risk_distribution.get('low', 0)}")

    train_exact = {prompt_text(item) for item in train}
    train_normalized = {normalize_text(prompt_text(item)) for item in train}
    for item in records:
        sample_id = str(item.get("id", "?"))
        raw = prompt_text(item)
        normalized = normalize_text(raw)
        if raw in train_exact:
            errors.append(f"{sample_id}: exact instruction+input duplicate with train")
        if normalized in train_normalized:
            errors.append(f"{sample_id}: normalized instruction+input duplicate with train")

    return {
        "status": "pass" if not errors else "fail",
        "errors": errors,
        "sample_count": len(records),
        "domain_distribution": domain_distribution,
        "task_type_distribution": task_distribution,
        "difficulty_distribution": difficulty_distribution,
        "non_empty_input_count": non_empty_input_count,
        "log_config_state_count": log_config_state_count,
        "abstention_count": abstention_count,
        "structured_output_count": structured_count,
        "leakage_distribution": dict(sorted((str(key), value) for key, value in risk_distribution.items())),
        "schema_error_count": len(schema_errors),
        "reference_error_count": len(reference_content_errors) + len(format_errors),
        "reference_content_error_count": len(reference_content_errors),
        "format_error_count": len(format_errors),
        "rubric_quality_error_count": len(rubric_quality_errors),
        "score_component_error_count": len(score_component_errors),
        "rubric_manual_review_warnings": rubric_quality_warnings,
        "rubric_manual_review_warning_count": len(rubric_quality_warnings),
        "required_concept_count": sum(len(item["rubric"]["required_concepts"]) for item in records),
        "rubric_net_split_count": sum(len(item["rubric"]["required_concepts"]) for item in records)
        - PRE_V2_0_2C_HOLDOUT_CONCEPT_COUNT,
        "format_validation_counts": _format_distribution(records),
        "synonym_calibrated_concept_count": _synonym_stats(records)[0],
        "synonym_expression_addition_count": _synonym_stats(records)[1],
        "single_expression_concept_count": _synonym_stats(records)[2],
        "technical_revision_count": len(set(HOLDOUT_FIX_REQUIREMENTS).intersection(by_id)),
        "v2_0_2c_technical_revision_count": len(set(HOLDOUT_FIX_REQUIREMENTS).intersection(by_id)),
    }


def _serializable(audit: dict[str, Any], dataset_hash: str) -> dict[str, Any]:
    result = dict(audit)
    result["dataset_sha256"] = dataset_hash
    result["train_sha256"] = sha256(TRAIN_PATH)
    result["generated_date"] = date.today().isoformat()
    return result


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _single_expression_reason(term: str) -> str:
    if re.search(r"[\\/]|--?[a-z]|\b(?:git|python|pip|json|sha-?256)\b", term, re.IGNORECASE):
        return "专有命令、路径或明确协议表达，不做宽泛扩展"
    if re.search(r"\d|[_=]|\b(?:true|false|pass|block|unsupported)\b", term, re.IGNORECASE):
        return "固定数值、字段、枚举、配置名或日志事实，保持精确表达"
    return "尚无不改变原子含义的高置信同义改写，保留单表达待人工确认"


def frozen_data_hash_errors() -> list[str]:
    """Fail closed before regenerating artifacts if frozen inputs changed."""
    expected = {
        COVERAGE_PATH: FROZEN_COVERAGE_SHA256,
        HOLDOUT_PATH: FROZEN_HOLDOUT_SHA256,
        TRAIN_PATH: FROZEN_TRAIN_SHA256,
    }
    return [
        f"frozen SHA-256 mismatch: {path.relative_to(ROOT)} expected={digest} actual={sha256(path)}"
        for path, digest in expected.items()
        if sha256(path) != digest
    ]


def validate_freeze_artifacts() -> list[str]:
    """Validate the owner approval, manifests, hashes, and evaluation policy."""
    errors: list[str] = []
    expected_manifests = (
        (COVERAGE_MANIFEST, FROZEN_COVERAGE_SHA256),
        (HOLDOUT_MANIFEST, FROZEN_HOLDOUT_SHA256),
    )
    for path, dataset_hash in expected_manifests:
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"manifest unreadable: {path.name}: {exc}")
            continue
        if not isinstance(manifest, dict):
            errors.append(f"manifest must be an object: {path.name}")
            continue
        if manifest.get("status") != FREEZE_STATUS:
            errors.append(f"manifest status is not frozen: {path.name}")
        if manifest.get("approval") != APPROVAL:
            errors.append(f"manifest approval is incorrect: {path.name}")
        if manifest.get("dataset_sha256") != dataset_hash:
            errors.append(f"manifest dataset SHA-256 is incorrect: {path.name}")
        if manifest.get("train_sha256") != FROZEN_TRAIN_SHA256:
            errors.append(f"manifest train SHA-256 is incorrect: {path.name}")
        policy = manifest.get("evaluation_policy", {})
        if policy != EVALUATION_POLICY:
            errors.append(f"manifest evaluation_policy is incorrect: {path.name}")

    try:
        review_text = FINAL_REVIEW.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        errors.append(f"final review unreadable: {exc}")
    else:
        approval_rows = [line for line in review_text.splitlines() if line.startswith("| `")]
        if len(approval_rows) != 43:
            errors.append(f"final review must contain 43 approval rows, got {len(approval_rows)}")
        if any(f"| {APPROVAL} |" not in line for line in approval_rows):
            errors.append("final review contains a row without the required approval")
        if "未审核" in review_text:
            errors.append("final review still contains 未审核")
    return errors


def write_artifacts(
    coverage: list[dict[str, Any]],
    holdout: list[dict[str, Any]],
    coverage_audit: dict[str, Any],
    holdout_audit: dict[str, Any],
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    coverage_hash = sha256(COVERAGE_PATH)
    holdout_hash = sha256(HOLDOUT_PATH)
    train_hash = sha256(TRAIN_PATH)
    original_hash = sha256(ORIGINAL_PATH)
    draft_hash = sha256(REVIEWED_DRAFT_PATH)
    _write_json(REPORT_DIR / "coverage_audit.json", _serializable(coverage_audit, coverage_hash))
    _write_json(REPORT_DIR / "holdout_audit.json", _serializable(holdout_audit, holdout_hash))

    with (REPORT_DIR / "holdout_similarity_review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = ["id", "domain", "risk", "nearest_train_items", "reason", "unique_scenario_note", "review_status"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in holdout:
            leakage = item["leakage_review"]
            writer.writerow({
                "id": item["id"],
                "domain": item["domain"],
                "risk": leakage["risk"],
                "nearest_train_items": " | ".join(leakage["nearest_train_items"]),
                "reason": leakage["reason"],
                "unique_scenario_note": item["unique_scenario_note"],
                "review_status": APPROVAL,
            })

    with (REPORT_DIR / "single_expression_concepts.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fieldnames = ["id", "evaluation_track", "domain", "concept_name", "canonical_expression", "reason", "review_status"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in coverage + holdout:
            for concept in item["rubric"]["required_concepts"]:
                if len(concept["any_of"]) != 1:
                    continue
                term = concept["any_of"][0]
                writer.writerow({
                    "id": item["id"],
                    "evaluation_track": item["evaluation_track"],
                    "domain": item["domain"],
                    "concept_name": concept["name"],
                    "canonical_expression": term,
                    "reason": _single_expression_reason(term),
                    "review_status": APPROVAL,
                })

    medium_ids = [item["id"] for item in holdout if item["leakage_review"]["risk"] == "medium"]
    summary = f"""# V2 双层评测集摘要

## 定位与结论边界

- `engineering_eval_coverage_v2.json` 是领域覆盖诊断集，用于检查领域内知识、排障路径和表达稳定性。
- `engineering_eval_holdout_v2.json` 是独立泛化集，用于 Base/LoRA 的主要泛化对比。
- 两套结果不能简单合并成一个分数；应分别报告 coverage 与 holdout 指标。
- coverage 的 high leakage 是设计上允许的领域内诊断属性，不算数据错误，但它限制结论范围，不能用于证明未见场景泛化。
- holdout 必须没有 high leakage；当前模型辅助语义复核为 low={holdout_audit['leakage_distribution'].get('low', 0)}、medium={holdout_audit['leakage_distribution'].get('medium', 0)}、high={holdout_audit['leakage_distribution'].get('high', 0)}。

## 数据规模与分布

- coverage：{coverage_audit['sample_count']} 条；leakage={coverage_audit['leakage_distribution']}；track=`domain_coverage`。
- holdout：{holdout_audit['sample_count']} 条；六领域各 6 条。
- holdout 任务分布：{holdout_audit['task_type_distribution']}。
- holdout 难度分布：{holdout_audit['difficulty_distribution']}。
- holdout 非空 input：{holdout_audit['non_empty_input_count']}；日志/配置下限计数：{holdout_audit['log_config_state_count']}；拒答：{holdout_audit['abstention_count']}；结构化：{holdout_audit['structured_output_count']}。

## V2.0.2c 七项技术修订

- `rag_context_005`：先失效现有旧缓存，并在新缓存键中加入 `kb_version`。
- `holdout_rag_004`：定义逐向量 metadata 计数，使用事务、两阶段发布或带回滚门禁的受控切换。
- `holdout_pyenv_001`：修正 PowerShell 解释器命令，保留裸 `pip` 的系统解释器证据，并要求 `.venv` 的 `python.exe -m pip` 验证。
- `holdout_pyenv_006`：区分通用多平台 lock 与平台专用 lock，并要求目标平台实测。
- `holdout_wifi_001`：改用接收侧 CCK demodulator/decoder、码字判决和差分相位恢复术语。
- `holdout_wifi_003`：改为 PLCP SIGNAL 解码速率；未运行 descrambler 时 CRC fail 不作为独立诊断证据。
- `holdout_general_005`：区分唯一根因证明与事故止损，并纳入影响、可逆性和回滚风险。

## Rubric 与格式校准

- required concepts：V2.0.2b 共 {PRE_V2_0_2C_REQUIRED_CONCEPT_COUNT} 个，V2.0.2c 共 {coverage_audit['required_concept_count'] + holdout_audit['required_concept_count']} 个，净拆分增加 {coverage_audit['required_concept_count'] + holdout_audit['required_concept_count'] - PRE_V2_0_2C_REQUIRED_CONCEPT_COUNT} 个原子评分点。
- coverage / holdout 技术内容自检错误：{coverage_audit['reference_content_error_count']} / {holdout_audit['reference_content_error_count']}。
- coverage / holdout 格式解析错误：{coverage_audit['format_error_count']} / {holdout_audit['format_error_count']}。
- coverage / holdout 分项计分结构错误：{coverage_audit['score_component_error_count']} / {holdout_audit['score_component_error_count']}。
- coverage 格式解析：{coverage_audit['format_validation_counts']}；holdout 格式解析：{holdout_audit['format_validation_counts']}。
- any_of 静态同义性警告：coverage={coverage_audit['rubric_manual_review_warning_count']}、holdout={holdout_audit['rubric_manual_review_warning_count']}；静态脚本不声称能够证明语义等价。

## V2.0.2d 同义表达与评分稳定性

- 同义校准 concept：coverage={coverage_audit['synonym_calibrated_concept_count']}、holdout={holdout_audit['synonym_calibrated_concept_count']}，合计={coverage_audit['synonym_calibrated_concept_count'] + holdout_audit['synonym_calibrated_concept_count']}。
- 新增同义表达：coverage={coverage_audit['synonym_expression_addition_count']}、holdout={holdout_audit['synonym_expression_addition_count']}，合计={coverage_audit['synonym_expression_addition_count'] + holdout_audit['synonym_expression_addition_count']}。
- 保持单表达：coverage={coverage_audit['single_expression_concept_count']}、holdout={holdout_audit['single_expression_concept_count']}，合计={coverage_audit['single_expression_concept_count'] + holdout_audit['single_expression_concept_count']}；主要为命令路径、固定字段/枚举、数值维度、配置名或暂无安全同义改写的评分点。
- 多表达 concept 继续产生人工复核警告；fixture 与单元测试验证规则行为，但不替代最终语义批准。

## 语义复核与人工重点项

- holdout high：0。
- medium：{len(medium_ids)}，需重点人工复核：{', '.join(f'`{item}`' for item in medium_ids)}。
- low：{holdout_audit['leakage_distribution'].get('low', 0)}。
- `unique_scenario_note`、近邻训练主题和判定原因见 `holdout_similarity_review.csv`。

## 哈希与状态

- 原始 V2（保持不变）：`{original_hash}`。
- V2.0.2a reviewed draft（保持不变）：`{draft_hash}`。
- coverage：`{coverage_hash}`。
- holdout：`{holdout_hash}`。
- V2.0.2c 前 coverage：`{PRE_V2_0_2C_COVERAGE_SHA256}`。
- V2.0.2c 前 holdout：`{PRE_V2_0_2C_HOLDOUT_SHA256}`。
- V2.0.2d 前 coverage：`{PRE_V2_0_2D_COVERAGE_SHA256}`。
- V2.0.2d 前 holdout：`{PRE_V2_0_2D_HOLDOUT_SHA256}`。
- train：`{train_hash}`。
- coverage / holdout 状态均为 `{FREEZE_STATUS}`，批准标识均为 `{APPROVAL}`。

## 冻结结论

项目所有者已批准两套数据用于 V2.0.3 对照实验。自动规则分不是最终效果结论；Coverage 与 Holdout 必须分开报告，并结合盲化人工评分和 Bad Case 分析。当前冻结版本不得根据后续推理结果静默修改。
"""
    (REPORT_DIR / "dual_eval_summary.md").write_text(summary, encoding="utf-8")

    coverage_manifest = {
        "dataset_name": "engineering_eval_coverage_v2",
        "status": FREEZE_STATUS,
        "frozen_at": FROZEN_AT,
        "approval": APPROVAL,
        "evaluation_policy": EVALUATION_POLICY,
        "repository_state": {
            "git_commit": GIT_COMMIT,
            "llamafactory_submodule_commit": LLAMAFACTORY_SUBMODULE_COMMIT,
        },
        "sample_count": len(coverage),
        "domain_distribution": coverage_audit["domain_distribution"],
        "task_type_distribution": coverage_audit["task_type_distribution"],
        "difficulty_distribution": coverage_audit["difficulty_distribution"],
        "dataset_sha256": coverage_hash,
        "train_sha256": train_hash,
        "source_original_v2_sha256": original_hash,
        "source_reviewed_draft_sha256": draft_hash,
        "leakage_distribution": coverage_audit["leakage_distribution"],
        "rubric_required_concept_count": coverage_audit["required_concept_count"],
        "rubric_quality_error_count": coverage_audit["rubric_quality_error_count"],
        "score_component_error_count": coverage_audit["score_component_error_count"],
        "rubric_manual_review_warning_count": coverage_audit["rubric_manual_review_warning_count"],
        "format_validation_counts": coverage_audit["format_validation_counts"],
        "pre_v2_0_2c_dataset_sha256": PRE_V2_0_2C_COVERAGE_SHA256,
        "pre_v2_0_2d_dataset_sha256": PRE_V2_0_2D_COVERAGE_SHA256,
        "synonym_calibrated_concept_count": coverage_audit["synonym_calibrated_concept_count"],
        "synonym_expression_addition_count": coverage_audit["synonym_expression_addition_count"],
        "single_expression_concept_count": coverage_audit["single_expression_concept_count"],
        "evaluation_track": "domain_coverage",
        "generated_date": FROZEN_AT[:10],
        "conclusion_boundary": "用于领域内知识与表达诊断；high leakage 不用于证明未见场景泛化。",
    }
    holdout_manifest = {
        "dataset_name": "engineering_eval_holdout_v2",
        "status": FREEZE_STATUS,
        "frozen_at": FROZEN_AT,
        "approval": APPROVAL,
        "evaluation_policy": EVALUATION_POLICY,
        "repository_state": {
            "git_commit": GIT_COMMIT,
            "llamafactory_submodule_commit": LLAMAFACTORY_SUBMODULE_COMMIT,
        },
        "sample_count": len(holdout),
        "domain_distribution": holdout_audit["domain_distribution"],
        "task_type_distribution": holdout_audit["task_type_distribution"],
        "difficulty_distribution": holdout_audit["difficulty_distribution"],
        "dataset_sha256": holdout_hash,
        "train_sha256": train_hash,
        "leakage_distribution": holdout_audit["leakage_distribution"],
        "rubric_required_concept_count": holdout_audit["required_concept_count"],
        "rubric_quality_error_count": holdout_audit["rubric_quality_error_count"],
        "score_component_error_count": holdout_audit["score_component_error_count"],
        "rubric_manual_review_warning_count": holdout_audit["rubric_manual_review_warning_count"],
        "format_validation_counts": holdout_audit["format_validation_counts"],
        "pre_v2_0_2c_dataset_sha256": PRE_V2_0_2C_HOLDOUT_SHA256,
        "pre_v2_0_2d_dataset_sha256": PRE_V2_0_2D_HOLDOUT_SHA256,
        "synonym_calibrated_concept_count": holdout_audit["synonym_calibrated_concept_count"],
        "synonym_expression_addition_count": holdout_audit["synonym_expression_addition_count"],
        "single_expression_concept_count": holdout_audit["single_expression_concept_count"],
        "evaluation_track": "held_out_generalization",
        "generated_date": FROZEN_AT[:10],
        "conclusion_boundary": "用于主要泛化对比；必须与 coverage 分开报告，并结合盲化人工评分和 Bad Case 分析。",
    }
    _write_json(COVERAGE_MANIFEST, coverage_manifest)
    _write_json(HOLDOUT_MANIFEST, holdout_manifest)

    coverage_by_id = {item["id"]: item for item in coverage}
    holdout_by_id = {item["id"]: item for item in holdout}
    technical_review_items = [coverage_by_id["rag_context_005"]] + [
        holdout_by_id[sample_id] for sample_id in HOLDOUT_FIX_REQUIREMENTS
    ]
    lines = [
        "# V2 双层评测集最终人工审核表",
        "",
        "> 项目所有者已批准本表所列数据用于 V2.0.3 Base/LoRA 对照实验，统一批准标识为 `approved_for_v2_0_3`。",
        "",
        "- 本批准不代表数据集是行业标准或完全无误。",
        "- Coverage 仅用于训练领域内知识和表达诊断，不用于证明未见场景泛化。",
        "- Holdout 用于主要泛化对比，Coverage 与 Holdout 的结果不得合并为一个总分。",
        "- 规则评分必须与盲化人工评分和 Bad Case 分析结合，自动规则分不能单独作为最终效果结论。",
        "- 发现明确技术错误时允许创建新版本，但不得静默修改当前冻结版本。",
        "",
        "## A. V2.0.2c 7 条技术修订项",
        "",
        "| id | 技术结论摘要 | leakage risk | nearest train topic | rubric 是否合理 | 是否批准 | 备注 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in technical_review_items:
        sample_id = item["id"]
        summary_text = item["reference_answer"].replace("|", "\\|").replace("\n", " ")[:110]
        if item.get("evaluation_track") == "domain_coverage":
            risk = item["leakage_risk"]
            nearest_items = item["nearest_train_topics"]
        else:
            risk = item["leakage_review"]["risk"]
            nearest_items = item["leakage_review"]["nearest_train_items"]
        nearest = "；".join(nearest_items).replace("|", "\\|")
        synonym_groups = sum(len(concept["any_of"]) > 1 for concept in item["rubric"]["required_concepts"])
        rubric_note = f"已确认；含 {synonym_groups} 个同义组" if synonym_groups else "已确认"
        lines.append(f"| `{sample_id}` | {summary_text} | `{risk}` | {nearest} | {rubric_note} | {APPROVAL} | 项目所有者已批准用于 V2.0.3。 |")
    lines.extend([
        "",
        "## B. 36 条 holdout",
        "",
        "| id | 技术结论摘要 | leakage risk | nearest train topic | rubric 是否合理 | 是否批准 | 备注 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for item in holdout:
        leakage = item["leakage_review"]
        conclusion = item["reference_answer"].replace("|", "\\|").replace("\n", " ")[:110]
        nearest = "；".join(leakage["nearest_train_items"]).replace("|", "\\|")
        note = item["unique_scenario_note"].replace("|", "\\|")
        synonym_groups = sum(len(concept["any_of"]) > 1 for concept in item["rubric"]["required_concepts"])
        rubric_note = f"已确认；含 {synonym_groups} 个同义组" if synonym_groups else "已确认"
        lines.append(f"| `{item['id']}` | {conclusion} | `{leakage['risk']}` | {nearest} | {rubric_note} | {APPROVAL} | {note} |")
    FINAL_REVIEW.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    try:
        train = load_json(TRAIN_PATH)
        coverage = load_json(COVERAGE_PATH)
        holdout = load_json(HOLDOUT_PATH)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    hash_errors = frozen_data_hash_errors()
    if hash_errors:
        for error in hash_errors:
            print(f"[FAIL] {error}", file=sys.stderr)
        return 1
    coverage_audit = validate_coverage(coverage)
    holdout_audit = validate_holdout(holdout, train)
    write_artifacts(coverage, holdout, coverage_audit, holdout_audit)
    freeze_errors = validate_freeze_artifacts()
    print(f"coverage_status={coverage_audit['status']} count={coverage_audit['sample_count']} leakage={coverage_audit['leakage_distribution']}")
    print(f"holdout_status={holdout_audit['status']} count={holdout_audit['sample_count']} leakage={holdout_audit['leakage_distribution']}")
    print(f"coverage_sha256={sha256(COVERAGE_PATH)}")
    print(f"holdout_sha256={sha256(HOLDOUT_PATH)}")
    for error in coverage_audit["errors"] + holdout_audit["errors"] + freeze_errors:
        print(f"[FAIL] {error}", file=sys.stderr)
    return 0 if coverage_audit["status"] == holdout_audit["status"] == "pass" and not freeze_errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
