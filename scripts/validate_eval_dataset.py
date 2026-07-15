#!/usr/bin/env python3
"""Validate and audit the fixed V2 engineering evaluation dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable


EXPECTED_DOMAINS = {
    "rag": 10,
    "agent_langgraph": 10,
    "lora_sft": 10,
    "python_git_environment": 10,
    "wireless_80211b": 10,
    "general_engineering": 10,
}
EXPECTED_TASK_TYPES = {
    "concept_explanation": 12,
    "context_troubleshooting": 18,
    "log_analysis": 10,
    "command_config_explanation": 8,
    "insufficient_information": 6,
    "structured_output": 6,
}
EXPECTED_DIFFICULTIES = {"easy": 18, "medium": 30, "hard": 12}
ALLOWED_FORMATS = {"free_text", "steps", "checklist", "json", "fixed_fields"}
TOP_LEVEL_FIELDS = {
    "id": str,
    "domain": str,
    "task_type": str,
    "difficulty": str,
    "instruction": str,
    "input": str,
    "reference_answer": str,
    "rubric": dict,
}
RUBRIC_FIELDS = {
    "required_concepts": list,
    "optional_concepts": list,
    "forbidden_claims": list,
    "expected_format": dict,
    "should_abstain": bool,
    "scoring_notes": str,
}
FORMAT_FIELDS = {"type": str, "min_items": int, "required_fields": list}
ABSTENTION_PHRASES = (
    ("信息不足", "证据不足", "缺少信息", "现有信息不足"),
    ("无法直接判断", "不能直接判断", "无法确定", "不能确定"),
    ("需要补充", "还需提供", "请提供", "需补充"),
)
OVERBROAD_ANY_OF_TERMS = {
    "CCK",
    "EOS",
    "不满足",
    "回退率",
    "当前决策",
    "独立字段",
    "根因未定",
    "同步误差",
    "量化利用",
}
SCORING_PUNCTUATION_TRANSLATION = str.maketrans({
    "：": ":",
    "，": ",",
    "（": "(",
    "）": ")",
})
NEGATING_PREFIXES = (
    "不",
    "未",
    "没有",
    "并非",
    "不是",
    "不能",
    "不可",
    "无需",
    "不必",
    "不应",
    "不得",
    "禁止",
    "拒绝",
    "避免",
)
NEGATING_SUFFIXES = (
    "不成立",
    "并非必要",
    "不是必要",
    "无需执行",
    "不需要执行",
    "未执行",
    "没有执行",
)


def normalize_text(value: str) -> str:
    """NFKC, lowercase, then remove whitespace and Unicode punctuation."""
    value = unicodedata.normalize("NFKC", value).lower()
    return "".join(
        char
        for char in value
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    )


def normalize_scoring_text(value: str) -> str:
    """Normalize safely for rule scoring while preserving technical symbols."""
    value = unicodedata.normalize("NFKC", value).casefold()
    value = value.translate(SCORING_PUNCTUATION_TRANSLATION)
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r"\s*([:,()])\s*", r"\1", value)
    return value


def phrase_matches(answer: str, phrase: str) -> bool:
    """Match an explicit phrase and reject locally negated occurrences."""
    normalized_answer = normalize_scoring_text(answer)
    normalized_phrase = normalize_scoring_text(phrase)
    if not normalized_phrase:
        return False
    start = 0
    while True:
        index = normalized_answer.find(normalized_phrase, start)
        if index < 0:
            return False
        prefix = normalized_answer[max(0, index - 8):index].rstrip(" ,:;(")
        suffix = normalized_answer[index + len(normalized_phrase):index + len(normalized_phrase) + 10].lstrip(" ,:;)")
        prefix_negated = any(prefix.endswith(cue) for cue in NEGATING_PREFIXES)
        suffix_negated = any(suffix.startswith(cue) for cue in NEGATING_SUFFIXES)
        if not prefix_negated and not suffix_negated:
            return True
        start = index + max(1, len(normalized_phrase))


def concept_matches_answer(answer: str, concept: dict[str, Any]) -> bool:
    terms = concept.get("any_of", []) if isinstance(concept, dict) else []
    return isinstance(terms, list) and any(
        isinstance(term, str) and phrase_matches(answer, term) for term in terms
    )


def forbidden_claim_matches(answer: str, claims: list[str]) -> list[str]:
    return [claim for claim in claims if isinstance(claim, str) and phrase_matches(answer, claim)]


def score_rubric_answer(answer: str, rubric: dict[str, Any]) -> dict[str, Any]:
    """Score technical concepts; a forbidden claim overrides positive hits."""
    concepts = rubric.get("required_concepts", []) if isinstance(rubric, dict) else []
    forbidden = rubric.get("forbidden_claims", []) if isinstance(rubric, dict) else []
    forbidden_hits = forbidden_claim_matches(answer, forbidden if isinstance(forbidden, list) else [])
    names = [str(concept.get("name", "?")) for concept in concepts if isinstance(concept, dict)]
    if forbidden_hits:
        return {
            "matched_concepts": [],
            "unmatched_concepts": names,
            "forbidden_hits": forbidden_hits,
            "technical_points": 0,
            "technical_max_points": len(names),
        }
    matched = [
        str(concept.get("name", "?"))
        for concept in concepts
        if isinstance(concept, dict) and concept_matches_answer(answer, concept)
    ]
    return {
        "matched_concepts": matched,
        "unmatched_concepts": [name for name in names if name not in matched],
        "forbidden_hits": [],
        "technical_points": len(matched),
        "technical_max_points": len(names),
    }


def prompt_text(record: dict[str, Any]) -> str:
    return f"{record.get('instruction', '')}\n{record.get('input', '')}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json_array(path: Path) -> list[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取或解析 JSON：{path}: {exc}") from exc
    if not isinstance(payload, list):
        raise ValueError(f"顶层必须是 JSON array：{path}")
    if not all(isinstance(item, dict) for item in payload):
        raise ValueError(f"array 中每条记录必须是 object：{path}")
    return payload


def _add(errors: list[str], sample_id: str, message: str) -> None:
    errors.append(f"{sample_id}: {message}")


def validate_sample_schema(sample: dict[str, Any], index: int = 0) -> list[str]:
    errors: list[str] = []
    sample_id = sample.get("id") if isinstance(sample.get("id"), str) else f"index[{index}]"

    for field, expected_type in TOP_LEVEL_FIELDS.items():
        if field not in sample:
            _add(errors, sample_id, f"缺少字段 {field}")
        elif not isinstance(sample[field], expected_type):
            _add(errors, sample_id, f"字段 {field} 类型应为 {expected_type.__name__}")

    if errors and not isinstance(sample.get("rubric"), dict):
        return errors
    if isinstance(sample.get("instruction"), str) and not sample["instruction"].strip():
        _add(errors, sample_id, "instruction 不能为空")
    if isinstance(sample.get("reference_answer"), str) and not sample["reference_answer"].strip():
        _add(errors, sample_id, "reference_answer 不能为空")

    rubric = sample.get("rubric", {})
    for field, expected_type in RUBRIC_FIELDS.items():
        if field not in rubric:
            _add(errors, sample_id, f"rubric 缺少字段 {field}")
        elif not isinstance(rubric[field], expected_type):
            _add(errors, sample_id, f"rubric.{field} 类型应为 {expected_type.__name__}")

    expected_format = rubric.get("expected_format")
    if isinstance(expected_format, dict):
        for field, expected_type in FORMAT_FIELDS.items():
            value = expected_format.get(field)
            if field not in expected_format:
                _add(errors, sample_id, f"expected_format 缺少字段 {field}")
            elif not isinstance(value, expected_type) or (
                expected_type is int and isinstance(value, bool)
            ):
                _add(errors, sample_id, f"expected_format.{field} 类型错误")
        format_type = expected_format.get("type")
        if isinstance(format_type, str) and format_type not in ALLOWED_FORMATS:
            _add(errors, sample_id, f"非法 expected_format.type: {format_type}")
        if isinstance(expected_format.get("min_items"), int) and expected_format["min_items"] < 0:
            _add(errors, sample_id, "expected_format.min_items 不能为负数")
        fields = expected_format.get("required_fields")
        if isinstance(fields, list) and not all(isinstance(field, str) and field for field in fields):
            _add(errors, sample_id, "expected_format.required_fields 必须是非空字符串列表")

    for concept_field in ("required_concepts", "optional_concepts"):
        concepts = rubric.get(concept_field)
        if not isinstance(concepts, list):
            continue
        if concept_field == "required_concepts" and not concepts:
            _add(errors, sample_id, "required_concepts 不能为空")
        for concept_index, concept in enumerate(concepts):
            if not isinstance(concept, dict):
                _add(errors, sample_id, f"{concept_field}[{concept_index}] 必须是 object")
                continue
            if not isinstance(concept.get("name"), str) or not concept.get("name", "").strip():
                _add(errors, sample_id, f"{concept_field}[{concept_index}].name 无效")
            any_of = concept.get("any_of")
            if not isinstance(any_of, list) or not any_of or not all(
                isinstance(term, str) and term.strip() for term in any_of
            ):
                _add(errors, sample_id, f"{concept_field}[{concept_index}].any_of 无效")

    forbidden = rubric.get("forbidden_claims")
    if isinstance(forbidden, list) and not all(isinstance(item, str) and item.strip() for item in forbidden):
        _add(errors, sample_id, "forbidden_claims 必须是非空字符串列表")

    task_type = sample.get("task_type")
    should_abstain = rubric.get("should_abstain")
    if task_type == "insufficient_information" and should_abstain is not True:
        _add(errors, sample_id, "insufficient_information 必须 should_abstain=true")
    if task_type != "insufficient_information" and should_abstain is True:
        _add(errors, sample_id, "非 insufficient_information 不应 should_abstain=true")
    if task_type == "structured_output" and isinstance(expected_format, dict):
        if expected_format.get("type") == "free_text":
            _add(errors, sample_id, "structured_output 不得使用 free_text")

    return errors


def validate_rubric_quality(
    sample: dict[str, Any], index: int = 0
) -> tuple[list[str], list[str]]:
    """Apply static quality gates without pretending to prove synonymy."""
    errors: list[str] = []
    warnings: list[str] = []
    sample_id = str(sample.get("id", f"index[{index}]"))
    rubric = sample.get("rubric", {})
    concepts = rubric.get("required_concepts", []) if isinstance(rubric, dict) else []
    seen_names: set[str] = set()
    blacklist = {normalize_scoring_text(term) for term in OVERBROAD_ANY_OF_TERMS}
    if not isinstance(concepts, list):
        return errors, warnings
    for concept_index, concept in enumerate(concepts):
        if not isinstance(concept, dict):
            continue
        name = str(concept.get("name", "")).strip()
        if name in seen_names:
            _add(errors, sample_id, f"required_concepts 存在重复 name: {name}")
        seen_names.add(name)
        terms = concept.get("any_of", [])
        if not isinstance(terms, list):
            continue
        if len(terms) > 3:
            _add(errors, sample_id, f"required concept“{name}”的 any_of 超过 3 个表达")
        normalized_terms: list[str] = []
        for term in terms:
            if not isinstance(term, str):
                continue
            normalized = normalize_scoring_text(term)
            compact = re.sub(r"\s+", "", normalized)
            if normalized in blacklist:
                _add(errors, sample_id, f"any_of 使用过宽表达: {term}")
            if len(compact) <= 3:
                _add(errors, sample_id, f"any_of 使用 1～3 字符泛化词: {term}")
            normalized_terms.append(normalized)
        if len(normalized_terms) != len(set(normalized_terms)):
            _add(errors, sample_id, f"required concept“{name}”含归一化后重复表达")
        if len(terms) > 1:
            warnings.append(
                f"{sample_id}: required concept“{name}”含多个 any_of；"
                "静态脚本无法证明它们语义等价，需人工复核"
            )
    return errors, warnings


def validate_score_components(
    sample: dict[str, Any], index: int = 0, *, required: bool = False
) -> list[str]:
    """Ensure technical-content and format points are recorded separately."""
    errors: list[str] = []
    sample_id = str(sample.get("id", f"index[{index}]"))
    rubric = sample.get("rubric", {})
    if not isinstance(rubric, dict):
        return errors
    scoring = rubric.get("score_components")
    if scoring is None and not required:
        return errors
    if not isinstance(scoring, dict):
        _add(errors, sample_id, "rubric.score_components 缺失或类型错误")
        return errors
    technical = scoring.get("technical_content")
    formatting = scoring.get("format_compliance")
    expected_technical = len(rubric.get("required_concepts", []))
    format_type = rubric.get("expected_format", {}).get("type")
    expected_format_points = 0 if format_type == "free_text" else 1
    if not isinstance(technical, dict) or technical.get("max_points") != expected_technical:
        _add(errors, sample_id, "technical_content.max_points 必须等于 required_concepts 数量")
    elif technical.get("basis") != "required_concepts":
        _add(errors, sample_id, "technical_content.basis 必须为 required_concepts")
    if not isinstance(formatting, dict) or formatting.get("max_points") != expected_format_points:
        _add(errors, sample_id, "format_compliance.max_points 与 expected_format 不一致")
    elif formatting.get("basis") != "expected_format":
        _add(errors, sample_id, "format_compliance.basis 必须为 expected_format")
    if scoring.get("record_separately") is not True:
        _add(errors, sample_id, "技术内容分与格式分必须分开记录")
    return errors


def validate_reference_details(
    sample: dict[str, Any], index: int = 0
) -> tuple[list[str], list[str]]:
    content_errors: list[str] = []
    format_errors: list[str] = []
    sample_id = sample.get("id", f"index[{index}]")
    answer = sample.get("reference_answer", "")
    if not isinstance(answer, str):
        return content_errors, format_errors
    rubric = sample.get("rubric", {})
    if not isinstance(rubric, dict):
        return content_errors, format_errors

    concepts = rubric.get("required_concepts", [])
    if isinstance(concepts, list):
        for concept in concepts:
            if not isinstance(concept, dict) or not isinstance(concept.get("any_of"), list):
                continue
            terms = [term for term in concept["any_of"] if isinstance(term, str)]
            if terms and not concept_matches_answer(answer, concept):
                _add(content_errors, str(sample_id), f"reference 未覆盖 required concept: {concept.get('name', '?')}")

    forbidden = rubric.get("forbidden_claims", [])
    if isinstance(forbidden, list):
        for claim in forbidden_claim_matches(answer, forbidden):
            _add(content_errors, str(sample_id), f"reference 包含 forbidden claim: {claim}")

    if rubric.get("should_abstain") is True:
        if not any(any(phrase_matches(answer, term) for term in group) for group in ABSTENTION_PHRASES):
            _add(content_errors, str(sample_id), "拒答 reference 未表达信息不足、无法判断或需要补充证据")

    expected_format = rubric.get("expected_format", {})
    if not isinstance(expected_format, dict):
        return content_errors, format_errors
    format_type = expected_format.get("type")
    min_items = expected_format.get("min_items", 0)
    required_fields = expected_format.get("required_fields", [])
    if format_type == "json":
        try:
            parsed = json.loads(answer)
        except json.JSONDecodeError as exc:
            _add(format_errors, str(sample_id), f"JSON 格式 reference 无法解析: {exc.msg}")
        else:
            if not isinstance(parsed, (dict, list)):
                _add(format_errors, str(sample_id), "JSON 格式 reference 必须解析为 object 或 array")
            if required_fields:
                if not isinstance(parsed, dict):
                    _add(format_errors, str(sample_id), "JSON required_fields 要求顶层为 object")
                else:
                    missing = [field for field in required_fields if field not in parsed]
                    if missing:
                        _add(format_errors, str(sample_id), f"JSON 缺少 required_fields: {', '.join(missing)}")
    elif format_type == "checklist":
        count = len(re.findall(r"(?m)^\s*[-*]\s+\[[ xX]\]\s+\S", answer))
        if count < min_items:
            _add(format_errors, str(sample_id), f"checklist 复选框数量不足: {count} < {min_items}")
    elif format_type == "steps":
        count = len(re.findall(r"(?m)^\s*\d+[.)、．]\s*\S", answer))
        if count < min_items:
            _add(format_errors, str(sample_id), f"steps 编号步骤数量不足: {count} < {min_items}")
    elif format_type == "fixed_fields":
        present = [
            field for field in required_fields
            if re.search(rf"(?m)^\s*{re.escape(field)}\s*[:：]", answer)
        ]
        missing = [field for field in required_fields if field not in present]
        if missing:
            _add(format_errors, str(sample_id), f"fixed_fields 缺少字段: {', '.join(missing)}")
        if len(present) < min_items:
            _add(format_errors, str(sample_id), f"fixed_fields 字段数量不足: {len(present)} < {min_items}")
    elif format_type not in {None, "free_text"}:
        _add(format_errors, str(sample_id), f"expected_format 未执行对应解析器: {format_type}")

    return content_errors, format_errors


def validate_reference(sample: dict[str, Any], index: int = 0) -> list[str]:
    content_errors, format_errors = validate_reference_details(sample, index)
    return content_errors + format_errors


def find_duplicate_errors(records: list[dict[str, Any]], label: str = "测试集") -> list[str]:
    errors: list[str] = []
    exact_seen: dict[str, str] = {}
    normalized_seen: dict[str, str] = {}
    for index, record in enumerate(records):
        sample_id = str(record.get("id", f"index[{index}]"))
        text = prompt_text(record)
        normalized = normalize_text(text)
        if text in exact_seen:
            errors.append(f"{label} instruction+input 完全重复: {exact_seen[text]} / {sample_id}")
        else:
            exact_seen[text] = sample_id
        if normalized in normalized_seen:
            errors.append(f"{label} instruction+input 归一化重复: {normalized_seen[normalized]} / {sample_id}")
        else:
            normalized_seen[normalized] = sample_id
    return errors


def compare_with_train(
    train_records: list[dict[str, Any]], test_records: list[dict[str, Any]]
) -> tuple[list[str], list[dict[str, Any]], int, int]:
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    train_exact = {prompt_text(record) for record in train_records}
    train_normalized = {normalize_text(prompt_text(record)) for record in train_records}
    normalized_train = [normalize_text(prompt_text(record)) for record in train_records]

    high_count = 0
    review_count = 0
    for test in test_records:
        test_id = str(test.get("id", "?"))
        raw_prompt = prompt_text(test)
        normalized_prompt = normalize_text(raw_prompt)
        if raw_prompt in train_exact:
            errors.append(f"{test_id}: 与训练集 instruction+input 完全重复")
        if normalized_prompt in train_normalized:
            errors.append(f"{test_id}: 与训练集 instruction+input 归一化重复")

        best_index = -1
        best_score = -1.0
        for index, train_prompt in enumerate(normalized_train):
            score = SequenceMatcher(None, normalized_prompt, train_prompt, autojunk=False).ratio()
            if score > best_score:
                best_index = index
                best_score = score
        if best_score >= 0.85:
            high_count += 1
            errors.append(f"{test_id}: 与训练集最高相似度 {best_score:.4f} >= 0.85")
        elif best_score >= 0.70:
            review_count += 1
        rows.append(
            {
                "test_id": test_id,
                "test_instruction": test.get("instruction", ""),
                "nearest_train_instruction": train_records[best_index].get("instruction", "") if best_index >= 0 else "",
                "similarity": round(best_score, 6),
                "review_status": "pending",
                "reviewer_notes": "",
            }
        )
    return errors, rows, high_count, review_count


def validate_dataset(
    train_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    *,
    enforce_targets: bool = True,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    ids = [record.get("id") for record in test_records]
    duplicate_ids = sorted(str(item) for item, count in Counter(ids).items() if count > 1)
    if duplicate_ids:
        errors.append(f"重复 id: {', '.join(duplicate_ids)}")

    schema_errors: list[str] = []
    reference_content_errors: list[str] = []
    format_errors: list[str] = []
    rubric_quality_errors: list[str] = []
    rubric_quality_warnings: list[str] = []
    for index, record in enumerate(test_records):
        schema_errors.extend(validate_sample_schema(record, index))
        content, formatting = validate_reference_details(record, index)
        reference_content_errors.extend(content)
        format_errors.extend(formatting)
        quality_errors, quality_warnings = validate_rubric_quality(record, index)
        rubric_quality_errors.extend(quality_errors)
        rubric_quality_warnings.extend(quality_warnings)
    errors.extend(schema_errors)
    errors.extend(reference_content_errors)
    errors.extend(format_errors)
    errors.extend(rubric_quality_errors)
    warnings.extend(rubric_quality_warnings)
    errors.extend(find_duplicate_errors(test_records))

    domain_distribution = dict(sorted(Counter(record.get("domain") for record in test_records).items()))
    task_distribution = dict(sorted(Counter(record.get("task_type") for record in test_records).items()))
    difficulty_distribution = dict(sorted(Counter(record.get("difficulty") for record in test_records).items()))
    non_empty_input_count = sum(bool(str(record.get("input", "")).strip()) for record in test_records)
    abstention_count = sum(record.get("rubric", {}).get("should_abstain") is True for record in test_records)
    structured_count = sum(record.get("task_type") == "structured_output" for record in test_records)
    log_config_count = sum(
        record.get("task_type") in {"log_analysis", "command_config_explanation"}
        for record in test_records
    )

    if enforce_targets:
        if len(test_records) != 60:
            errors.append(f"样本总数应为 60，实际为 {len(test_records)}")
        if domain_distribution != EXPECTED_DOMAINS:
            errors.append(f"domain 分布不符合目标: {domain_distribution}")
        if task_distribution != EXPECTED_TASK_TYPES:
            errors.append(f"task_type 分布不符合目标: {task_distribution}")
        if difficulty_distribution != EXPECTED_DIFFICULTIES:
            errors.append(f"difficulty 分布不符合目标: {difficulty_distribution}")
        if non_empty_input_count < 36:
            errors.append(f"非空 input 至少 36，实际为 {non_empty_input_count}")
        if abstention_count != 6:
            errors.append(f"should_abstain 样本应为 6，实际为 {abstention_count}")
        if structured_count != 6:
            errors.append(f"structured_output 样本应为 6，实际为 {structured_count}")
        if log_config_count < 10:
            errors.append(f"日志或配置类样本至少 10，实际为 {log_config_count}")

    train_errors, similarity_rows, high_count, review_count = compare_with_train(train_records, test_records)
    errors.extend(train_errors)
    for row in similarity_rows:
        if 0.70 <= row["similarity"] < 0.85:
            warnings.append(
                f"{row['test_id']}: 与训练题“{row['nearest_train_instruction']}”相似度 {row['similarity']:.4f}，需人工复核"
            )

    return {
        "status": "pass" if not errors else "fail",
        "sample_count": len(test_records),
        "domain_distribution": domain_distribution,
        "task_type_distribution": task_distribution,
        "difficulty_distribution": difficulty_distribution,
        "non_empty_input_count": non_empty_input_count,
        "log_config_count": log_config_count,
        "abstention_count": abstention_count,
        "structured_output_count": structured_count,
        "schema_error_count": len(schema_errors),
        "required_concepts_error_count": len(reference_content_errors),
        "format_error_count": len(format_errors),
        "rubric_quality_error_count": len(rubric_quality_errors),
        "rubric_manual_review_warning_count": len(rubric_quality_warnings),
        "internal_duplicate_count": sum("测试集 instruction+input" in item for item in errors),
        "train_high_similarity_count": high_count,
        "train_review_similarity_count": review_count,
        "errors": errors,
        "warnings": warnings,
        "similarity_rows": similarity_rows,
    }


def _markdown_distribution(values: dict[str, int]) -> str:
    lines = ["| 值 | 数量 |", "| --- | ---: |"]
    lines.extend(f"| `{key}` | {count} |" for key, count in values.items())
    return "\n".join(lines)


def write_audit_reports(audit: dict[str, Any], report_dir: Path, test_sha256: str) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    serializable = {key: value for key, value in audit.items() if key != "similarity_rows"}
    serializable["test_sha256"] = test_sha256
    (report_dir / "dataset_audit.json").write_text(
        json.dumps(serializable, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    review_rows = [
        row for row in audit["similarity_rows"] if 0.70 <= row["similarity"] < 0.85
    ]
    with (report_dir / "similarity_review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "test_id",
                "test_instruction",
                "nearest_train_instruction",
                "similarity",
                "review_status",
                "reviewer_notes",
            ),
        )
        writer.writeheader()
        writer.writerows(review_rows)

    readiness = (
        "自动校验通过，但状态仍为 `draft_for_manual_review`；应完成人工审核后再进入推理。"
        if audit["status"] == "pass"
        else "自动校验未通过，不能进入 Base/LoRA 评测。"
    )
    warnings = "\n".join(f"- {item}" for item in audit["warnings"]) or "- 无 0.70～0.85 复核项。"
    errors = "\n".join(f"- {item}" for item in audit["errors"]) or "- 无。"
    markdown = f"""# V2 测试集审计报告

## 1. 数据规模

- 样本数：{audit['sample_count']}
- 测试集 SHA-256：`{test_sha256}`
- 自动校验状态：`{audit['status']}`

## 2. 领域分布

{_markdown_distribution(audit['domain_distribution'])}

## 3. 任务类型分布

{_markdown_distribution(audit['task_type_distribution'])}

## 4. 难度分布

{_markdown_distribution(audit['difficulty_distribution'])}

## 5. 上下文与日志覆盖

- 非空 input：{audit['non_empty_input_count']}
- 日志或配置类：{audit['log_config_count']}

## 6. 拒答与结构化输出覆盖

- 拒答任务：{audit['abstention_count']}
- 结构化输出任务：{audit['structured_output_count']}

## 7. Schema 校验

- Schema 错误：{audit['schema_error_count']}

## 8. Required Concepts 自检

- 技术内容自检错误：{audit['required_concepts_error_count']}
- 格式解析错误：{audit['format_error_count']}
- Rubric 静态质量错误：{audit['rubric_quality_error_count']}
- any_of 同义性人工复核警告：{audit['rubric_manual_review_warning_count']}

## 9. 测试集内部重复

- 完全或归一化重复错误：{audit['internal_duplicate_count']}

## 10. 与训练集重复检查

- 相似度 >= 0.85：{audit['train_high_similarity_count']}
- 完全或归一化重复也会作为错误列入下方。

## 11. 高相似度人工复核项

- 0.70 <= 相似度 < 0.85：{audit['train_review_similarity_count']}

{warnings}

## 12. 当前是否可进入 Base/LoRA 评测

{readiness}

### 自动校验错误

{errors}
"""
    (report_dir / "dataset_audit.md").write_text(markdown, encoding="utf-8")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--test-file", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        train_records = load_json_array(args.train_file)
        test_records = load_json_array(args.test_file)
        test_sha256 = sha256_file(args.test_file)
    except ValueError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    audit = validate_dataset(train_records, test_records)
    write_audit_reports(audit, args.report_dir, test_sha256)
    print(f"status={audit['status']}")
    print(f"sample_count={audit['sample_count']}")
    print(f"non_empty_input_count={audit['non_empty_input_count']}")
    print(f"log_config_count={audit['log_config_count']}")
    print(f"abstention_count={audit['abstention_count']}")
    print(f"structured_output_count={audit['structured_output_count']}")
    print(f"similarity_gte_0_85={audit['train_high_similarity_count']}")
    print(f"similarity_0_70_to_0_85={audit['train_review_similarity_count']}")
    print(f"test_sha256={test_sha256}")
    for warning in audit["warnings"]:
        print(f"[WARN] {warning}")
    for error in audit["errors"]:
        print(f"[FAIL] {error}", file=sys.stderr)
    return 0 if audit["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
