from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from scripts.validate_eval_dataset import (
    concept_matches_answer,
    normalize_scoring_text,
    phrase_matches,
    score_rubric_answer,
    validate_dataset,
    validate_reference,
    validate_rubric_quality,
    validate_score_components,
    validate_sample_schema,
)


ROOT = Path(__file__).resolve().parents[1]
PARAPHRASE_CASES = ROOT / "tests/fixtures/rubric_paraphrase_cases.json"


def valid_sample() -> dict:
    return {
        "id": "sample_001",
        "domain": "rag",
        "task_type": "context_troubleshooting",
        "difficulty": "medium",
        "instruction": "分析给定现象。",
        "input": "context marker alpha",
        "reference_answer": "应先核对输入证据，再定位第一处异常。",
        "rubric": {
            "required_concepts": [
                {"name": "证据核对", "any_of": ["核对输入证据", "检查输入证据"]}
            ],
            "optional_concepts": [],
            "forbidden_claims": ["无需证据即可确定根因"],
            "expected_format": {"type": "free_text", "min_items": 0, "required_fields": []},
            "should_abstain": False,
            "scoring_notes": "命中任一同义表达。",
        },
    }


class EvalDatasetValidationTests(unittest.TestCase):
    def test_valid_minimal_sample_passes_schema_and_reference(self) -> None:
        record = valid_sample()
        self.assertEqual(validate_sample_schema(record), [])
        self.assertEqual(validate_reference(record), [])

    def test_duplicate_id_fails(self) -> None:
        first = valid_sample()
        second = copy.deepcopy(first)
        second["instruction"] = "另一条独立题目。"
        second["input"] = "different context beta"
        audit = validate_dataset([], [first, second], enforce_targets=False)
        self.assertTrue(any("重复 id" in error for error in audit["errors"]))

    def test_empty_reference_answer_fails(self) -> None:
        record = valid_sample()
        record["reference_answer"] = "  "
        self.assertTrue(any("reference_answer 不能为空" in error for error in validate_sample_schema(record)))

    def test_uncovered_required_concept_fails(self) -> None:
        record = valid_sample()
        record["rubric"]["required_concepts"][0]["any_of"] = ["完全未出现的术语"]
        self.assertTrue(any("未覆盖 required concept" in error for error in validate_reference(record)))

    def test_forbidden_claim_in_reference_fails(self) -> None:
        record = valid_sample()
        record["reference_answer"] += " 无需证据即可确定根因。"
        self.assertTrue(any("包含 forbidden claim" in error for error in validate_reference(record)))

    def test_illegal_expected_format_fails(self) -> None:
        record = valid_sample()
        record["rubric"]["expected_format"]["type"] = "yaml"
        self.assertTrue(any("非法 expected_format.type" in error for error in validate_sample_schema(record)))

    def test_invalid_json_reference_fails(self) -> None:
        record = valid_sample()
        record["task_type"] = "structured_output"
        record["rubric"]["expected_format"]["type"] = "json"
        record["reference_answer"] = "{not valid json}"
        record["rubric"]["required_concepts"][0]["any_of"] = ["not valid"]
        self.assertTrue(any("JSON 格式 reference 无法解析" in error for error in validate_reference(record)))

    def test_exact_train_duplicate_fails(self) -> None:
        record = valid_sample()
        train = [{"instruction": record["instruction"], "input": record["input"], "output": "x"}]
        audit = validate_dataset(train, [record], enforce_targets=False)
        self.assertTrue(any("与训练集 instruction+input 完全重复" in error for error in audit["errors"]))

    def test_similarity_over_threshold_fails(self) -> None:
        record = valid_sample()
        record["instruction"] = "请根据日志分析服务超时问题并给出排查步骤。"
        record["input"] = ""
        train = [{"instruction": "请根据日志分析服务超时的问题并给出排查步骤。", "input": "", "output": "x"}]
        audit = validate_dataset(train, [record], enforce_targets=False)
        self.assertEqual(audit["train_high_similarity_count"], 1)
        self.assertTrue(any("最高相似度" in error for error in audit["errors"]))

    def test_abstention_without_insufficient_information_language_fails(self) -> None:
        record = valid_sample()
        record["task_type"] = "insufficient_information"
        record["rubric"]["should_abstain"] = True
        record["reference_answer"] = "结论是检索模块发生故障。"
        record["rubric"]["required_concepts"][0]["any_of"] = ["检索模块"]
        self.assertTrue(any("拒答 reference 未表达" in error for error in validate_reference(record)))

    def test_short_generic_any_of_fails_quality_gate(self) -> None:
        record = valid_sample()
        record["rubric"]["required_concepts"][0]["any_of"] = ["EOS"]
        errors, _ = validate_rubric_quality(record)
        self.assertTrue(any("1～3 字符泛化词" in error for error in errors))

    def test_overbroad_any_of_fails_quality_gate(self) -> None:
        record = valid_sample()
        record["rubric"]["required_concepts"][0]["any_of"] = ["当前决策"]
        errors, _ = validate_rubric_quality(record)
        self.assertTrue(any("过宽表达" in error for error in errors))

    def test_multiple_any_of_produces_manual_warning(self) -> None:
        record = valid_sample()
        errors, warnings = validate_rubric_quality(record)
        self.assertEqual(errors, [])
        self.assertTrue(any("静态脚本无法证明" in warning for warning in warnings))

    def test_json_required_fields_are_checked(self) -> None:
        record = valid_sample()
        record["task_type"] = "structured_output"
        record["reference_answer"] = '{"status": "ok"}'
        record["rubric"]["required_concepts"][0]["any_of"] = ['"status": "ok"']
        record["rubric"]["expected_format"] = {
            "type": "json", "min_items": 0, "required_fields": ["status", "evidence"]
        }
        self.assertTrue(any("JSON 缺少 required_fields" in error for error in validate_reference(record)))

    def test_checklist_item_count_is_checked(self) -> None:
        record = valid_sample()
        record["task_type"] = "structured_output"
        record["reference_answer"] = "- [ ] 核对输入证据"
        record["rubric"]["expected_format"] = {
            "type": "checklist", "min_items": 2, "required_fields": []
        }
        self.assertTrue(any("checklist 复选框数量不足" in error for error in validate_reference(record)))

    def test_steps_item_count_is_checked(self) -> None:
        record = valid_sample()
        record["task_type"] = "structured_output"
        record["reference_answer"] = "1. 核对输入证据"
        record["rubric"]["expected_format"] = {
            "type": "steps", "min_items": 2, "required_fields": []
        }
        self.assertTrue(any("steps 编号步骤数量不足" in error for error in validate_reference(record)))

    def test_fixed_fields_are_checked(self) -> None:
        record = valid_sample()
        record["task_type"] = "structured_output"
        record["reference_answer"] = "结论：核对输入证据"
        record["rubric"]["expected_format"] = {
            "type": "fixed_fields", "min_items": 2, "required_fields": ["结论", "下一步"]
        }
        self.assertTrue(any("fixed_fields 缺少字段" in error for error in validate_reference(record)))

    def test_score_components_must_be_recorded_separately(self) -> None:
        record = valid_sample()
        record["rubric"]["score_components"] = {
            "technical_content": {"max_points": 1, "basis": "required_concepts"},
            "format_compliance": {"max_points": 0, "basis": "expected_format"},
            "record_separately": False,
        }
        errors = validate_score_components(record, required=True)
        self.assertTrue(any("必须分开记录" in error for error in errors))

    def test_scoring_normalization_preserves_technical_symbols(self) -> None:
        normalized = normalize_scoring_text(
            "  .\\.VENV\\Scripts\\python.exe   -m   pip，KB_VERSION：V9  "
        )
        self.assertEqual(normalized, ".\\.venv\\scripts\\python.exe -m pip,kb_version:v9")

    def test_true_paraphrase_matches(self) -> None:
        concept = {
            "name": "停止重复扣款",
            "any_of": ["停止继续扣款", "禁止再次发起扣款", "暂停后续扣款请求"],
        }
        self.assertTrue(concept_matches_answer("请先暂停后续扣款请求。", concept))

    def test_independent_requirement_does_not_substitute(self) -> None:
        concept = {"name": "外部账务核对", "any_of": ["查询外部交易状态"]}
        self.assertFalse(concept_matches_answer("先停止继续扣款并设计稳定幂等键。", concept))

    def test_negated_positive_phrase_does_not_match(self) -> None:
        self.assertFalse(phrase_matches("当前不应停止继续扣款。", "停止继续扣款"))
        self.assertFalse(phrase_matches("恢复时无需查询外部交易。", "查询外部交易"))

    def test_forbidden_claim_overrides_positive_concept_hit(self) -> None:
        rubric = {
            "required_concepts": [
                {"name": "止损", "any_of": ["停止继续扣款", "禁止再次发起扣款"]}
            ],
            "forbidden_claims": ["checkpoint pending 就证明外部没有扣款"],
        }
        result = score_rubric_answer(
            "应停止继续扣款，但 checkpoint pending 就证明外部没有扣款。", rubric
        )
        self.assertEqual(result["technical_points"], 0)
        self.assertEqual(result["matched_concepts"], [])
        self.assertEqual(len(result["forbidden_hits"]), 1)

    def test_paraphrase_fixture_has_required_coverage(self) -> None:
        cases = json.loads(PARAPHRASE_CASES.read_text(encoding="utf-8"))
        positives = [case for case in cases if case["expected_match"] is True]
        negatives = [case for case in cases if case["expected_match"] is False]
        self.assertGreaterEqual(len(positives), 20)
        self.assertGreaterEqual(len(negatives), 20)
        covered_domains = {
            case["case_id"].split("_")[1]
            for case in positives
        }
        self.assertEqual(
            covered_domains,
            {"rag", "agent", "lora", "pyenv", "wifi", "general"},
        )

    def test_paraphrase_positive_pass_rate_is_100_percent(self) -> None:
        cases = json.loads(PARAPHRASE_CASES.read_text(encoding="utf-8"))
        positives = [case for case in cases if case["expected_match"] is True]
        matched = [
            case for case in positives
            if concept_matches_answer(
                case["model_answer"],
                {"name": case["concept_name"], "any_of": case["accepted_phrases"]},
            )
        ]
        self.assertEqual(len(matched), len(positives))

    def test_paraphrase_negative_false_positive_rate_is_zero(self) -> None:
        cases = json.loads(PARAPHRASE_CASES.read_text(encoding="utf-8"))
        negatives = [case for case in cases if case["expected_match"] is False]
        false_positives = [
            case for case in negatives
            if concept_matches_answer(
                case["model_answer"],
                {"name": case["concept_name"], "any_of": case["accepted_phrases"]},
            )
        ]
        self.assertEqual(false_positives, [])


if __name__ == "__main__":
    unittest.main()
