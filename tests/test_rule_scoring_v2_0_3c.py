from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from scripts.build_blind_review_app import OUTPUT_CSV, OUTPUT_HTML, build_review_records
from scripts.compare_rule_scores import BOOTSTRAP_SEED, bootstrap_pair_difference, pair_rows
from scripts.import_human_review import validate_and_unblind
from scripts.score_frozen_outputs import DEFAULT_MANIFEST, validate_scoring_inputs
from src.evaluation.rule_scorer import generation_behavior, score_response


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "runs/v2_0_3/full_20260715T145729Z"


def rubric(format_type: str = "free_text", **format_values):
    return {
        "required_concepts": [{"name": "停止", "any_of": ["停止扣款", "终止扣款"]}],
        "optional_concepts": [{"name": "审计", "any_of": ["记录审计日志"]}],
        "forbidden_claims": ["无需证据即可确定根因"],
        "expected_format": {"type": format_type, "min_items": 0, "required_fields": []} | format_values,
        "should_abstain": False,
    }


class RuleScorerTests(unittest.TestCase):
    def test_required_concept_counts_at_most_once(self):
        result = score_response("停止扣款。再次停止扣款。", rubric())
        self.assertEqual(result["required_matched"], 1)
        self.assertEqual(len(result["required_matches"]), 1)

    def test_synonym_expression_matches(self):
        self.assertTrue(score_response("应终止扣款。", rubric())["all_required_matched"])

    def test_negation_does_not_match(self):
        self.assertFalse(score_response("不应停止扣款。", rubric())["all_required_matched"])

    def test_forbidden_preserves_concepts_but_forces_strict_failure(self):
        result = score_response("停止扣款；无需证据即可确定根因。", rubric())
        self.assertEqual(result["required_matched"], 1)
        self.assertTrue(result["forbidden_hit"])
        self.assertFalse(result["technical_strict_pass"])

    def test_json_format(self):
        value = rubric("json", min_items=2, required_fields=["status", "next"])
        result = score_response('{"status":"ok","next":"check"}', value)
        self.assertTrue(result["format_valid"])
        self.assertEqual(result["format_details"]["detected_items"], 2)

    def test_json_missing_field_fails(self):
        value = rubric("json", required_fields=["status", "next"])
        result = score_response('{"status":"ok"}', value)
        self.assertFalse(result["format_valid"])
        self.assertEqual(result["format_details"]["missing_fields"], ["next"])

    def test_checklist_format(self):
        value = rubric("checklist", min_items=2)
        self.assertTrue(score_response("- [ ] one\n- [x] two", value)["format_valid"])

    def test_steps_format(self):
        value = rubric("steps", min_items=2)
        self.assertTrue(score_response("1. one\n2、two", value)["format_valid"])

    def test_fixed_fields_requires_nonempty_values(self):
        value = rubric("fixed_fields", min_items=2, required_fields=["结论", "下一步"])
        result = score_response("结论：\n下一步：检查", value)
        self.assertFalse(result["format_valid"])
        self.assertEqual(result["format_details"]["missing_fields"], ["结论"])

    def test_technical_and_format_are_independent(self):
        value = rubric("json", required_fields=["status"])
        result = score_response("停止扣款，但不是 JSON。", value)
        self.assertTrue(result["technical_strict_pass"])
        self.assertFalse(result["format_valid"])

    def test_generation_complete_definition(self):
        raw = {"response": "ok", "error": None, "hit_max_new_tokens": False, "output_tokens": 1, "termination_reason": "eos", "input_truncated": False}
        diag = {"obvious_repetition": False, "repeat_4gram_ratio": 0.0, "repeat_8gram_ratio": 0.0, "last_128_tokens_new_information_ratio": 1.0}
        self.assertTrue(generation_behavior(raw, diag)["generation_complete"])
        diag["obvious_repetition"] = True
        self.assertFalse(generation_behavior(raw, diag)["generation_complete"])


class FrozenAndPairingTests(unittest.TestCase):
    def test_frozen_inputs_and_raw_outputs_validate(self):
        _, raw, diagnostics, errors = validate_scoring_inputs(DEFAULT_MANIFEST)
        self.assertEqual(errors, [])
        self.assertEqual([len(raw[k]) for k in ("base_coverage", "base_holdout", "lora_coverage", "lora_holdout")], [60, 36, 60, 36])
        self.assertEqual(len(diagnostics), 192)

    def test_primary_review_excludes_four_exposed_samples(self):
        records, _ = build_review_records()
        self.assertEqual(len(records), 32)
        self.assertFalse({"holdout_rag_001", "holdout_agent_001", "holdout_lora_001", "holdout_wifi_001"} & {row["sample_id"] for row in records})

    def test_secondary_is_36_and_coverage_is_60(self):
        _, raw, _, errors = validate_scoring_inputs(DEFAULT_MANIFEST)
        self.assertFalse(errors)
        self.assertEqual(len(raw["base_holdout"]), 36)
        self.assertEqual(len(raw["base_coverage"]), 60)

    def test_base_lora_pairing_is_complete(self):
        def row(sample_id, variant):
            return {"sample_id": sample_id, "dataset_track": "coverage", "domain": "d", "task_type": "t", "difficulty": "easy", "rubric_score": {"required_coverage": 1.0, "required_matched": 1, "technical_strict_pass": True, "forbidden_hit": False}, "format_score": {"format_valid": True}, "generation_behavior": {"generation_complete": True, "severe_repetition": False, "hit_max_new_tokens": False}, "abstention_score": {"should_abstain": False, "abstention_strict_pass": None}, "variant": variant}
        pairs = pair_rows([row("a", "base"), row("b", "base")], [row("a", "lora"), row("b", "lora")])
        self.assertEqual([pair["sample_id"] for pair in pairs], ["a", "b"])

    def test_bootstrap_is_reproducible(self):
        pairs = [{"difference": value} for value in (-1.0, 0.0, 1.0)]
        first = bootstrap_pair_difference(pairs, lambda row: row["difference"], random.Random(BOOTSTRAP_SEED))
        second = bootstrap_pair_difference(pairs, lambda row: row["difference"], random.Random(BOOTSTRAP_SEED))
        self.assertEqual(first, second)


class HumanReviewSafetyTests(unittest.TestCase):
    def test_reviewer_page_has_no_identity_or_automatic_score_fields(self):
        text = OUTPUT_HTML.read_text(encoding="utf-8").casefold()
        for leaked in ("answer_a_variant", "answer_b_variant", "adapter_sha256", "blind_mapping", "generation_calibration", "required_coverage", "technical_strict_pass"):
            self.assertNotIn(leaked, text)

    def test_template_scores_are_empty(self):
        import csv
        with OUTPUT_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 32)
        self.assertTrue(all(row["technical_correctness_a"] == "" for row in rows))
        self.assertEqual({row["status"] for row in rows}, {"pending_human_review"})

    def test_incomplete_32_reviews_fail_without_output(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "out"
            with self.assertRaisesRegex(ValueError, "human review validation failed"):
                validate_and_unblind(OUTPUT_CSV, RUN_DIR / "blind_mapping.json", output)
            self.assertFalse((output / "unblinded_human_scores.jsonl").exists())

    def test_mapping_hash_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            bad = Path(temp) / "mapping.json"
            bad.write_text("[]\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                validate_and_unblind(OUTPUT_CSV, bad, Path(temp) / "out")


if __name__ == "__main__":
    unittest.main()
