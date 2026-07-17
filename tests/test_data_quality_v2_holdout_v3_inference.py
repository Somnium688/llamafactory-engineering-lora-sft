from __future__ import annotations

import unittest

from scripts.run_data_quality_v2_holdout_v3 import (
    FORBIDDEN_RAW_RESULT_FIELDS,
    ROLE_ORDER,
    ROLE_SPECS,
    absolute_expression_matches,
    behavior_summary,
    build_blind_pairs,
    nearest_rank_p90,
)


def result(evaluation_id: str, role: str, response: str = "这是完整回答。") -> dict[str, object]:
    return {
        "evaluation_id": evaluation_id,
        "prompt_hash": "a" * 64,
        "response": response,
        "completion_tokens": 10,
        "error": None,
        "eos_completed": True,
        "reached_max_tokens": False,
        "generation_complete": True,
        "severe_repetition": False,
        "too_short": True,
        "extreme_length": False,
        "absolute_expression_risk": False,
        "structured_format": {"applicable": role == "base", "valid": role == "base"},
    }


class HoldoutV3ProtocolTests(unittest.TestCase):
    def test_raw_schema_allows_difficulty_but_forbids_scoring_sources(self) -> None:
        self.assertNotIn("difficulty", FORBIDDEN_RAW_RESULT_FIELDS)
        self.assertIn("reference_answer", FORBIDDEN_RAW_RESULT_FIELDS)
        self.assertIn("rubric", FORBIDDEN_RAW_RESULT_FIELDS)

    def test_roles_use_only_expected_adapter_paths(self) -> None:
        self.assertIsNone(ROLE_SPECS["base"]["adapter_path"])
        self.assertEqual(ROLE_SPECS["baseline_adapter_v1"]["adapter_path"], "outputs/qwen25_05b_lora")
        self.assertEqual(
            ROLE_SPECS["data_quality_v2_adapter"]["adapter_path"],
            "outputs/qwen25_05b_lora_data_v2",
        )

    def test_absolute_expression_risk_is_deterministic(self) -> None:
        self.assertEqual(absolute_expression_matches("该修改保证能够解决问题。"), ["保证能够解决"])
        self.assertEqual(absolute_expression_matches("该证据只支持候选原因。"), [])

    def test_nearest_rank_p90(self) -> None:
        self.assertEqual(nearest_rank_p90(list(range(1, 25))), 22)
        self.assertEqual(nearest_rank_p90([]), 0)

    def test_behavior_summary_does_not_claim_correctness(self) -> None:
        rows = [result("s1", "base"), result("s2", "new")]
        summary = behavior_summary(rows)
        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["generation_complete_count"], 2)
        self.assertNotIn("technical", summary)

    def test_blind_pairs_are_deterministic_and_identity_free(self) -> None:
        samples = [
            {"id": "s1", "domain": "d", "task_type": "t", "instruction": "问题", "input": "上下文"}
        ]
        rows = {role: [result("s1", role, role + " answer")] for role in ROLE_ORDER}
        first, first_mapping = build_blind_pairs(samples, rows, seed=7)
        second, second_mapping = build_blind_pairs(samples, rows, seed=7)
        self.assertEqual((first, first_mapping), (second, second_mapping))
        self.assertEqual(len(first), 3)
        self.assertTrue(
            all(not any(term in key for term in ("role", "adapter", "variant")) for row in first for key in row)
        )
        self.assertEqual(len({tuple(sorted((row["answer_a_model_role"], row["answer_b_model_role"]))) for row in first_mapping}), 3)


if __name__ == "__main__":
    unittest.main()
