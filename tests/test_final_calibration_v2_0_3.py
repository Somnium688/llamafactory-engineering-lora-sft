from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.calibration_policy import (
    CALIBRATION_DOMAIN_ORDER,
    assert_frozen_generation_config,
    primary_holdout_sample_ids,
    select_coverage_calibration_samples,
)
from src.evaluation.inference_contract import (
    COVERAGE_PATH,
    GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS,
    GENERATION_CONFIG,
    GENERATION_CONFIG_PATH,
    HOLDOUT_PATH,
    HOLDOUT_SCORING_POLICY,
    sha256_file,
)


class FinalCalibrationPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.coverage = json.loads(COVERAGE_PATH.read_text(encoding="utf-8"))
        cls.holdout = json.loads(HOLDOUT_PATH.read_text(encoding="utf-8"))

    def test_calibration_samples_are_strictly_from_coverage(self) -> None:
        selected = select_coverage_calibration_samples(self.coverage)
        coverage_ids = {sample["id"] for sample in self.coverage}
        holdout_ids = {sample["id"] for sample in self.holdout}
        self.assertTrue(all(sample["id"] in coverage_ids for sample in selected))
        self.assertTrue(all(sample["id"] not in holdout_ids for sample in selected))
        self.assertEqual(
            [sample["id"] for sample in selected],
            [
                "rag_log_006",
                "agent_log_006",
                "lora_log_006",
                "pyenv_log_006",
                "wifi_log_006",
                "general_log_006",
            ],
        )

    def test_six_domains_have_exactly_one_sample_each(self) -> None:
        selected = select_coverage_calibration_samples(self.coverage)
        self.assertEqual([sample["domain"] for sample in selected], list(CALIBRATION_DOMAIN_ORDER))
        self.assertEqual(len({sample["domain"] for sample in selected}), 6)

    def test_exposed_holdout_samples_are_not_in_primary_32(self) -> None:
        primary = primary_holdout_sample_ids(self.holdout)
        self.assertEqual(len(primary), 32)
        self.assertTrue(set(primary).isdisjoint(GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS))

    def test_primary_and_secondary_counts_are_32_and_36(self) -> None:
        self.assertEqual(HOLDOUT_SCORING_POLICY["primary_sample_count"], 32)
        self.assertEqual(HOLDOUT_SCORING_POLICY["secondary_sample_count"], 36)
        self.assertEqual(len(primary_holdout_sample_ids(self.holdout)), 32)
        self.assertEqual(len(self.holdout), 36)

    def test_generation_config_is_exact_without_extra_constraints(self) -> None:
        self.assertEqual(
            GENERATION_CONFIG,
            {
                "do_sample": False,
                "max_new_tokens": 768,
                "num_beams": 1,
                "repetition_penalty": 1.05,
                "use_cache": True,
                "seed": 42,
                "eos_token_id": 151645,
                "pad_token_id": 151643,
            },
        )
        for forbidden in ("no_repeat_ngram_size", "temperature", "top_p", "top_k"):
            self.assertNotIn(forbidden, GENERATION_CONFIG)

    def test_frozen_generation_config_detects_any_later_change(self) -> None:
        expected = sha256_file(GENERATION_CONFIG_PATH)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "generation.json"
            path.write_bytes(GENERATION_CONFIG_PATH.read_bytes())
            assert_frozen_generation_config(path, expected)
            path.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed after calibration"):
                assert_frozen_generation_config(path, expected)


if __name__ == "__main__":
    unittest.main()
