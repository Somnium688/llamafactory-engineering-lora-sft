from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class V210RegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = json.loads(
            (ROOT / "reports/v2_1/baseline_registry.json").read_text(encoding="utf-8")
        )
        cls.experiments = yaml.safe_load(
            (ROOT / "configs/experiments/v2_1_experiments.yaml").read_text(encoding="utf-8")
        )

    def test_baseline_identity_and_hashes_match_current_artifacts(self) -> None:
        registry = self.registry
        self.assertEqual(registry["adapter_name"], "baseline_adapter_v1")
        weights = registry["adapter_artifacts"]["weights"]
        adapter_config = registry["adapter_artifacts"]["adapter_config"]
        dataset = registry["training_dataset"]
        config = registry["training_configuration"]
        final = registry["v2_final_evaluation"]
        for item in (weights, adapter_config, dataset):
            self.assertEqual(sha256(ROOT / item["path"]), item["sha256"])
        self.assertEqual(sha256(ROOT / config["path"]), config["sha256"])
        self.assertEqual(sha256(ROOT / final["manifest_path"]), final["manifest_sha256"])
        self.assertEqual((ROOT / weights["path"]).stat().st_size, weights["size_bytes"])

    def test_baseline_records_required_v2_metrics(self) -> None:
        final = self.registry["v2_final_evaluation"]
        self.assertEqual(final["primary_holdout_preference_counts"], {
            "base": 4, "lora": 14, "tie": 11, "uncertain": 3
        })
        self.assertEqual(final["major_factual_error"]["base"]["count"], 24)
        self.assertEqual(final["major_factual_error"]["lora"]["count"], 14)
        self.assertEqual(final["dimension_means"]["lora"]["technical_correctness"], 0.65625)
        self.assertEqual(final["generation_behavior"]["lora"]["severe_repetition_rate"], 0.0)

    def test_experiment_registry_has_E0_through_E3(self) -> None:
        experiments = self.experiments["experiments"]
        self.assertEqual([item["experiment_id"] for item in experiments], ["E0", "E1", "E2", "E3"])
        by_id = {item["experiment_id"]: item for item in experiments}
        self.assertEqual(by_id["E0"]["status"], "archived_read_only")
        self.assertEqual(by_id["E3"]["status"], "reserved_not_configured")
        self.assertIn("E1_and_E2_complete", by_id["E3"]["validation_strategy"]["prerequisite"])

    def test_E1_E2_share_data_split_and_lora_parameters(self) -> None:
        by_id = {item["experiment_id"]: item for item in self.experiments["experiments"]}
        e1, e2 = by_id["E1"], by_id["E2"]
        self.assertEqual(e1["dataset_version"], e2["dataset_version"])
        self.assertEqual(e1["seed"], e2["seed"])
        self.assertEqual(e1["template"], e2["template"])
        self.assertEqual(e1["lora_parameters"], e2["lora_parameters"])
        self.assertEqual(
            e1["validation_strategy"]["split_manifest"],
            e2["validation_strategy"]["split_manifest"],
        )


if __name__ == "__main__":
    unittest.main()
