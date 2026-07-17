import csv
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FROZEN_HASHES = {
    "data/engineering_train.json": "b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d",
    "data/evaluation/engineering_eval_holdout_v3.json": "dc6ff075a7af595bf507fd5ae22f7e4ffe46376c3a2e1c1766b2f11723886435",
    "data/evaluation/engineering_eval_holdout_v3_manifest.json": "9d268692ff40317d9d0289e8f26218ff2e8ff4c0eaad4c79d67ef2a421ad56ba",
    "outputs/qwen25_05b_lora/adapter_model.safetensors": "466056998603a6da5c4a7d0aa8209ad3ddd1c1ca3c4e6ee32e41cd889bf60261",
    "outputs/qwen25_05b_lora/adapter_config.json": "c926041a4e5dab6669b9bd69d2546622912cc5d1a1ce105b4613c0e50801e170",
}
CONFIRMED_DROP = {
    "TRAIN-0091", "TRAIN-0093", "TRAIN-0094", "TRAIN-0097", "TRAIN-0098",
    "TRAIN-0100", "TRAIN-0102", "TRAIN-0103", "TRAIN-0104", "TRAIN-0105",
    "TRAIN-0106", "TRAIN-0118", "TRAIN-0119", "TRAIN-0131", "TRAIN-0133",
    "TRAIN-0138", "TRAIN-0141", "TRAIN-0142", "TRAIN-0157", "TRAIN-0230",
    "TRAIN-0249", "TRAIN-0283",
}
READY_BLUEPRINTS = {
    "BPV2-002", "BPV2-007", "BPV2-009", "BPV2-018", "BPV2-019",
    "BPV2-021", "BPV2-023", "BPV2-027", "BPV2-028", "BPV2-029",
    "BPV2-030", "BPV2-039", "BPV2-040", "BPV2-048", "BPV2-049",
    "BPV2-055",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DataQualityV2FinalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = json.loads((ROOT / "data/engineering_train.json").read_text(encoding="utf-8"))
        cls.candidate = json.loads((ROOT / "data/v2_1/engineering_train_v2_candidate.json").read_text(encoding="utf-8"))
        cls.train = json.loads((ROOT / "data/v2_1/engineering_train_v2.json").read_text(encoding="utf-8"))
        cls.validation = json.loads((ROOT / "data/v2_1/engineering_validation_v2.json").read_text(encoding="utf-8"))
        cls.manifest = json.loads((ROOT / "reports/data_quality_v2/data_v2_manifest.json").read_text(encoding="utf-8"))

    def test_frozen_assets_are_unchanged(self):
        for relative, expected in FROZEN_HASHES.items():
            with self.subTest(relative=relative):
                self.assertEqual(sha256(ROOT / relative), expected)

    def test_json_datasets_parse_and_ids_are_unique(self):
        for name, rows in (("candidate", self.candidate), ("train", self.train), ("validation", self.validation)):
            with self.subTest(name=name):
                ids = [row["sample_id"] for row in rows]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertTrue(all(row["instruction"].strip() and row["output"].strip() for row in rows))

    def test_public_provenance_paths_are_sanitized(self):
        for name, rows in (("candidate", self.candidate), ("train", self.train), ("validation", self.validation)):
            with self.subTest(name=name):
                references = [str(row.get("source_reference", "")) for row in rows]
                self.assertFalse(any("users/" in value.casefold() or "users\\" in value.casefold() for value in references))
                self.assertFalse(any("dream" in value.casefold() or "desktop/" in value.casefold() for value in references))
        record = json.loads(
            (ROOT / "reports/data_quality_v2/path_sanitization_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(record["scope"]["personal_absolute_path_occurrences_replaced"], 87)
        self.assertFalse(record["scope"]["instruction_input_output_changed"])
        self.assertEqual(record["protected_field_comparison"]["mismatch_count"], 0)

    def test_split_is_complete_and_family_isolated(self):
        candidate_ids = {row["sample_id"] for row in self.candidate}
        train_ids = {row["sample_id"] for row in self.train}
        validation_ids = {row["sample_id"] for row in self.validation}
        self.assertFalse(train_ids & validation_ids)
        self.assertEqual(train_ids | validation_ids, candidate_ids)
        train_families = {row["scenario_family_id"] for row in self.train}
        validation_families = {row["scenario_family_id"] for row in self.validation}
        self.assertFalse(train_families & validation_families)

    def test_manifest_hashes_and_counts_match(self):
        for key in ("candidate", "train", "validation"):
            entry = self.manifest[key]
            path = ROOT / entry["path"]
            rows = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(sha256(path), entry["sha256"])
            self.assertEqual(len(rows), entry["sample_count"])
        self.assertTrue(self.manifest["family_isolation_check"]["passed"])
        self.assertEqual(self.manifest["holdout_v3_leakage_check"]["high_similarity_count"], 0)

    def test_drop_and_blueprint_scope_are_enforced(self):
        counts = Counter(row["sample_id"] for row in self.candidate)
        self.assertFalse(CONFIRMED_DROP & counts.keys())
        self.assertNotIn("TRAIN-0181", counts)
        self.assertNotIn("TRAIN-0183", counts)
        for blueprint_id in READY_BLUEPRINTS:
            self.assertEqual(counts[blueprint_id], 1)
        with (ROOT / "reports/data_quality_v2/blueprint_scope_v2.csv").open(encoding="utf-8-sig", newline="") as handle:
            deferred = {row["blueprint_id"] for row in csv.DictReader(handle) if row["final_scope_status"] == "deferred_for_future_iteration"}
        self.assertEqual(len(deferred), 39)
        self.assertFalse(deferred & counts.keys())

    def test_transformation_contract_preserves_required_text(self):
        original_by_id = {f"TRAIN-{i:04d}": row for i, row in enumerate(self.original, 1)}
        for row in self.candidate:
            transformation = row["transformation_type"]
            if transformation == "new_blueprint":
                continue
            source = original_by_id[row["sample_id"]]
            self.assertEqual(row["instruction"], source["instruction"])
            self.assertEqual(row["input"], source.get("input", ""))
            if transformation in {"legacy_keep", "metadata_relabel"}:
                self.assertEqual(row["output"], source["output"])
            elif transformation == "rewritten":
                self.assertNotEqual(row["output"], source["output"])

    def test_dataset_info_keeps_v1_and_registers_both_v2_splits(self):
        dataset_info = json.loads((ROOT / "data/dataset_info.json").read_text(encoding="utf-8"))
        self.assertEqual(dataset_info["engineering_train"]["file_name"], "engineering_train.json")
        self.assertEqual(dataset_info["engineering_train_v2"]["file_name"], "v2_1/engineering_train_v2.json")
        self.assertEqual(dataset_info["engineering_validation_v2"]["file_name"], "v2_1/engineering_validation_v2.json")

    def test_freeze_manifest_matches_frozen_data(self):
        freeze = json.loads(
            (ROOT / "reports/data_quality_v2/data_v2_freeze_manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(freeze["freeze_status"], "frozen_ready_for_manual_training")
        self.assertEqual(freeze["scenario_family_count"], 273)
        self.assertTrue(freeze["family_split_check"]["passed"])
        self.assertEqual(freeze["holdout_v3_leakage_check"]["high_similarity_count"], 0)
        for name, expected_count in (("candidate", 277), ("train", 249), ("validation", 28)):
            artifact = freeze["artifacts"][name]
            self.assertEqual(artifact["sample_count"], expected_count)
            self.assertEqual(artifact["sha256"], sha256(ROOT / artifact["path"]))

    def test_family_consistency_and_training_preflight_are_frozen(self):
        family = json.loads(
            (ROOT / "reports/data_quality_v2/family_consistency_check.json").read_text(encoding="utf-8")
        )
        self.assertEqual(family["status"], "pass_no_change_required")
        self.assertEqual(family["family_size_distribution"], {"1": 269, "2": 4})
        self.assertEqual(family["near_duplicate_cross_family_count"], 0)
        self.assertEqual(family["high_risk_train_validation_candidate_count"], 0)
        self.assertFalse(family["split_changed"])

        diff = json.loads(
            (ROOT / "reports/data_quality_v2/training_config_diff.json").read_text(encoding="utf-8")
        )
        self.assertEqual(diff["new_config"]["sha256"], sha256(ROOT / diff["new_config"]["path"]))
        dry_run = diff["dry_run"]
        self.assertEqual(dry_run["status"], "pass")
        self.assertFalse(dry_run["training_or_inference_executed"])
        self.assertEqual(dry_run["smoke_optimization_steps"], 0)
        checks = dry_run["checks"]
        self.assertEqual(checks["eval_strategy"], checks["save_strategy"])
        self.assertTrue(checks["load_best_model_at_end"])
        self.assertEqual(checks["metric_for_best_model"], "eval_loss")
        self.assertFalse(checks["greater_is_better"])
        self.assertTrue(checks["output_distinct_from_baseline"])


if __name__ == "__main__":
    unittest.main()
