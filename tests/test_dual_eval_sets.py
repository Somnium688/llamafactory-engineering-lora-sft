from __future__ import annotations

import copy
import csv
import json
import unittest
from pathlib import Path

from scripts.validate_dual_eval_sets import (
    APPROVAL,
    COVERAGE_MANIFEST,
    EVALUATION_POLICY,
    FREEZE_STATUS,
    FROZEN_COVERAGE_SHA256,
    FROZEN_HOLDOUT_SHA256,
    FROZEN_TRAIN_SHA256,
    HOLDOUT_MANIFEST,
    validate_coverage,
    validate_freeze_artifacts,
    validate_holdout,
)


ROOT = Path(__file__).resolve().parents[1]


class DualEvalSetValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train = json.loads((ROOT / "data/engineering_train.json").read_text(encoding="utf-8"))
        cls.coverage = json.loads(
            (ROOT / "data/evaluation/engineering_eval_coverage_v2.json").read_text(encoding="utf-8")
        )
        cls.holdout = json.loads(
            (ROOT / "data/evaluation/engineering_eval_holdout_v2.json").read_text(encoding="utf-8")
        )

    def test_coverage_track_error_fails(self) -> None:
        records = copy.deepcopy(self.coverage)
        records[0]["evaluation_track"] = "held_out_generalization"
        audit = validate_coverage(records)
        self.assertTrue(any("coverage evaluation_track" in error for error in audit["errors"]))

    def test_holdout_count_error_fails(self) -> None:
        records = copy.deepcopy(self.holdout[:-1])
        audit = validate_holdout(records, self.train)
        self.assertTrue(any("sample count must be 36" in error for error in audit["errors"]))

    def test_holdout_high_leakage_fails(self) -> None:
        records = copy.deepcopy(self.holdout)
        records[0]["leakage_review"]["risk"] = "high"
        audit = validate_holdout(records, self.train)
        self.assertTrue(any("high leakage must be 0" in error for error in audit["errors"]))

    def test_holdout_medium_over_limit_fails(self) -> None:
        records = copy.deepcopy(self.holdout)
        low = next(item for item in records if item["leakage_review"]["risk"] == "low")
        low["leakage_review"]["risk"] = "medium"
        audit = validate_holdout(records, self.train)
        self.assertTrue(any("medium leakage must be <= 12" in error for error in audit["errors"]))

    def test_holdout_low_below_minimum_fails(self) -> None:
        records = copy.deepcopy(self.holdout)
        low = next(item for item in records if item["leakage_review"]["risk"] == "low")
        low["leakage_review"]["risk"] = "medium"
        audit = validate_holdout(records, self.train)
        self.assertTrue(any("low leakage must be >= 24" in error for error in audit["errors"]))

    def test_unique_scenario_note_missing_fails(self) -> None:
        records = copy.deepcopy(self.holdout)
        records[0]["unique_scenario_note"] = ""
        audit = validate_holdout(records, self.train)
        self.assertTrue(any("unique_scenario_note is missing" in error for error in audit["errors"]))

    def test_old_technical_error_conclusion_fails(self) -> None:
        records = copy.deepcopy(self.coverage)
        target = next(item for item in records if item["id"] == "rag_concept_002")
        target["reference_answer"] += " 版本号用于区分新旧发布并控制检索优先级。"
        audit = validate_coverage(records)
        self.assertTrue(any("old technical error conclusion remains" in error for error in audit["errors"]))

    def test_required_concepts_failure_fails(self) -> None:
        records = copy.deepcopy(self.holdout)
        records[0]["rubric"]["required_concepts"][0]["any_of"] = ["reference 中绝不存在的术语"]
        audit = validate_holdout(records, self.train)
        self.assertTrue(any("reference 未覆盖 required concept" in error for error in audit["errors"]))

    def test_forbidden_claim_in_reference_fails(self) -> None:
        records = copy.deepcopy(self.holdout)
        claim = records[0]["rubric"]["forbidden_claims"][0]
        records[0]["reference_answer"] += " " + claim
        audit = validate_holdout(records, self.train)
        self.assertTrue(any("reference 包含 forbidden claim" in error for error in audit["errors"]))

    def test_invalid_json_reference_fails(self) -> None:
        records = copy.deepcopy(self.holdout)
        target = next(item for item in records if item["rubric"]["expected_format"]["type"] == "json")
        target["reference_answer"] = "{not-json}"
        target["rubric"]["required_concepts"] = [
            {"name": "invalid", "any_of": ["not-json"]},
            {"name": "brace", "any_of": ["{"]},
        ]
        audit = validate_holdout(records, self.train)
        self.assertTrue(any("JSON 格式 reference 无法解析" in error for error in audit["errors"]))

    def test_manual_review_statuses_are_approved(self) -> None:
        review_csv = ROOT / "reports/eval_v2_final/holdout_similarity_review.csv"
        with review_csv.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 36)
        self.assertTrue(all(row["review_status"] == APPROVAL for row in rows))

        review_doc = (ROOT / "docs/eval_v2_final_review.md").read_text(encoding="utf-8")
        approval_cells = [line for line in review_doc.splitlines() if line.startswith("| `")]
        self.assertEqual(len(approval_cells), 43)
        self.assertTrue(all(f"| {APPROVAL} |" in line for line in approval_cells))
        self.assertNotIn("未审核", review_doc)

    def test_six_atomic_required_concepts_are_allowed(self) -> None:
        records = copy.deepcopy(self.holdout)
        target = next(item for item in records if item["id"] == "holdout_rag_003")
        self.assertEqual(len(target["rubric"]["required_concepts"]), 6)
        audit = validate_holdout(records, self.train)
        self.assertFalse(any("required_concepts count" in error for error in audit["errors"]))

    def test_more_than_six_required_concepts_fails(self) -> None:
        records = copy.deepcopy(self.holdout)
        target = records[0]
        target["rubric"]["required_concepts"] = [
            {"name": f"概念{i}", "any_of": ["当前答案中的完整技术表达"]}
            for i in range(7)
        ]
        audit = validate_holdout(records, self.train)
        self.assertTrue(any("required_concepts count must be between 2 and 6" in error for error in audit["errors"]))

    def test_tampered_score_components_fail(self) -> None:
        records = copy.deepcopy(self.holdout)
        records[0]["rubric"]["score_components"]["format_compliance"]["max_points"] = 9
        audit = validate_holdout(records, self.train)
        self.assertTrue(any("format_compliance.max_points" in error for error in audit["errors"]))

    def test_all_references_still_cover_required_concepts(self) -> None:
        coverage_audit = validate_coverage(self.coverage)
        holdout_audit = validate_holdout(self.holdout, self.train)
        self.assertEqual(coverage_audit["reference_content_error_count"], 0)
        self.assertEqual(holdout_audit["reference_content_error_count"], 0)

    def test_single_expression_review_is_approved(self) -> None:
        review_csv = ROOT / "reports/eval_v2_final/single_expression_concepts.csv"
        with review_csv.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 345)
        self.assertTrue(all(row["review_status"] == APPROVAL for row in rows))

    def test_manifests_are_frozen_with_policy_and_hashes(self) -> None:
        expected = (
            (COVERAGE_MANIFEST, FROZEN_COVERAGE_SHA256),
            (HOLDOUT_MANIFEST, FROZEN_HOLDOUT_SHA256),
        )
        for path, dataset_hash in expected:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], FREEZE_STATUS)
            self.assertEqual(manifest["approval"], APPROVAL)
            self.assertEqual(manifest["dataset_sha256"], dataset_hash)
            self.assertEqual(manifest["train_sha256"], FROZEN_TRAIN_SHA256)
            self.assertEqual(manifest["evaluation_policy"], EVALUATION_POLICY)

    def test_freeze_artifacts_pass(self) -> None:
        self.assertEqual(validate_freeze_artifacts(), [])


if __name__ == "__main__":
    unittest.main()
