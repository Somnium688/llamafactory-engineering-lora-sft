from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from scripts.validate_holdout_v3 import compare_with_v2, validate_holdout_v3


ROOT = Path(__file__).resolve().parents[1]


class HoldoutV3ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train = json.loads((ROOT / "data/engineering_train.json").read_text(encoding="utf-8"))
        cls.v2 = []
        for name in ("engineering_eval_coverage_v2.json", "engineering_eval_holdout_v2.json"):
            cls.v2.extend(json.loads((ROOT / "data/evaluation" / name).read_text(encoding="utf-8")))
        cls.v3 = json.loads(
            (ROOT / "data/evaluation/engineering_eval_holdout_v3_draft.json").read_text(
                encoding="utf-8"
            )
        )

    def test_repository_v3_draft_passes(self) -> None:
        audit = validate_holdout_v3(self.v3, self.train, self.v2)
        self.assertEqual(audit["errors"], [])
        self.assertEqual(audit["sample_count"], 24)
        self.assertEqual(audit["leakage_distribution"], {"low": 18, "medium": 6})

    def test_non_draft_status_fails(self) -> None:
        records = copy.deepcopy(self.v3)
        records[0]["status"] = "frozen"
        audit = validate_holdout_v3(records, self.train, self.v2)
        self.assertTrue(any("status must be draft_for_review" in error for error in audit["errors"]))

    def test_high_leakage_fails(self) -> None:
        records = copy.deepcopy(self.v3)
        records[0]["leakage_review"]["risk"] = "high"
        audit = validate_holdout_v3(records, self.train, self.v2)
        self.assertTrue(any("high leakage must be 0" in error for error in audit["errors"]))

    def test_v2_exact_duplicate_fails(self) -> None:
        records = copy.deepcopy(self.v3)
        records[0]["instruction"] = self.v2[0]["instruction"]
        records[0]["input"] = self.v2[0]["input"]
        errors, _, _, _ = compare_with_v2(self.v2, records)
        self.assertTrue(any("duplicate with V2" in error for error in errors))

    def test_missing_technical_self_check_fails(self) -> None:
        records = copy.deepcopy(self.v3)
        del records[0]["technical_reference_review"]
        audit = validate_holdout_v3(records, self.train, self.v2)
        self.assertTrue(any("technical_reference_review is missing" in error for error in audit["errors"]))


if __name__ == "__main__":
    unittest.main()
