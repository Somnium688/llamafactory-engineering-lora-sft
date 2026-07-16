from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts.holdout_v3_review import (
    CODEX_ADJUDICATION_INPUT_FIELDS,
    CODEX_REVIEWER_TYPE,
    DEFAULT_DRAFT,
    EXTERNAL_REVIEWER_TYPES,
    EXPECTED_DOMAINS,
    REPORT_DIR,
    _safe_raw_record,
    assert_freezable,
    build_hash_registry,
    build_review_inputs,
    compare_reviews,
    disagreement_reasons,
    import_codex_adjudication,
    normalize_review,
    open_generation_gate,
    preflight,
    resolve_reviews,
    sha256_file,
    verify_draft_hash,
    verify_hash_registry,
    write_candidate_revision,
    write_freeze_report,
    write_independent_inputs,
)


ROOT = Path(__file__).resolve().parents[1]


def review(sample_id: str, role: str = "judge1", **changes: object) -> dict[str, object]:
    value: dict[str, object] = {
        "id": sample_id,
        "technical_correct": "pass",
        "instruction_clear": "pass",
        "input_sufficient": "yes",
        "reference_correct": "pass",
        "rubric_quality": "pass",
        "leakage_risk": "low",
        "nearest_existing_topic": "distinct topic",
        "issue_summary": "",
        "recommended_revision": "",
        "confidence": "high",
    }
    value.update(changes)
    reviewer_type = CODEX_REVIEWER_TYPE if role == "codex" else EXTERNAL_REVIEWER_TYPES[role]
    return normalize_review(value, sample_id, reviewer_type)


def final_decision(sample_id: str, **changes: object) -> dict[str, object]:
    value: dict[str, object] = {
        "id": sample_id,
        "final_technical_status": "approved",
        "final_reference_status": "approved",
        "final_rubric_status": "approved",
        "final_leakage_risk": "low",
        "reviewer_count": 2,
        "resolution_method": "two_reviewer_agreement_or_conservative_leakage",
        "still_uncertain": False,
        "revision_required": False,
        "revision_summary": "",
    }
    value.update(changes)
    return value


class HoldoutV3MultiModelReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.draft, cls.train, cls.v2 = preflight()
        cls.inputs = build_review_inputs(cls.draft, cls.train, cls.v2)
        cls.ids = [row["id"] for row in cls.inputs]

    def test_draft_hash_mismatch_stops(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "draft.json"
            path.write_text("[]\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "draft hash mismatch"):
                verify_draft_hash(path)

    def test_two_reviewers_receive_identical_inputs_without_results(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            write_independent_inputs(self.inputs, directory)
            first = (directory / "judge1_input.jsonl").read_bytes()
            second = (directory / "judge2_input.jsonl").read_bytes()
            self.assertEqual(first, second)
            text = first.decode("utf-8")
            for forbidden in ("technical_correct", "issue_summary", "recommended_revision", "confidence"):
                self.assertNotIn(f'"{forbidden}":', text)

    def test_high_leakage_cannot_freeze(self) -> None:
        rows = [final_decision(value) for value in self.ids]
        rows[0]["final_leakage_risk"] = "high"
        with self.assertRaisesRegex(ValueError, "high leakage"):
            assert_freezable(rows)

    def test_uncertain_cannot_freeze(self) -> None:
        rows = [final_decision(value) for value in self.ids]
        rows[0].update(final_technical_status="uncertain", still_uncertain=True)
        with self.assertRaisesRegex(ValueError, "uncertain"):
            assert_freezable(rows)

    def test_revision_is_written_separately_and_never_overwrites_draft(self) -> None:
        original_hash = sha256_file(DEFAULT_DRAFT)
        decisions = [final_decision(value) for value in self.ids]
        decisions[0]["revision_required"] = True
        updated = copy.deepcopy(self.draft[0])
        updated["reference_answer"] += " 候选修订。"
        candidate = [{
            "id": self.ids[0], "updated_record": updated, "reason": "technical review",
            "reviewer_source": "judge majority",
        }]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "engineering_eval_holdout_v3_reviewed_draft.json"
            log = Path(temp) / "holdout_v3_revision_log.csv"
            write_candidate_revision(DEFAULT_DRAFT, decisions, candidate, output, log)
            self.assertTrue(output.is_file())
            self.assertTrue(log.is_file())
        self.assertEqual(sha256_file(DEFAULT_DRAFT), original_hash)

    def test_third_reviewer_receives_every_and_only_triggered_item(self) -> None:
        judge1 = [review(value, "judge1") for value in self.ids]
        judge2 = [review(value, "judge2") for value in self.ids]
        judge2[0]["reference_correct"] = "revise"
        summary, cases, third_inputs = compare_reviews(judge1, judge2, self.inputs)
        self.assertEqual(summary["disagreement_sample_count"], 1)
        self.assertEqual([row["id"] for row in cases], [self.ids[0]])
        self.assertEqual([row["id"] for row in third_inputs], [self.ids[0]])
        self.assertNotIn("reasons", third_inputs[0])
        self.assertEqual(tuple(third_inputs[0]), CODEX_ADJUDICATION_INPUT_FIELDS)
        serialized = json.dumps(third_inputs[0], ensure_ascii=False)
        for forbidden in (
            "nearest_existing_summaries", "leakage_review", "reviewer_type", "model_id",
            "provider", "training_v1", "reasons",
        ):
            self.assertNotIn(f'"{forbidden}"', serialized)

    def test_three_way_no_majority_sets_still_uncertain(self) -> None:
        judge1 = [review(value, "judge1") for value in self.ids]
        judge2 = [review(value, "judge2") for value in self.ids]
        judge1[0]["technical_correct"] = "pass"
        judge2[0].update(technical_correct="revise", recommended_revision="revise question")
        cases = [{"id": self.ids[0], "reasons": ["technical_correct_disagreement"]}]
        judge3 = [review(self.ids[0], "codex", technical_correct="uncertain")]
        final = resolve_reviews(judge1, judge2, cases, judge3)
        self.assertTrue(final[0]["still_uncertain"])
        self.assertEqual(final[0]["final_technical_status"], "uncertain")

    def test_formal_v3_shape_and_distribution_if_present(self) -> None:
        path = ROOT / "data/evaluation/engineering_eval_holdout_v3.json"
        if not path.exists():
            self.skipTest("formal V3 correctly absent until multi-model review passes")
        rows = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 24)
        domains = {name: sum(row["domain"] == name for row in rows) for name in EXPECTED_DOMAINS}
        self.assertEqual(domains, EXPECTED_DOMAINS)
        self.assertTrue(all(row["status"] != "draft_for_review" for row in rows))

    def test_leakage_distribution_gate(self) -> None:
        rows = [final_decision(value) for value in self.ids]
        for row in rows[:8]:
            row["final_leakage_risk"] = "medium"
        assert_freezable(rows)
        rows[8]["final_leakage_risk"] = "medium"
        with self.assertRaisesRegex(ValueError, "leakage distribution"):
            assert_freezable(rows)

    def test_no_high_similarity_in_validated_v3(self) -> None:
        report = json.loads((ROOT / "reports/v2_1/holdout_v3_validation.json").read_text(encoding="utf-8"))
        self.assertEqual(report["train_high_similarity_count"], 0)
        self.assertEqual(report["v2_high_similarity_count"], 0)

    def test_evaluation_hash_registry_is_recomputable(self) -> None:
        registry = build_hash_registry(DEFAULT_DRAFT)
        verify_hash_registry(registry)
        self.assertEqual(set(registry["artifacts"]), {
            "v2_coverage", "v2_holdout", "v3", "v1_training", "baseline_adapter",
            "v2_final_evaluation_manifest",
        })

    def test_generation_gate_opens_only_with_frozen_manifest_and_E1_E2_stay_closed(self) -> None:
        registry = build_hash_registry(DEFAULT_DRAFT)
        manifest = {
            "status": "frozen_before_v2_1_training_data_generation",
            "leakage_distribution": {"low": 18, "medium": 6, "high": 0},
            "still_uncertain_count": 0,
        }
        source = ROOT / "configs/experiments/v2_1_experiments.yaml"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "experiments.yaml"
            closed = source.read_text(encoding="utf-8").replace(
                "training_data_generation_gate: open_for_pilot_generation",
                "training_data_generation_gate: closed_pending_v3_multi_model_review_and_freeze",
            )
            path.write_text(closed, encoding="utf-8")
            open_generation_gate(path, manifest, registry)
            text = path.read_text(encoding="utf-8")
        self.assertIn("training_data_generation_gate: open_for_pilot_generation", text)
        self.assertIn("E1_training_gate: closed_pending_dataset_freeze", text)
        self.assertIn("E2_training_gate: closed_pending_E1_readiness_and_dataset_freeze", text)

    def test_current_pilot_generation_gate_is_open_and_training_gates_are_closed(self) -> None:
        text = (ROOT / "configs/experiments/v2_1_experiments.yaml").read_text(encoding="utf-8")
        self.assertIn("training_data_generation_gate: open_for_pilot_generation", text)
        self.assertIn("E1_training_gate: closed_pending_dataset_freeze", text)
        self.assertIn("E2_training_gate: closed_pending_E1_readiness_and_dataset_freeze", text)

    def test_report_states_model_review_not_human_certification(self) -> None:
        manifest = {
            "sample_count": 24,
            "v3_sha256": "a" * 64,
            "reviewer_exact_core_agreement_rate": 1.0,
            "disagreement_count": 0,
            "third_reviewer_count": 0,
            "still_uncertain_count": 0,
            "leakage_distribution": {"low": 24, "medium": 0, "high": 0},
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "report.md"
            write_freeze_report(manifest, path)
            text = path.read_text(encoding="utf-8")
        self.assertIn("deepseek-v4-flash", text)
        self.assertIn("deepseek-v4-pro", text)
        self.assertIn("Codex", text)
        self.assertIn("不是人工审核或人工认证", text)
        self.assertIn("不属于行业级", text)
        self.assertIn("manual_review_performed=false", text)

    def test_api_key_is_redacted_from_raw_artifact(self) -> None:
        secret = "sk-test-secret-value"
        row = _safe_raw_record("x", 1, 400, f"provider echoed {secret}", None, None, secret, secret)
        self.assertNotIn(secret, json.dumps(row))

    def test_instruction_revise_triggers_third_reviewer(self) -> None:
        first = review("x", "judge1", instruction_clear="revise")
        second = review("x", "judge2")
        self.assertIn("revise", disagreement_reasons(first, second))

    def test_codex_adjudication_import_injects_fixed_reviewer_type(self) -> None:
        _, _, codex_inputs = compare_reviews(
            [review(value, "judge1") for value in self.ids],
            [
                review(value, "judge2", technical_correct="revise", recommended_revision="revise")
                if index == 0 else review(value, "judge2")
                for index, value in enumerate(self.ids)
            ],
            self.inputs,
        )
        draft = {
            key: value
            for key, value in review(self.ids[0], "judge1").items()
            if key not in {"reviewer_type", "metadata_normalized", "normalized_fields"}
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "codex_scores.jsonl"
            rows = import_codex_adjudication([draft], codex_inputs, path)
        self.assertEqual(rows[0]["reviewer_type"], CODEX_REVIEWER_TYPE)
        self.assertTrue(rows[0]["metadata_normalized"])
        self.assertEqual(rows[0]["normalized_fields"], ["reviewer_type"])


if __name__ == "__main__":
    unittest.main()
