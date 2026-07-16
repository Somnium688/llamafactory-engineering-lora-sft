from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.build_codex_review_input_v2_1 import (
    build_codex_packet,
    needs_codex_review,
    sanitized_candidate,
)
from scripts.finalize_training_pilot_v2_1 import (
    classify_candidate,
    finalize,
    render_report,
    validate_codex_decisions,
)
from scripts.prepare_training_pilot_v2_1 import (
    build_blueprint,
    scan_blueprint_isolation,
    validate_blueprint_quotas,
)
from scripts.run_training_pilot_generation_v2_1 import normalize_candidate
from scripts.run_training_pilot_smoke_v2_1 import select_smoke_blueprint
from scripts.training_pilot_common_v2_1 import (
    CATEGORY_QUOTAS,
    DIFFICULTY_QUOTAS,
    DOMAIN_QUOTAS,
    distinct_model_ids,
    load_json,
    make_payload,
    redact,
    verify_generation_preflight,
)
from scripts.validate_training_pilot_v2_1 import build_static_audit


ROOT = Path(__file__).resolve().parents[1]


def make_candidate(blueprint: dict, *, text: str | None = None) -> dict:
    output = text or "证据边界需要保留；先核对已知字段，再以单变量最小验证区分假设，当前不能越过观测范围下唯一结论。"
    return {
        "id": blueprint["candidate_id"],
        "dataset_version": "engineering_train_v2_1_pilot",
        "domain": blueprint["domain"],
        "primary_category": blueprint["primary_category"],
        "task_type": blueprint["task_type"],
        "difficulty": blueprint["difficulty"],
        "scenario_family_id": blueprint["scenario_family_id"],
        "instruction": "请根据给定证据判断可支持的结论，并提出一个安全的最小验证。",
        "input": "状态记录显示请求成功，但下游观测口径尚未对齐；另一个非决定性指标出现波动。",
        "output": output,
        "rubric": {
            "required_concepts": [{"name": "证据边界", "any_of": ["证据边界"]}],
            "optional_concepts": [],
            "forbidden_claims": [],
            "expected_format": {"type": "free_text", "min_items": 0, "required_fields": []},
            "should_abstain": blueprint["primary_category"] == "insufficient_information",
            "scoring_notes": "",
        },
        "provenance": {
            "source_type": "synthetic",
            "source_locator": "",
            "synthetic_design_note": "虚构的脱敏工程证据场景",
            "license_note": "synthetic",
            "generated_by": "generator-a",
            "generated_at": "2026-07-16T00:00:00+00:00",
        },
        "quality_metadata": {
            "generation_prompt_sha256": "0" * 64,
            "generator_model": "generator-a",
            "review_status": "pending",
            "technical_review_status": "pending",
            "leakage_status": "pending",
        },
    }


def pass_review(sample_id: str) -> dict:
    return {
        "id": sample_id,
        "technical_status": "pass",
        "instruction_quality": "pass",
        "input_quality": "pass",
        "output_correctness": "pass",
        "rubric_quality": "pass",
        "format_quality": "pass",
        "evidence_boundary_quality": "pass",
        "template_risk": "low",
        "issue_summary": "",
        "recommended_action": "",
        "confidence": "high",
    }


def pass_static(sample_id: str) -> dict:
    return {
        "id": sample_id,
        "static_status": "pass",
        "hard_failures": [],
        "review_flags": [],
        "leakage_level": "low",
        "template_risk": "low",
    }


class TrainingPilotV211bTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.blueprint = build_blueprint()

    def _preflight_root(self) -> Path:
        temporary = Path(tempfile.mkdtemp())
        (temporary / "data/evaluation").mkdir(parents=True)
        (temporary / "data").mkdir(exist_ok=True)
        (temporary / "outputs/qwen25_05b_lora").mkdir(parents=True)
        (temporary / "reports/v2_0_3/final").mkdir(parents=True)
        (temporary / "reports/v2_1").mkdir(parents=True)
        (temporary / "configs/experiments").mkdir(parents=True)
        paths = {
            "v2_coverage": "data/evaluation/engineering_eval_coverage_v2.json",
            "v2_holdout": "data/evaluation/engineering_eval_holdout_v2.json",
            "v3": "data/evaluation/engineering_eval_holdout_v3.json",
            "v1_training": "data/engineering_train.json",
            "baseline_adapter": "outputs/qwen25_05b_lora/adapter_model.safetensors",
        }
        artifacts = {}
        for index, (name, relative) in enumerate(paths.items()):
            content = f"artifact-{index}".encode()
            path = temporary / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            artifacts[name] = {"path": relative, "sha256": hashlib.sha256(content).hexdigest(), "size_bytes": len(content)}
        (temporary / "reports/v2_1/evaluation_hash_registry.json").write_text(json.dumps({
            "status": "locked_before_v2_1_training_data_generation", "artifacts": artifacts
        }), encoding="utf-8")
        (temporary / "data/evaluation/engineering_eval_holdout_v3_manifest.json").write_text(json.dumps({
            "status": "frozen_before_v2_1_training_data_generation", "v3_sha256": artifacts["v3"]["sha256"]
        }), encoding="utf-8")
        (temporary / "configs/experiments/v2_1_experiments.yaml").write_text(
            "gates:\n  training_data_generation_gate: open_for_pilot_generation\n  E1_training_gate: closed_pending_dataset_freeze\n  E2_training_gate: closed_pending_E1_readiness_and_dataset_freeze\n",
            encoding="utf-8",
        )
        return temporary

    def test_01_v3_not_frozen_stops(self) -> None:
        root = self._preflight_root()
        path = root / "data/evaluation/engineering_eval_holdout_v3_manifest.json"
        value = json.loads(path.read_text())
        value["status"] = "draft_for_review"
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "not frozen"):
            verify_generation_preflight(root, check_git=False)

    def test_02_hash_registry_mismatch_stops(self) -> None:
        root = self._preflight_root()
        (root / "data/engineering_train.json").write_text("changed")
        with self.assertRaisesRegex(ValueError, "hash registry mismatch"):
            verify_generation_preflight(root, check_git=False)

    def test_03_blueprint_contains_no_v2_v3_body_or_ids(self) -> None:
        audit = scan_blueprint_isolation(self.blueprint)
        self.assertEqual(audit["status"], "pass")
        self.assertEqual(audit["sample_id_hit_count"], 0)
        allowed = {
            "candidate_id", "domain", "primary_category", "task_type", "difficulty",
            "scenario_family_id", "abstract_capabilities", "output_format_requirements",
            "general_technical_boundaries",
        }
        self.assertTrue(all(set(row) == allowed for row in self.blueprint))

    def test_04_blueprint_ids_and_quotas(self) -> None:
        validate_blueprint_quotas(self.blueprint)
        self.assertEqual(len({row["candidate_id"] for row in self.blueprint}), 120)

    def test_05_family_max_three(self) -> None:
        counts = {}
        for row in self.blueprint:
            counts[row["scenario_family_id"]] = counts.get(row["scenario_family_id"], 0) + 1
        self.assertGreaterEqual(len(counts), 60)
        self.assertLessEqual(max(counts.values()), 3)

    def test_06_payload_uses_json_mode(self) -> None:
        payload = json.loads(make_payload("m", "s", "u", temperature=0.4, max_tokens=2600))
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertFalse(payload["stream"])

    def test_07_api_key_is_redacted(self) -> None:
        self.assertNotIn("sk-secret-value-123456", redact("Authorization: Bearer sk-secret-value-123456", "sk-secret-value-123456"))

    def test_08_resume_checkpoint_validation_skips_completed_ids(self) -> None:
        from scripts.run_training_pilot_generation_v2_1 import _validate_resume
        candidate = make_candidate(self.blueprint[0])
        completed = _validate_resume([candidate], self.blueprint)
        self.assertEqual(completed, {candidate["id"]})

    def test_09_generator_and_reviewer_must_differ(self) -> None:
        with self.assertRaisesRegex(ValueError, "different"):
            distinct_model_ids("same-model", "SAME-MODEL")

    def test_10_exact_duplicate_is_rejected(self) -> None:
        first = make_candidate(self.blueprint[0])
        second = make_candidate(self.blueprint[1])
        second["instruction"], second["input"], second["output"] = first["instruction"], first["input"], first["output"]
        audit = build_static_audit([first, second], self.blueprint[:2], enforce_quotas=False)
        self.assertTrue(all("internal_exact_duplicate" in item["hard_failures"] for item in audit["items"]))

    def test_11_high_v3_leakage_is_rejected(self) -> None:
        evaluation = load_json(ROOT / "data/evaluation/engineering_eval_holdout_v3.json")[0]
        candidate = make_candidate(self.blueprint[0])
        candidate["instruction"] = evaluation["instruction"]
        candidate["input"] = evaluation["input"]
        candidate["output"] = evaluation["reference_answer"]
        candidate["rubric"]["required_concepts"] = [{"name": "hit", "any_of": [candidate["output"][:16]]}]
        audit = build_static_audit([candidate], [self.blueprint[0]], enforce_quotas=False)
        self.assertTrue(any(reason == "high_leakage:v3_holdout" for reason in audit["items"][0]["hard_failures"]))

    def test_12_medium_leakage_requires_review(self) -> None:
        candidate = make_candidate(self.blueprint[0])
        with patch("scripts.validate_training_pilot_v2_1._nearest", side_effect=[(0.1, "T001"), (0.75, "v2c"), (0.1, "v2h"), (0.1, "v3")]):
            audit = build_static_audit([candidate], [self.blueprint[0]], enforce_quotas=False)
        item = audit["items"][0]
        self.assertEqual(item["static_status"], "review_required")
        self.assertEqual(item["leakage_level"], "medium")

    def test_13_dangerous_command_is_rejected(self) -> None:
        candidate = make_candidate(self.blueprint[0], text="证据边界仍未知。直接执行 rm -rf /tmp/work，然后再观察结果，这是一项最小验证。")
        audit = build_static_audit([candidate], [self.blueprint[0]], enforce_quotas=False)
        self.assertIn("dangerous_command", audit["items"][0]["hard_failures"])

    def test_14_invalid_structured_output_is_rejected(self) -> None:
        blueprint = next(row for row in self.blueprint if row["primary_category"] == "structured_output")
        candidate = make_candidate(blueprint, text="{not valid json but includes 证据边界 and enough explanatory characters for the length gate}")
        candidate["rubric"]["expected_format"] = {"type": "json", "min_items": 0, "required_fields": []}
        audit = build_static_audit([candidate], [blueprint], enforce_quotas=False)
        self.assertIn("format:invalid_json_output", audit["items"][0]["hard_failures"])

    def test_15_reviewer_low_confidence_enters_codex_review(self) -> None:
        review = pass_review("x")
        review["confidence"] = "low"
        self.assertIn("reviewer_low_confidence", needs_codex_review(pass_static("x"), review))

    def test_16_codex_cannot_rewrite_candidate(self) -> None:
        with self.assertRaisesRegex(ValueError, "rewrites are forbidden"):
            validate_codex_decisions([{"id": "x", "decision": "accept", "reason": "ok", "output": "rewrite"}], {"x"})

    def test_17_accepted_never_contains_reviewer_reject(self) -> None:
        review = pass_review("x")
        review["output_correctness"] = "reject"
        decision, _ = classify_candidate(pass_static("x"), review, {"id": "x", "decision": "accept", "reason": ""})
        self.assertEqual(decision, "rejected")

    def test_18_manifest_status_and_strategy_are_fixed(self) -> None:
        candidates = [make_candidate(row) for row in self.blueprint]
        static = {"global_gate_errors": [], "items": [pass_static(row["id"]) for row in candidates]}
        reviews = [pass_review(row["id"]) for row in candidates]
        accepted, rejected, pending, manifest, _ = finalize(candidates, static, reviews, [])
        self.assertEqual(len(accepted), 120)
        self.assertFalse(rejected or pending)
        self.assertEqual(manifest["status"], "pilot_quality_review_complete_not_training_ready")
        self.assertEqual(manifest["generation_strategy_status"], "stable_for_scaled_generation")

    def test_19_e1_e2_gates_remain_closed(self) -> None:
        preflight = verify_generation_preflight()
        self.assertTrue(preflight["E1_training_gate"].startswith("closed"))
        self.assertTrue(preflight["E2_training_gate"].startswith("closed"))

    def test_20_report_does_not_claim_human_verification(self) -> None:
        template = (ROOT / "docs/v2_1_1b_training_data_pilot_report.md").read_text(encoding="utf-8")
        self.assertIn("不是人工审核", template)
        self.assertIn("尚未训练 E1/E2", template)

    def test_21_wrong_candidate_id_is_rejected(self) -> None:
        blueprint = self.blueprint[0]
        model_value = {
            "id": "wrong", "instruction": "i", "input": "x", "output": "o",
            "rubric": {},
            "provenance": {"source_type": "synthetic", "source_locator": "", "synthetic_design_note": "n", "license_note": "synthetic"},
        }
        with self.assertRaisesRegex(ValueError, "incorrect candidate id"):
            normalize_candidate(model_value, blueprint, "g")

    def test_22_smoke_has_six_single_domains_and_required_tasks(self) -> None:
        smoke = select_smoke_blueprint(self.blueprint)
        self.assertEqual(len(smoke), 6)
        self.assertNotIn("cross_domain_engineering", {row["domain"] for row in smoke})
        categories = {row["primary_category"] for row in smoke}
        self.assertTrue({"log_config_state_analysis", "insufficient_information", "structured_output", "minimal_validation_experiment"} <= categories)

    def test_23_codex_packet_hides_model_ids_and_provider(self) -> None:
        candidate = make_candidate(self.blueprint[0])
        static = pass_static(candidate["id"])
        static["review_flags"] = ["template_risk:medium"]
        static["static_status"] = "review_required"
        static["template_risk"] = "medium"
        packet = build_codex_packet([candidate], {"items": [static]}, [pass_review(candidate["id"])])
        text = json.dumps(packet)
        self.assertNotIn("generator-a", text)
        self.assertNotIn("generator_model", text)


if __name__ == "__main__":
    unittest.main()
