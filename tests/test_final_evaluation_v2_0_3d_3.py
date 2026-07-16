import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_final_evaluation import (
    BOOTSTRAP_ITERATIONS,
    BOOTSTRAP_SEED,
    paired_bootstrap,
    sha256_file,
)
from scripts.unblind_multi_judge_results import (
    map_major_error,
    map_preference,
    map_side_scores,
    validate_frozen_inputs,
)


ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "reports/v2_0_3/final"
RUN = ROOT / "runs/v2_0_3/full_20260715T145729Z"


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class UnblindingTests(unittest.TestCase):
    def test_frozen_gate_and_primary_completeness(self):
        value = validate_frozen_inputs()
        ids = [row["sample_id"] for row in value["final_rows"]]
        exposed = set(value["raw_manifest"]["generation_calibration_exposed_sample_ids"])
        self.assertEqual(len(ids), 32)
        self.assertEqual(len(set(ids)), 32)
        self.assertFalse(set(ids) & exposed)

    def test_bidirectional_a_b_mapping(self):
        scores = {
            "technical_correctness_a": 3, "technical_correctness_b": 1,
            "instruction_completion_a": 2, "instruction_completion_b": 0,
            "evidence_boundary_a": 1, "evidence_boundary_b": 2,
            "clarity_a": 2, "clarity_b": 0,
            "major_factual_error_a": "no", "major_factual_error_b": "yes",
        }
        for mapping in (
            {"answer_a_variant": "base", "answer_b_variant": "lora"},
            {"answer_a_variant": "lora", "answer_b_variant": "base"},
        ):
            self.assertEqual(map_side_scores(scores, mapping, mapping["answer_a_variant"])["technical_correctness"], 3)
            self.assertEqual(map_side_scores(scores, mapping, mapping["answer_b_variant"])["technical_correctness"], 1)
            self.assertFalse(map_major_error(scores, mapping, mapping["answer_a_variant"]))
            self.assertTrue(map_major_error(scores, mapping, mapping["answer_b_variant"]))
            self.assertEqual(map_preference("A", mapping, False), mapping["answer_a_variant"])
            self.assertEqual(map_preference("B", mapping, False), mapping["answer_b_variant"])

    def test_uncertain_is_never_forced_or_counted_as_tie(self):
        mapping = {"answer_a_variant": "base", "answer_b_variant": "lora"}
        self.assertEqual(map_preference(None, mapping, True), "uncertain")
        rows = load_jsonl(FINAL / "unblinded_multi_judge_scores.jsonl")
        counts = {key: sum(row["final_preference_variant"] == key for row in rows) for key in ("tie", "uncertain")}
        self.assertEqual(counts, {"tie": 11, "uncertain": 3})


class MetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = json.loads((FINAL / "final_metrics.json").read_text(encoding="utf-8"))
        with (FINAL / "final_pairwise_results.csv").open(encoding="utf-8-sig", newline="") as handle:
            cls.pairs = list(csv.DictReader(handle))

    def test_preference_denominators(self):
        self.assertEqual(self.metrics["sample_count"], 32)
        self.assertEqual(self.metrics["resolved_count"], 29)
        self.assertEqual(self.metrics["uncertain_count"], 3)
        self.assertAlmostEqual(sum(self.metrics["preference_proportions_all_32"].values()), 1.0, places=5)
        self.assertAlmostEqual(sum(self.metrics["preference_proportions_resolved_29"].values()), 1.0, places=5)
        self.assertNotIn("uncertain", self.metrics["preference_proportions_resolved_29"])

    def test_dimension_scores_and_major_errors_match_pairwise_rows(self):
        for variant in ("base", "lora"):
            for dimension in ("technical_correctness", "instruction_completion", "evidence_boundary", "clarity"):
                values = [float(row[f"{variant}_{dimension}"]) for row in self.pairs]
                self.assertAlmostEqual(sum(values) / 32, self.metrics["dimension_metrics"][variant][dimension]["mean"])
            errors = sum(row[f"{variant}_major_factual_error"] == "True" for row in self.pairs)
            self.assertEqual(errors, self.metrics["major_error_rates"][variant]["count"])

    def test_bootstrap_fixed_seed_is_reproducible(self):
        differences = [float(row["diff_lora_minus_base_technical_correctness"]) for row in self.pairs]
        first = paired_bootstrap(differences)
        second = paired_bootstrap(differences)
        self.assertEqual(first, second)
        self.assertEqual(first["seed"], BOOTSTRAP_SEED)
        self.assertEqual(first["iterations"], BOOTSTRAP_ITERATIONS)
        self.assertEqual(first, self.metrics["bootstrap_results"]["technical_correctness"])

    def test_generation_metrics_use_primary_32(self):
        self.assertEqual(self.metrics["generation_metrics"]["base"]["sample_count"], 32)
        self.assertEqual(self.metrics["generation_metrics"]["lora"]["sample_count"], 32)
        self.assertEqual(self.metrics["generation_metrics"]["base"]["max_new_tokens_rate"], 5 / 32)
        self.assertEqual(self.metrics["generation_metrics"]["lora"]["max_new_tokens_rate"], 0)


class ArtifactTests(unittest.TestCase):
    def test_bad_cases_are_multilabel_and_required_selections_exist(self):
        with (FINAL / "bad_case_analysis.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 32)
        self.assertTrue(any(";" in row["tags"] for row in rows))
        focuses = [label for row in rows for label in row["analysis_focus"].split(";") if label]
        expected = {
            "lora_clearly_better": 3,
            "base_clearly_better": 3,
            "both_poor": 2,
            "still_uncertain": 3,
            "generation_diff_technical_close": 2,
        }
        self.assertEqual({key: focuses.count(key) for key in expected}, expected)

    def test_report_uses_low_agreement_limit_and_no_forbidden_human_claim(self):
        report = (ROOT / "docs/v2_0_3d_3_final_evaluation_report.md").read_text(encoding="utf-8")
        self.assertIn("46.875%", report)
        self.assertIn("0.234", report)
        self.assertIn("26/32", report)
        self.assertIn("still_uncertain", report)
        self.assertIn("一致性较弱", report)
        self.assertNotIn("人工验证", report)
        self.assertNotIn("多裁判高度一致", report)

    def test_manifest_hashes_recompute(self):
        manifest = json.loads((FINAL / "final_evaluation_manifest.json").read_text(encoding="utf-8"))
        paths = {
            "unblinded_multi_judge_scores": FINAL / "unblinded_multi_judge_scores.jsonl",
            "final_metrics": FINAL / "final_metrics.json",
            "final_pairwise_results": FINAL / "final_pairwise_results.csv",
            "grouped_metrics": FINAL / "grouped_metrics.csv",
            "bad_case_analysis": FINAL / "bad_case_analysis.csv",
            "final_report": ROOT / "docs/v2_0_3d_3_final_evaluation_report.md",
            "chart_data": FINAL / "chart_data.json",
            "blind_mapping": RUN / "blind_mapping.json",
            "multi_judge_manifest": ROOT / "reports/v2_0_3/multi_judge/multi_judge_manifest.json",
            "raw_inference_manifest": ROOT / "reports/v2_0_3/raw_inference_manifest.json",
        }
        self.assertEqual(manifest["status"], "final_evaluation_frozen")
        for key, path in paths.items():
            self.assertEqual(manifest["artifact_sha256"][key], sha256_file(path))
        self.assertNotIn("api_key", json.dumps(manifest).casefold())

    def test_build_scripts_do_not_call_models_or_judge_apis(self):
        source = (ROOT / "scripts/build_final_evaluation.py").read_text(encoding="utf-8")
        source += (ROOT / "scripts/unblind_multi_judge_results.py").read_text(encoding="utf-8")
        self.assertNotIn("urllib", source)
        self.assertNotIn("JUDGE_API_KEY", source)
        self.assertNotIn("run_model_inference", source)


if __name__ == "__main__":
    unittest.main()
