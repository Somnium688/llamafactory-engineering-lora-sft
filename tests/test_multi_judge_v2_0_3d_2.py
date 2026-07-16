from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.build_external_judge_input import build_records
from scripts.compare_blind_judges import disagreement_reasons
from scripts.multi_judge_common import (
    JUDGE_INPUT_FIELDS,
    build_prompt,
    execute_reviews,
    extract_score_from_response,
    load_jsonl,
    make_payload,
    normalize_external_score,
    scan_identity_leak,
    sha256_file,
    validate_external_model_id,
    validate_score,
)
from scripts.resolve_multi_judge_results import build_manifest, resolve
from scripts.run_blind_adjudication import adjudicator_inputs, validate_distinct_model_ids
from scripts.run_external_judge_smoke import validate_smoke_artifacts


ROOT = Path(__file__).resolve().parents[1]


def input_row(sample_id: str = "sample_001") -> dict:
    return {
        "sample_id": sample_id,
        "instruction": "Explain the diagnosis.",
        "input": "Evidence only.",
        "reference_answer": "Check the evidence boundary.",
        "required_concepts": [{"name": "evidence", "any_of": ["evidence"]}],
        "forbidden_claims": ["claim certainty without evidence"],
        "expected_format": {"type": "free_text"},
        "answer_a": "Use the observed evidence.",
        "answer_b": "Collect another measurement.",
    }


def score(sample_id: str = "sample_001", reviewer_type: str = "independent_llm_blind_judge", preference: str = "A", confidence: str = "high") -> dict:
    return {
        "sample_id": sample_id,
        "technical_correctness_a": 2,
        "technical_correctness_b": 1,
        "instruction_completion_a": 2,
        "instruction_completion_b": 1,
        "evidence_boundary_a": 2,
        "evidence_boundary_b": 1,
        "clarity_a": 2,
        "clarity_b": 2,
        "major_factual_error_a": "no",
        "major_factual_error_b": "no",
        "preference": preference,
        "confidence": confidence,
        "rationale_a": "A is technically grounded.",
        "rationale_b": "B omits one check.",
        "preference_reason": "A is more complete.",
        "reviewer_type": reviewer_type,
    }


def judge1_score(sample_id: str, preference: str = "A", confidence: str = "high") -> dict:
    value = score(sample_id, "model_assisted_blind_judge", preference, confidence)
    notes = value.pop("rationale_a")
    value.pop("rationale_b")
    value.pop("preference_reason")
    value["reviewer_notes"] = notes
    return value


def model_score(sample_id: str = "sample_001", reviewer_type: str | None = "independent_llm_blind_judge") -> dict:
    value = score(sample_id)
    if reviewer_type is None:
        value.pop("reviewer_type")
    else:
        value["reviewer_type"] = reviewer_type
    return value


def response_for(value: dict, finish_reason: str = "stop", content: str | None = None) -> str:
    return json.dumps(
        {
            "choices": [
                {
                    "message": {"content": json.dumps(value) if content is None else content},
                    "finish_reason": finish_reason,
                }
            ]
        }
    )


class FrozenInputTests(unittest.TestCase):
    def test_input_has_exact_schema_and_32_unique_ids(self):
        rows = build_records()
        self.assertEqual(len(rows), 32)
        self.assertEqual(len({row["sample_id"] for row in rows}), 32)
        self.assertTrue(all(tuple(row) == JUDGE_INPUT_FIELDS for row in rows))

    def test_input_has_no_identity_assertion(self):
        self.assertTrue(all(scan_identity_leak(row) == [] for row in build_records()))

    def test_build_path_never_reads_mapping_file(self):
        source = (ROOT / "scripts/build_external_judge_input.py").read_text(encoding="utf-8").casefold()
        self.assertNotIn("blind_mapping", source)

    def test_dotenv_remains_ignored(self):
        ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn(".env", ignore.splitlines())


class ScoreAndExecutionTests(unittest.TestCase):
    def test_payload_requests_json_object_and_prompts_contain_full_json_example(self):
        prompt = build_prompt(input_row(), "independent_llm_blind_judge")
        payload = json.loads(make_payload("independent-judge-v1", prompt, 0, 3000))
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual(payload["max_tokens"], 3000)
        self.assertIn("JSON", payload["messages"][0]["content"])
        self.assertIn("JSON", payload["messages"][1]["content"])
        for field in ("technical_correctness_a", "major_factual_error_b", "preference_reason"):
            self.assertIn(f'"{field}"', payload["messages"][1]["content"])
        self.assertIn("Runtime metadata (sample_id and reviewer_type) may be omitted", payload["messages"][1]["content"])
        config = json.loads((ROOT / "configs/evaluation/external_judges.example.json").read_text(encoding="utf-8"))
        self.assertEqual(config["max_tokens"], 3000)

    def test_evaluated_model_family_cannot_be_a_judge(self):
        with self.assertRaisesRegex(ValueError, "independent"):
            validate_external_model_id("Qwen2.5-judge", "second judge")
        with self.assertRaisesRegex(ValueError, "different model IDs"):
            validate_distinct_model_ids("judge-v1", " JUDGE-V1 ")

    def test_score_ranges_and_reviewer_type(self):
        validate_score(score(), "sample_001", "independent_llm_blind_judge")
        bad = score()
        bad["technical_correctness_a"] = 4
        with self.assertRaisesRegex(ValueError, "0 to 3"):
            validate_score(bad, "sample_001", "independent_llm_blind_judge")
        with self.assertRaisesRegex(ValueError, "reviewer_type"):
            validate_score(score(), "sample_001", "independent_llm_blind_adjudicator")

    def test_missing_reviewer_type_is_injected_and_audited(self):
        raw = model_score(reviewer_type=None)
        normalized = normalize_external_score(raw, "sample_001", "independent_llm_blind_judge")
        self.assertEqual(normalized["reviewer_type"], "independent_llm_blind_judge")
        self.assertTrue(normalized["metadata_normalized"])
        self.assertEqual(normalized["normalized_fields"], ["reviewer_type"])

    def test_correct_reviewer_type_is_preserved_without_normalization(self):
        normalized = normalize_external_score(model_score(), "sample_001", "independent_llm_blind_judge")
        self.assertEqual(normalized["reviewer_type"], "independent_llm_blind_judge")
        self.assertFalse(normalized["metadata_normalized"])
        self.assertEqual(normalized["normalized_fields"], [])

    def test_wrong_reviewer_type_is_normalized_and_audited(self):
        normalized = normalize_external_score(model_score(reviewer_type="wrong_role"), "sample_001", "independent_llm_blind_judge")
        self.assertEqual(normalized["reviewer_type"], "independent_llm_blind_judge")
        self.assertTrue(normalized["metadata_normalized"])
        self.assertEqual(normalized["normalized_fields"], ["reviewer_type"])

    def test_missing_sample_id_is_injected_but_wrong_id_is_rejected(self):
        missing = model_score()
        missing.pop("sample_id")
        normalized = normalize_external_score(missing, "sample_001", "independent_llm_blind_judge")
        self.assertEqual(normalized["sample_id"], "sample_001")
        self.assertEqual(normalized["normalized_fields"], ["sample_id"])
        wrong = model_score("wrong_sample")
        with self.assertRaisesRegex(ValueError, "sample_id"):
            normalize_external_score(wrong, "sample_001", "independent_llm_blind_judge")

    def test_missing_judgment_or_rationale_is_never_filled(self):
        missing_score = model_score()
        missing_score.pop("technical_correctness_a")
        with self.assertRaisesRegex(ValueError, "technical_correctness_a"):
            normalize_external_score(missing_score, "sample_001", "independent_llm_blind_judge")
        missing_rationale = model_score()
        missing_rationale.pop("rationale_a")
        with self.assertRaisesRegex(ValueError, "rationale_a"):
            normalize_external_score(missing_rationale, "sample_001", "independent_llm_blind_judge")

    def test_json_failure_retries_with_identical_payload(self):
        calls: list[bytes] = []

        def transport(endpoint, api_key, payload, timeout):
            calls.append(payload)
            malformed = response_for(score(), content='{"sample_id":"sample_001","rationale_a":"unterminated}')
            return (200, malformed) if len(calls) == 1 else (200, response_for(score()))

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = execute_reviews(
                [input_row()], root / "raw.jsonl", root / "scores.jsonl",
                model="independent-judge-v1", reviewer_type="independent_llm_blind_judge",
                base_url="https://judge.invalid/v1", api_key="secret-value", temperature=0,
                max_tokens=3000, timeout_seconds=120, max_retries=3, transport=transport,
            )
            self.assertEqual(result["completed_count"], 1)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], calls[1])
            raw = load_jsonl(root / "raw.jsonl")
            self.assertEqual(raw[0]["error_category"], "invalid_json")
            self.assertEqual(raw[0]["finish_reason"], "stop")
            self.assertIn("unterminated", raw[0]["raw_content"])
            stored = load_jsonl(root / "scores.jsonl")[0]
            self.assertIn("metadata_normalized", stored)
            self.assertIn("normalized_fields", stored)

    def test_finish_reason_length_records_truncation_and_retries(self):
        calls = 0

        def transport(*args):
            nonlocal calls
            calls += 1
            return (200, response_for(score(), finish_reason="length")) if calls == 1 else (200, response_for(score()))

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = execute_reviews(
                [input_row()], root / "raw.jsonl", root / "scores.jsonl",
                model="independent-judge-v1", reviewer_type="independent_llm_blind_judge",
                base_url="https://judge.invalid/v1", api_key="secret-value", temperature=0,
                max_tokens=3000, timeout_seconds=120, max_retries=3, transport=transport,
            )
            self.assertEqual(result["completed_count"], 1)
            self.assertEqual(calls, 2)
            raw = load_jsonl(root / "raw.jsonl")
            self.assertEqual(raw[0]["finish_reason"], "length")
            self.assertEqual(raw[0]["error_category"], "output_truncated")
            self.assertEqual(len(load_jsonl(root / "scores.jsonl")), 1)

    def test_unexpected_finish_reason_saves_error_and_stops_without_retry(self):
        calls = 0

        def transport(*args):
            nonlocal calls
            calls += 1
            return 200, response_for(score(), finish_reason="content_filter")

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(RuntimeError, "stopped"):
                execute_reviews(
                    [input_row()], root / "raw.jsonl", root / "scores.jsonl",
                    model="independent-judge-v1", reviewer_type="independent_llm_blind_judge",
                    base_url="https://judge.invalid/v1", api_key="secret-value", temperature=0,
                    max_tokens=3000, timeout_seconds=120, max_retries=3, transport=transport,
                )
            self.assertEqual(calls, 1)
            raw = load_jsonl(root / "raw.jsonl")
            self.assertEqual(raw[0]["finish_reason"], "content_filter")
            self.assertEqual(raw[0]["error_category"], "unexpected_finish_reason")
            self.assertFalse((root / "scores.jsonl").exists())

    def test_invalid_json_never_enters_scores_and_exhaustion_stops(self):
        calls = 0
        malformed = response_for(score(), content='{"sample_id":"sample_001"')

        def transport(*args):
            nonlocal calls
            calls += 1
            return 200, malformed

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(RuntimeError, "after 4 attempts"):
                execute_reviews(
                    [input_row()], root / "raw.jsonl", root / "scores.jsonl",
                    model="independent-judge-v1", reviewer_type="independent_llm_blind_judge",
                    base_url="https://judge.invalid/v1", api_key="secret-value", temperature=0,
                    max_tokens=3000, timeout_seconds=120, max_retries=3, transport=transport,
                )
            self.assertEqual(calls, 4)
            self.assertEqual(len(load_jsonl(root / "raw.jsonl")), 4)
            self.assertFalse((root / "scores.jsonl").exists())

    def test_resume_does_not_repeat_completed_call(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scores = root / "scores.jsonl"
            scores.write_text(json.dumps(score()) + "\n", encoding="utf-8")
            calls = 0

            def transport(*args):
                nonlocal calls
                calls += 1
                return 200, response_for(score())

            execute_reviews(
                [input_row()], root / "raw.jsonl", scores,
                model="independent-judge-v1", reviewer_type="independent_llm_blind_judge",
                base_url="https://judge.invalid/v1", api_key="secret-value", temperature=0,
                max_tokens=3000, timeout_seconds=120, max_retries=3, transport=transport,
            )
            self.assertEqual(calls, 0)

    def test_resume_recovers_valid_raw_without_call(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "raw.jsonl"
            raw.write_text(json.dumps({"sample_id": "sample_001", "attempt": 1, "http_status": 200, "raw_response": response_for(score()), "error": None}) + "\n", encoding="utf-8")
            calls = 0

            def transport(*args):
                nonlocal calls
                calls += 1
                return 200, response_for(score())

            execute_reviews(
                [input_row()], raw, root / "scores.jsonl",
                model="independent-judge-v1", reviewer_type="independent_llm_blind_judge",
                base_url="https://judge.invalid/v1", api_key="secret-value", temperature=0,
                max_tokens=3000, timeout_seconds=120, max_retries=3, transport=transport,
            )
            self.assertEqual(calls, 0)
            self.assertEqual(len(load_jsonl(root / "scores.jsonl")), 1)

    def test_resume_normalizes_missing_reviewer_from_raw_without_call(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "raw.jsonl"
            original = model_score(reviewer_type=None)
            raw.write_text(
                json.dumps({"sample_id": "sample_001", "attempt": 1, "http_status": 200, "raw_response": response_for(original), "error": "schema mismatch"}) + "\n",
                encoding="utf-8",
            )
            calls = 0

            def transport(*args):
                nonlocal calls
                calls += 1
                return 200, response_for(model_score())

            execute_reviews(
                [input_row()], raw, root / "scores.jsonl",
                model="independent-judge-v1", reviewer_type="independent_llm_blind_judge",
                base_url="https://judge.invalid/v1", api_key="secret-value", temperature=0,
                max_tokens=3000, timeout_seconds=120, max_retries=3, transport=transport,
            )
            self.assertEqual(calls, 0)
            stored = load_jsonl(root / "scores.jsonl")[0]
            self.assertTrue(stored["metadata_normalized"])
            self.assertEqual(stored["normalized_fields"], ["reviewer_type"])

    def test_api_key_never_enters_raw_or_scores(self):
        secret = "secret-value"

        def transport(*args):
            return 200, response_for({**score(), "rationale_a": f"echo {secret}"})

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(RuntimeError):
                execute_reviews(
                    [input_row()], root / "raw.jsonl", root / "scores.jsonl",
                    model="independent-judge-v1", reviewer_type="independent_llm_blind_judge",
                    base_url="https://judge.invalid/v1", api_key=secret, temperature=0,
                    max_tokens=3000, timeout_seconds=120, max_retries=0, transport=transport,
                )
            raw_text = (root / "raw.jsonl").read_text(encoding="utf-8")
            self.assertNotIn(secret, raw_text)
            raw = load_jsonl(root / "raw.jsonl")[0]
            self.assertIn("[REDACTED]", raw["raw_content"])
            self.assertIn("[REDACTED]", raw["raw_response"])
            self.assertFalse((root / "scores.jsonl").exists())

    def test_valid_json_and_outer_markdown_fence_parse_without_internal_repair(self):
        expected = score()
        self.assertEqual(extract_score_from_response(response_for(expected)), expected)
        fenced = "```json\n" + json.dumps(expected) + "\n```"
        self.assertEqual(extract_score_from_response(response_for(expected, content=fenced)), expected)
        broken_inside_fence = "```json\n{\"sample_id\":\"sample_001\"\n```"
        with self.assertRaises(json.JSONDecodeError):
            extract_score_from_response(response_for(expected, content=broken_inside_fence))

    def test_smoke_artifacts_require_one_valid_strict_json_response(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "raw.jsonl"
            scores = root / "scores.jsonl"
            raw.write_text(
                json.dumps({"sample_id": "sample_001", "attempt": 1, "http_status": 200, "raw_response": response_for(score()), "error": None}) + "\n",
                encoding="utf-8",
            )
            scores.write_text(json.dumps(score()) + "\n", encoding="utf-8")
            checks = validate_smoke_artifacts(raw, scores, "sample_001", "secret-value")
            self.assertTrue(checks["strict_json_valid"])
            self.assertFalse(checks["identity_leak_detected"])
            self.assertFalse(checks["api_key_leak_detected"])

    def test_smoke_rejects_empty_or_non_json_content(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "raw.jsonl"
            scores = root / "scores.jsonl"
            raw.write_text(
                json.dumps({"sample_id": "sample_001", "attempt": 1, "http_status": 200, "raw_response": response_for(score(), content=""), "error": None}) + "\n",
                encoding="utf-8",
            )
            scores.write_text(json.dumps(score()) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-empty strict JSON"):
                validate_smoke_artifacts(raw, scores, "sample_001", "secret-value")


class DisagreementAndAdjudicationTests(unittest.TestCase):
    def test_consistent_preference_without_other_trigger_skips_adjudication(self):
        first = score(reviewer_type="model_assisted_blind_judge")
        second = score()
        self.assertEqual(disagreement_reasons(first, second), [])

    def test_preference_disagreement_and_low_confidence_trigger(self):
        first = score(reviewer_type="model_assisted_blind_judge", preference="A")
        second = score(preference="B", confidence="low")
        reasons = disagreement_reasons(first, second)
        self.assertIn("preference_disagreement", reasons)
        self.assertIn("low_confidence", reasons)

    def test_technical_and_major_error_disagreement_trigger(self):
        first = score(reviewer_type="model_assisted_blind_judge")
        second = score()
        second["technical_correctness_a"] = 0
        second["major_factual_error_b"] = "yes"
        reasons = disagreement_reasons(first, second)
        self.assertIn("technical_correctness_a_difference_at_least_2", reasons)
        self.assertIn("major_factual_error_b_disagreement", reasons)

    def test_adjudicator_projection_excludes_prior_results_and_reasons(self):
        case = {**input_row(), "disagreement_reasons": ["preference_disagreement"], "judge1": score()}
        projected = adjudicator_inputs([case])[0]
        self.assertEqual(tuple(projected), JUDGE_INPUT_FIELDS)
        self.assertNotIn("disagreement_reasons", projected)
        self.assertNotIn("judge1", projected)

    def test_majority_vote_and_three_way_uncertainty(self):
        ids = [f"sample_{index:03d}" for index in range(32)]
        j1 = [judge1_score(sample_id) for sample_id in ids]
        j2 = [score(sample_id) for sample_id in ids]
        j1[0]["preference"] = "A"
        j2[0]["preference"] = "B"
        j1[0]["major_factual_error_a"] = "yes"
        j2[0]["major_factual_error_a"] = "no"
        cases = [{**input_row(ids[0]), "disagreement_reasons": ["preference_disagreement"]}]
        third = score(ids[0], "independent_llm_blind_adjudicator", "tie")
        third["major_factual_error_a"] = "yes"
        rows = resolve(j1, j2, cases, [third])
        self.assertTrue(rows[0]["still_uncertain"])
        self.assertIsNone(rows[0]["final_preference"])
        self.assertEqual(rows[0]["final_blind_scores"]["major_factual_error_a"], "yes")
        self.assertFalse(any(row["still_uncertain"] for row in rows[1:]))


class ManifestTests(unittest.TestCase):
    def test_manifest_hashes_match_every_artifact(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = {
                "judge2_input.jsonl": "{}\n",
                "judge2_raw.jsonl": "{}\n",
                "judge2_scores.jsonl": "{}\n",
                "disagreement_cases.jsonl": "",
                "adjudicator_raw.jsonl": "",
                "adjudicator_scores.jsonl": "",
                "final_blind_scores.jsonl": "{}\n",
            }
            for name, content in files.items():
                (root / name).write_text(content, encoding="utf-8")
            common = {"status": "complete", "run_parameters": {}, "api_error_count": 0}
            (root / "judge2_run_metadata.json").write_text(json.dumps({**common, "judge_model_id": "judge-v1"}), encoding="utf-8")
            (root / "adjudicator_run_metadata.json").write_text(json.dumps({**common, "adjudicator_model_id": "judge-v2"}), encoding="utf-8")
            final_rows = [{"sample_id": f"sample_{i:03d}", "still_uncertain": False} for i in range(32)]
            with patch("scripts.resolve_multi_judge_results.REPORT_DIR", root):
                manifest = build_manifest(root / "final_blind_scores.jsonl", root / "manifest.json", final_rows)
            for key, digest in manifest["artifact_sha256"].items():
                filename = "disagreement_cases.jsonl" if key == "disagreement_cases" else key + ".jsonl"
                self.assertEqual(digest, sha256_file(root / filename))
            serialized = (root / "manifest.json").read_text(encoding="utf-8")
            self.assertNotIn("api_key", serialized.casefold())


if __name__ == "__main__":
    unittest.main()
