from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.build_blind_pairs import BLIND_SEED, REVIEWER_FIELDS, build_track_pairs
from scripts.check_inference_fairness import validate_fairness
from scripts.freeze_raw_inference import EXPECTED_COUNTS, verify_manifest_hashes
from scripts.preflight_v2_0_3 import find_local_model_snapshot
from scripts.run_model_inference import (
    FORBIDDEN_RESULT_FIELDS,
    generation_special_token_ids,
    load_jsonl_strict,
    prepare_resume_file,
    termination_from_token_ids,
)
from src.evaluation.inference_contract import (
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    FROZEN_HASHES,
    GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS,
    GENERATION_CONFIG,
    HOLDOUT_SCORING_POLICY,
    PRIMARY_HOLDOUT_POLICY,
    SECONDARY_HOLDOUT_POLICY,
    adapter_weights_sha256,
    load_generation_config,
    model_load_plan,
    sha256_json,
    validate_frozen_inputs,
)
from src.evaluation.prompt_builder import MODEL_SOURCE_FIELDS, build_prompt, build_prompt_text


def result_row(sample: dict[str, object], variant: str = "base", track: str = "holdout") -> dict[str, object]:
    response = "原始回答"
    return {
        "run_id": "run_1",
        "variant": variant,
        "dataset_track": track,
        "sample_id": sample["id"],
        "domain": "rag",
        "task_type": "concept_explanation",
        "difficulty": "easy",
        "prompt_sha256": build_prompt(sample)[2],
        "response": response,
        "response_sha256": hashlib.sha256(response.encode("utf-8")).hexdigest(),
        "input_tokens": 5,
        "output_tokens": 2,
        "elapsed_ms": 10,
        "input_truncated": False,
        "termination_reason": "eos",
        "hit_max_new_tokens": False,
        "last_token_id": 2,
        "error": None,
    }


class PromptBuilderTests(unittest.TestCase):
    def test_empty_input_prompt(self) -> None:
        self.assertEqual(build_prompt_text({"instruction": "解释 LoRA", "input": ""}), "解释 LoRA")

    def test_non_empty_input_prompt(self) -> None:
        self.assertEqual(
            build_prompt_text({"instruction": "分析日志", "input": "timeout"}),
            "分析日志\n\n上下文：\ntimeout",
        )

    def test_reference_and_rubric_are_not_in_prompt(self) -> None:
        prompt = build_prompt_text(
            {
                "instruction": "回答问题",
                "input": "上下文",
                "reference_answer": "REFERENCE_SENTINEL",
                "rubric": {"marker": "RUBRIC_SENTINEL"},
            }
        )
        self.assertNotIn("REFERENCE_SENTINEL", prompt)
        self.assertNotIn("RUBRIC_SENTINEL", prompt)

    def test_base_lora_prompt_sha_is_identical(self) -> None:
        sample = {"instruction": "固定问题", "input": "固定上下文"}
        self.assertEqual(build_prompt(sample)[2], build_prompt(copy.deepcopy(sample))[2])


class ContractTests(unittest.TestCase):
    def test_generation_config_and_sha_are_frozen(self) -> None:
        self.assertEqual(load_generation_config(), GENERATION_CONFIG)
        self.assertEqual(GENERATION_CONFIG["max_new_tokens"], 768)
        self.assertEqual(GENERATION_CONFIG["repetition_penalty"], 1.05)
        self.assertEqual(GENERATION_CONFIG["eos_token_id"], 151645)
        self.assertEqual(GENERATION_CONFIG["pad_token_id"], 151643)
        self.assertEqual(GENERATION_CONFIG["seed"], 42)
        self.assertEqual(len(sha256_json(GENERATION_CONFIG)), 64)

    def test_termination_reason_eos_uses_tokens(self) -> None:
        self.assertEqual(termination_from_token_ids([9, 2], 512, 2), ("eos", False, 2))

    def test_termination_reason_max_new_tokens_uses_tokens(self) -> None:
        reason, hit, last = termination_from_token_ids([7] * 768, 768, 2)
        self.assertEqual((reason, hit, last), ("max_new_tokens", True, 7))

    def test_eos_and_pad_are_explicit_with_fallback(self) -> None:
        self.assertEqual(generation_special_token_ids(SimpleNamespace(eos_token_id=2, pad_token_id=3)), (2, 3))
        self.assertEqual(generation_special_token_ids(SimpleNamespace(eos_token_id=2, pad_token_id=None)), (2, 2))

    def test_frozen_hash_mismatch_stops(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            for name in FROZEN_HASHES:
                path = Path(directory) / f"{name}.json"
                path.write_text("tampered", encoding="utf-8")
                paths[name] = path
            errors = validate_frozen_inputs(data_paths=paths, manifest_paths=())
        self.assertTrue(any("SHA-256 mismatch" in error for error in errors))

    def test_local_model_missing_stops_without_download(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(find_local_model_snapshot(cache_roots=[Path(directory)]))

    def test_base_has_no_adapter_and_lora_has_fixed_adapter(self) -> None:
        self.assertFalse(any("PeftModel" in step for step in model_load_plan("base")))
        self.assertTrue(any("PeftModel" in step for step in model_load_plan("lora")))
        self.assertEqual(
            adapter_weights_sha256(),
            "466056998603a6da5c4a7d0aa8209ad3ddd1c1ca3c4e6ee32e41cd889bf60261",
        )

    def test_inference_entry_forces_all_offline_modes(self) -> None:
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
        self.assertEqual(os.environ.get("TRANSFORMERS_OFFLINE"), "1")
        self.assertEqual(os.environ.get("HF_DATASETS_OFFLINE"), "1")


class ResumeAndFileSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.samples = [
            {"id": "sample_1", "instruction": "问题1", "input": ""},
            {"id": "sample_2", "instruction": "问题2", "input": ""},
        ]

    def test_resume_keeps_valid_prefix_without_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.jsonl"
            temporary = output.with_name(output.name + ".tmp")
            temporary.write_text(json.dumps(result_row(self.samples[0]), ensure_ascii=False) + "\n", encoding="utf-8")
            path, rows, complete = prepare_resume_file(
                output, self.samples, "run_1", "base", "holdout", resume=True, overwrite=False
            )
            self.assertEqual(path, temporary)
            self.assertEqual([row["sample_id"] for row in rows], ["sample_1"])
            self.assertFalse(complete)

    def test_corrupt_jsonl_stops(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.jsonl"
            path.write_text('{"sample_id": "ok"}\n{broken\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "corrupt JSONL"):
                load_jsonl_strict(path)

    def test_four_result_file_counts_are_fixed(self) -> None:
        self.assertEqual(
            EXPECTED_COUNTS,
            {
                "base_coverage.jsonl": 60,
                "base_holdout.jsonl": 36,
                "lora_coverage.jsonl": 60,
                "lora_holdout.jsonl": 36,
            },
        )


class FairnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = [
            {
                "id": "sample_1",
                "instruction": "回答",
                "input": "上下文",
                "evaluation_track": "held_out_generalization",
                "reference_answer": "不得注入",
                "rubric": {"required_concepts": []},
            }
        ]
        self.base = [result_row(self.dataset[0], "base")]
        self.lora = [result_row(self.dataset[0], "lora")]
        common = {
            "run_id": "run_1",
            "base_model_id": BASE_MODEL_ID,
            "base_model_revision": BASE_MODEL_REVISION,
            "tokenizer_id": BASE_MODEL_ID,
            "tokenizer_revision": BASE_MODEL_REVISION,
            "message_roles": ["user"],
            "prompt_source_fields": list(MODEL_SOURCE_FIELDS),
            "generation_config": GENERATION_CONFIG,
            "generation_config_sha256": sha256_json(GENERATION_CONFIG),
            "chat_template_sha256": "a" * 64,
            "max_input_tokens": 3328,
            "local_files_only": True,
            "offline_environment": {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
            },
            "adapter_sha256": adapter_weights_sha256(),
            "generation_calibration_exposed_sample_ids": list(
                GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS
            ),
            "primary_holdout_policy": PRIMARY_HOLDOUT_POLICY,
            "secondary_holdout_policy": SECONDARY_HOLDOUT_POLICY,
            "holdout_scoring_policy": dict(HOLDOUT_SCORING_POLICY),
            "device_type": "cuda",
            "dtype": "float16",
            "datasets": {"holdout": {"sample_ids": ["sample_1"]}},
        }
        self.metadata = {
            "common": common,
            "variants": {
                "base": {
                    "process_id": 10,
                    "device_type": "cuda",
                    "dtype": "float16",
                    "adapter_loaded": False,
                    "adapter_sha256": None,
                    "load_plan": list(model_load_plan("base")),
                    "load_status": "success",
                },
                "lora": {
                    "process_id": 11,
                    "device_type": "cuda",
                    "dtype": "float16",
                    "adapter_loaded": True,
                    "adapter_sha256": adapter_weights_sha256(),
                    "load_plan": list(model_load_plan("lora")),
                    "load_status": "success",
                },
            },
        }

    def _errors(self, base=None, lora=None) -> list[str]:
        return validate_fairness(
            self.base if base is None else base,
            self.lora if lora is None else lora,
            self.metadata,
            self.dataset,
        )

    def test_valid_pair_passes_and_prompt_sha_matches(self) -> None:
        self.assertEqual(self._errors(), [])

    def test_duplicate_or_missing_sample_fails(self) -> None:
        self.assertTrue(any("duplicate sample ids" in error for error in self._errors(base=self.base * 2)))
        self.assertTrue(any("missing sample ids" in error for error in self._errors(lora=[])))

    def test_empty_response_and_leaked_field_fail(self) -> None:
        rows = copy.deepcopy(self.base)
        rows[0]["response"] = ""
        rows[0]["reference_answer"] = "leak"
        errors = self._errors(base=rows)
        self.assertTrue(any("response is empty" in error for error in errors))
        self.assertTrue(any("result-field leakage" in error for error in errors))
        self.assertIn("reference_answer", FORBIDDEN_RESULT_FIELDS)


class BlindAndFreezeTests(unittest.TestCase):
    @staticmethod
    def _blind_inputs(count: int = 20):
        dataset = [
            {"id": f"s{i}", "instruction": f"q{i}", "input": "", "evaluation_track": "domain_coverage"}
            for i in range(count)
        ]
        base = [result_row(sample, "base", "coverage") for sample in dataset]
        lora = [result_row(sample, "lora", "coverage") for sample in dataset]
        for row in lora:
            row["response"] = "LoRA raw"
            row["response_sha256"] = hashlib.sha256(b"LoRA raw").hexdigest()
        return dataset, base, lora

    def test_blind_ab_order_is_reproducible_and_mixed(self) -> None:
        dataset, base, lora = self._blind_inputs()
        first = build_track_pairs(dataset, base, lora, "coverage", random.Random(BLIND_SEED))
        second = build_track_pairs(dataset, base, lora, "coverage", random.Random(BLIND_SEED))
        self.assertEqual(first, second)
        self.assertEqual({row["answer_a_variant"] for row in first[1]}, {"base", "lora"})

    def test_blind_reviewer_does_not_leak_variant_and_mapping_is_one_to_one(self) -> None:
        dataset, base, lora = self._blind_inputs()
        reviewer, mapping = build_track_pairs(dataset, base, lora, "coverage", random.Random(BLIND_SEED))
        self.assertTrue(all(set(row) == REVIEWER_FIELDS for row in reviewer))
        self.assertTrue(all("variant" not in key for row in reviewer for key in row))
        self.assertEqual([row["sample_id"] for row in reviewer], [row["sample_id"] for row in mapping])

    def test_raw_manifest_hash_verification(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = root / "runs/v2_0_3/run_1"
            run_dir.mkdir(parents=True)
            raw = {"base_coverage.jsonl": b"raw\n"}
            blind = {"blind_coverage.jsonl": b"blind\n"}
            for name, data in {**raw, **blind, "blind_mapping.json": b"map\n", "run_metadata.json": b"meta\n"}.items():
                (run_dir / name).write_bytes(data)
            digest = lambda name: hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
            manifest = {
                "run_directory": "runs/v2_0_3/run_1",
                "raw_result_files": {name: {"sha256": digest(name)} for name in raw},
                "blind_files": {name: {"sha256": digest(name)} for name in blind},
                "blind_mapping": {"sha256": digest("blind_mapping.json")},
                "run_metadata": {"sha256": digest("run_metadata.json")},
            }
            self.assertEqual(verify_manifest_hashes(manifest, root), [])
            (run_dir / "base_coverage.jsonl").write_text("changed", encoding="utf-8")
            self.assertTrue(verify_manifest_hashes(manifest, root))


if __name__ == "__main__":
    unittest.main()
