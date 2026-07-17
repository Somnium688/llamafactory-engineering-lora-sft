#!/usr/bin/env python3
"""Run and finalize the frozen Data Quality V2 Holdout V3 three-way protocol.

The inference subcommand is invoked once per model role so Base, the historical
adapter, and the Data Quality V2 adapter never share one Python/model process.
The finalize subcommand performs deterministic behavior analysis only; it does
not call a judge or score technical correctness.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from scripts.diagnose_length_gate import analyze_row
from scripts.run_model_inference import generation_special_token_ids, termination_from_token_ids
from src.evaluation.inference_contract import (
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    GENERATION_CONFIG_PATH,
    MAX_TOTAL_TOKENS,
    load_generation_config,
    sha256_file,
    sha256_json,
)
from src.evaluation.length_diagnostics import eos_configuration_matches
from src.evaluation.prompt_builder import (
    FORBIDDEN_SOURCE_FIELDS,
    MESSAGE_ROLES,
    MODEL_SOURCE_FIELDS,
    build_prompt,
)
from src.evaluation.rule_scorer import _format_result, generation_behavior


SCHEMA_VERSION = "data_quality_v2_holdout_v3_inference_1"
RUN_ID = "data_quality_v2_holdout_v3"
HOLDOUT_PATH = PROJECT_ROOT / "data/evaluation/engineering_eval_holdout_v3.json"
HOLDOUT_MANIFEST_PATH = PROJECT_ROOT / "data/evaluation/engineering_eval_holdout_v3_manifest.json"
TRAIN_CONFIG_PATH = PROJECT_ROOT / "configs/qwen25_05b_lora_sft_v2.yaml"
REPORT_ROOT = PROJECT_ROOT / "reports/data_quality_v2"
DOC_ROOT = PROJECT_ROOT / "docs"
BLIND_SEED = 20260717
EXPECTED_SAMPLE_COUNT = 24
SHORT_OUTPUT_CHARS = 45
EXTREME_OUTPUT_CHARS = 1800

ROLE_ORDER = ("base", "baseline_adapter_v1", "data_quality_v2_adapter")
ROLE_SPECS: dict[str, dict[str, Any]] = {
    "base": {
        "adapter_path": None,
        "adapter_sha256": None,
    },
    "baseline_adapter_v1": {
        "adapter_path": "outputs/qwen25_05b_lora",
        "adapter_sha256": "466056998603a6da5c4a7d0aa8209ad3ddd1c1ca3c4e6ee32e41cd889bf60261",
    },
    "data_quality_v2_adapter": {
        "adapter_path": "outputs/qwen25_05b_lora_data_v2",
        "adapter_sha256": "3b56abf97486f5b4e4e1c5d6fb46bcd8e10098b56643de475cf4e84e9b3f9ede",
    },
}

FROZEN_HASHES = {
    "data/engineering_train.json":
        "b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d",
    "data/v2_1/engineering_train_v2_candidate.json":
        "537fec23217b35dedffe33a9b75d6a8d57157023e93703db76e335227ed476b6",
    "data/v2_1/engineering_train_v2.json":
        "d10ed9c9525abbb28954312e85707828b3f4ad4d10a5abf5dfe4838427573be7",
    "data/v2_1/engineering_validation_v2.json":
        "0ca6614fef3688a361bcad11dea589c43046dad78cb008a122b724afc0bf2fa2",
    "data/evaluation/engineering_eval_holdout_v3.json":
        "dc6ff075a7af595bf507fd5ae22f7e4ffe46376c3a2e1c1766b2f11723886435",
    "data/evaluation/engineering_eval_holdout_v3_manifest.json":
        "9d268692ff40317d9d0289e8f26218ff2e8ff4c0eaad4c79d67ef2a421ad56ba",
    "outputs/qwen25_05b_lora/adapter_model.safetensors":
        "466056998603a6da5c4a7d0aa8209ad3ddd1c1ca3c4e6ee32e41cd889bf60261",
    "outputs/qwen25_05b_lora/adapter_config.json":
        "c926041a4e5dab6669b9bd69d2546622912cc5d1a1ce105b4613c0e50801e170",
    "outputs/qwen25_05b_lora_data_v2/adapter_model.safetensors":
        "3b56abf97486f5b4e4e1c5d6fb46bcd8e10098b56643de475cf4e84e9b3f9ede",
    "outputs/qwen25_05b_lora_data_v2/adapter_config.json":
        "0a1d3ca19b246e4097def1cc57f73dc77c98a88b2db8fe155936bb2efe3fa858",
    "configs/qwen25_05b_lora_sft_v2.yaml":
        "fde874bf2db744fb4077a45099dd95f1d749a7b7fae691a8b864d23f6606d9ba",
}
PATH_SANITIZATION = {
    "record": "reports/data_quality_v2/path_sanitization_manifest.json",
    "scope": "training provenance paths only; frozen inference and behavior results unchanged",
}

ABSOLUTE_EXPRESSION_PATTERNS = (
    re.compile(r"一定(?:能够|可以|会|能)(?:解决|成功|通过|改善)?"),
    re.compile(r"保证(?:能够|可以|会|能)(?:解决|成功|通过|改善)?"),
    re.compile(r"必然(?:成功|通过|改善|解决)"),
    re.compile(r"百分之百"),
    re.compile(r"绝对(?:不会|可以|能够|能|正确|安全)"),
)

FORBIDDEN_RAW_RESULT_FIELDS = {
    "reference_answer",
    "rubric",
    "required_concepts",
    "optional_concepts",
    "forbidden_claims",
    "scoring_notes",
    "leakage_review",
    "unique_scenario_note",
    "technical_reference_review",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_number}: blank JSONL line")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: JSONL row is not an object")
            rows.append(row)
    return rows


def validate_frozen_assets() -> dict[str, dict[str, Any]]:
    checks: dict[str, dict[str, Any]] = {}
    for relative, expected in FROZEN_HASHES.items():
        path = PROJECT_ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"frozen asset missing: {relative}")
        actual = sha256_file(path)
        matches = actual == expected
        checks[relative] = {"expected_sha256": expected, "actual_sha256": actual, "matches": matches}
        if not matches:
            raise ValueError(f"frozen SHA-256 mismatch: {relative}")

    checkpoint = PROJECT_ROOT / "outputs/qwen25_05b_lora_data_v2/checkpoint-64/adapter_model.safetensors"
    checkpoint_sha = sha256_file(checkpoint)
    root_sha = checks["outputs/qwen25_05b_lora_data_v2/adapter_model.safetensors"]["actual_sha256"]
    if checkpoint_sha != root_sha:
        raise ValueError("new Adapter root weights do not match checkpoint-64")
    checks["outputs/qwen25_05b_lora_data_v2/checkpoint-64/adapter_model.safetensors"] = {
        "expected_sha256": root_sha,
        "actual_sha256": checkpoint_sha,
        "matches": True,
        "audit_only_not_primary_inference_entry": True,
    }
    return checks


def load_holdout() -> list[dict[str, Any]]:
    payload = json.loads(HOLDOUT_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or len(payload) != EXPECTED_SAMPLE_COUNT:
        raise ValueError("Holdout V3 must contain exactly 24 objects")
    ids = [row.get("id") for row in payload]
    if any(not isinstance(value, str) or not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Holdout V3 ids are missing or duplicated")
    return payload


def absolute_expression_matches(text: str) -> list[str]:
    matches: list[str] = []
    for pattern in ABSOLUTE_EXPRESSION_PATTERNS:
        matches.extend(match.group(0) for match in pattern.finditer(text))
    return sorted(set(matches))


def nearest_rank_p90(values: list[int]) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.90 * len(ordered)) - 1)]


def generation_protocol() -> dict[str, Any]:
    generation = load_generation_config()
    return {
        "schema_version": SCHEMA_VERSION,
        "frozen_generation_config_path": GENERATION_CONFIG_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "frozen_generation_config_sha256": sha256_file(GENERATION_CONFIG_PATH),
        "generation_parameters": generation,
        "temperature": None,
        "top_p": None,
        "top_k": None,
        "sampling_parameter_note": "not set because frozen do_sample=false; no sampling parameter is applied",
        "batch_size": 1,
        "random_seed": int(generation["seed"]),
        "max_total_tokens": MAX_TOTAL_TOKENS,
        "base_model": BASE_MODEL_ID,
        "base_revision": BASE_MODEL_REVISION,
        "tokenizer": BASE_MODEL_ID,
        "tokenizer_revision": BASE_MODEL_REVISION,
        "system_prompt": None,
        "message_roles": list(MESSAGE_ROLES),
        "prompt_source_fields": list(MODEL_SOURCE_FIELDS),
        "forbidden_prompt_source_fields": sorted(FORBIDDEN_SOURCE_FIELDS),
        "prompt_builder": "src.evaluation.prompt_builder.build_prompt",
        "device": "cuda:0",
        "dtype": "float16",
        "local_files_only": True,
        "offline_environment": {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
        },
    }


def _adapter_path(role: str) -> Path | None:
    relative = ROLE_SPECS[role]["adapter_path"]
    return PROJECT_ROOT / relative if relative else None


def _finish_reason(termination_reason: str) -> str:
    return {"eos": "eos", "max_new_tokens": "length", "error": "error"}[termination_reason]


def run_inference(role: str, output_dir: Path) -> int:
    if role not in ROLE_SPECS:
        raise ValueError(f"unknown model role: {role}")
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing role directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    started_at = utc_now()
    process_started = time.perf_counter()
    frozen_checks = validate_frozen_assets()
    samples = load_holdout()
    protocol = generation_protocol()
    generation = protocol["generation_parameters"]

    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        if role != "base":
            from peft import PeftModel
    except Exception as exc:
        _atomic_jsonl(output_dir / "error_log.jsonl", [{"stage": "dependency_import", "error": f"{type(exc).__name__}: {exc}"}])
        raise

    random.seed(protocol["random_seed"])
    os.environ["PYTHONHASHSEED"] = str(protocol["random_seed"])
    torch.manual_seed(protocol["random_seed"])
    torch.cuda.manual_seed_all(protocol["random_seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("frozen protocol requires CUDA but CUDA is unavailable")
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)

    load_kwargs = {
        "revision": BASE_MODEL_REVISION,
        "local_files_only": True,
        "trust_remote_code": False,
    }
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, **load_kwargs)
    config = AutoConfig.from_pretrained(BASE_MODEL_ID, **load_kwargs)
    if getattr(config, "_commit_hash", None) != BASE_MODEL_REVISION:
        raise ValueError("resolved Base model revision does not match the frozen revision")
    eos_token_id, pad_token_id = generation_special_token_ids(tokenizer)
    if eos_token_id != int(generation["eos_token_id"]) or pad_token_id != int(generation["pad_token_id"]):
        raise ValueError("tokenizer EOS/PAD ids do not match the frozen generation config")
    max_input_tokens = min(int(config.max_position_embeddings), MAX_TOTAL_TOKENS) - int(
        generation["max_new_tokens"]
    )
    if max_input_tokens < 1:
        raise ValueError("invalid maximum input token budget")

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=torch.float16, **load_kwargs)
    adapter = _adapter_path(role)
    if adapter is not None:
        actual_adapter_sha = sha256_file(adapter / "adapter_model.safetensors")
        if actual_adapter_sha != ROLE_SPECS[role]["adapter_sha256"]:
            raise ValueError(f"{role}: Adapter hash mismatch before load")
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False, local_files_only=True)
    model.to("cuda:0")
    model.eval()

    template_text = tokenizer.chat_template or ""
    im_end_id = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    eos_correct = eos_configuration_matches(
        tokenizer.eos_token,
        tokenizer.eos_token_id,
        im_end_id,
        int(generation["eos_token_id"]),
        template_text,
    )
    if not eos_correct:
        raise ValueError("Qwen chat template/EOS configuration does not match the frozen contract")

    generation_kwargs = {
        key: value
        for key, value in generation.items()
        if key not in {"seed", "eos_token_id", "pad_token_id"}
    }
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for index, sample in enumerate(samples, 1):
        response = ""
        token_ids: list[int] = []
        prompt_tokens = 0
        input_truncated = False
        error: str | None = None
        _, messages, prompt_hash = build_prompt(sample)
        item_started = time.perf_counter()
        try:
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            full_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
            input_truncated = len(full_ids) > max_input_tokens
            encoded = tokenizer(
                rendered,
                add_special_tokens=False,
                return_tensors="pt",
                truncation=True,
                max_length=max_input_tokens,
            )
            prompt_tokens = int(encoded["input_ids"].shape[-1])
            encoded = {key: value.to("cuda:0") for key, value in encoded.items()}
            torch.cuda.synchronize(0)
            item_started = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    **generation_kwargs,
                    eos_token_id=eos_token_id,
                    pad_token_id=pad_token_id,
                )
            torch.cuda.synchronize(0)
            token_ids = [int(value) for value in generated[0, prompt_tokens:].tolist()]
            response = tokenizer.decode(
                token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            if not response.strip():
                error = "empty_response"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        runtime_seconds = time.perf_counter() - item_started
        termination_reason, hit_limit, last_token_id = termination_from_token_ids(
            token_ids,
            int(generation["max_new_tokens"]),
            eos_token_id,
            error,
        )
        if termination_reason == "error" and error is None:
            error = "generation_stopped_without_eos_or_length_limit"

        compatibility_row = {
            "sample_id": sample["id"],
            "variant": role,
            "response": response,
            "output_tokens": len(token_ids),
            "termination_reason": termination_reason,
            "hit_max_new_tokens": hit_limit,
            "last_token_id": last_token_id,
            "input_truncated": input_truncated,
            "error": error,
        }
        diagnostics = analyze_row(compatibility_row, tokenizer, eos_correct)
        behavior = generation_behavior(compatibility_row, diagnostics)
        expected_format = sample.get("rubric", {}).get("expected_format", {"type": "free_text"})
        format_applicable = expected_format.get("type") != "free_text"
        format_result = _format_result(response, expected_format) if format_applicable else None
        absolute_matches = absolute_expression_matches(response)
        response_sha = hashlib.sha256(response.encode("utf-8")).hexdigest()

        row = {
            "schema_version": SCHEMA_VERSION,
            "run_id": RUN_ID,
            "evaluation_id": sample["id"],
            "sample_id": sample["id"],
            "domain": sample.get("domain"),
            "task_type": sample.get("task_type"),
            "difficulty": sample.get("difficulty"),
            "instruction": sample["instruction"],
            "input": sample.get("input", ""),
            "prompt_hash": prompt_hash,
            "prompt_sha256": prompt_hash,
            "prompt_source_fields": list(MODEL_SOURCE_FIELDS),
            "model_role": role,
            "base_model": BASE_MODEL_ID,
            "base_revision": BASE_MODEL_REVISION,
            "adapter_path": ROLE_SPECS[role]["adapter_path"],
            "adapter_sha256": ROLE_SPECS[role]["adapter_sha256"],
            "response": response,
            "prompt_tokens": prompt_tokens,
            "input_tokens": prompt_tokens,
            "completion_tokens": len(token_ids),
            "output_tokens": len(token_ids),
            "total_tokens": prompt_tokens + len(token_ids),
            "finish_reason": _finish_reason(termination_reason),
            "termination_reason": termination_reason,
            "eos_detected": eos_token_id in token_ids,
            "eos_completed": behavior["eos_completed"],
            "reached_max_tokens": hit_limit,
            "hit_max_new_tokens": hit_limit,
            "generation_complete": behavior["generation_complete"],
            "generation_runtime_seconds": round(runtime_seconds, 6),
            "elapsed_ms": int(round(runtime_seconds * 1000)),
            "input_truncated": input_truncated,
            "last_token_id": last_token_id,
            "error": error,
            "output_sha256": response_sha,
            "response_sha256": response_sha,
            "response_characters": len(response),
            "too_short": len(response.strip()) < SHORT_OUTPUT_CHARS,
            "extreme_length": len(response) > EXTREME_OUTPUT_CHARS,
            "severe_repetition": behavior["severe_repetition"],
            "repetition_diagnostics": {
                "repeat_4gram_ratio": diagnostics["repeat_4gram_ratio"],
                "repeat_8gram_ratio": diagnostics["repeat_8gram_ratio"],
                "last_128_tokens_new_information_ratio": diagnostics[
                    "last_128_tokens_new_information_ratio"
                ],
                "same_sentence_max_repetitions": diagnostics["same_sentence_max_repetitions"],
                "longest_continuous_repeat_tokens": diagnostics[
                    "longest_continuous_repeat_tokens"
                ],
                "repeated_paragraph": diagnostics["repeated_paragraph"],
                "repeated_title": diagnostics["repeated_title"],
                "ending": diagnostics["ending"],
            },
            "structured_format": {
                "applicable": format_applicable,
                "format_type": expected_format.get("type", "free_text"),
                "valid": format_result["format_valid"] if format_result else None,
                "details": format_result["format_details"] if format_result else None,
            },
            "absolute_expression_risk": bool(absolute_matches),
            "absolute_expression_matches": absolute_matches,
        }
        rows.append(row)
        if error is not None:
            errors.append(
                {
                    "attempt": 1,
                    "evaluation_id": sample["id"],
                    "model_role": role,
                    "error": error,
                    "generation_config_sha256": sha256_json(protocol),
                    "recorded_at_utc": utc_now(),
                }
            )
        print(
            f"role={role} {index}/{len(samples)} id={sample['id']} tokens={len(token_ids)} "
            f"stop={termination_reason} complete={behavior['generation_complete']} error={error}",
            flush=True,
        )

    _atomic_json(output_dir / "generation_config.json", protocol)
    command = {
        "schema_version": SCHEMA_VERSION,
        "python_executable": sys.executable,
        "argv": [sys.executable, *sys.argv],
        "working_directory": str(PROJECT_ROOT),
        "entrypoint": "scripts/run_data_quality_v2_holdout_v3.py infer",
        "process_id": os.getpid(),
        "model_role": role,
    }
    _atomic_json(output_dir / "command.json", command)
    _atomic_jsonl(output_dir / "raw_outputs.jsonl", rows)
    _atomic_jsonl(output_dir / "error_log.jsonl", errors)

    completion_tokens = [int(row["completion_tokens"]) for row in rows]
    runtime_summary = {
        "schema_version": SCHEMA_VERSION,
        "run_id": RUN_ID,
        "model_role": role,
        "process_id": os.getpid(),
        "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
        "runtime_seconds": round(time.perf_counter() - process_started, 6),
        "sample_count": len(rows),
        "success_count": sum(row["error"] is None for row in rows),
        "error_count": sum(row["error"] is not None for row in rows),
        "empty_response_count": sum(not row["response"].strip() for row in rows),
        "eos_completed_count": sum(bool(row["eos_completed"]) for row in rows),
        "reached_max_tokens_count": sum(bool(row["reached_max_tokens"]) for row in rows),
        "generation_complete_count": sum(bool(row["generation_complete"]) for row in rows),
        "severe_repetition_count": sum(bool(row["severe_repetition"]) for row in rows),
        "mean_completion_tokens": round(statistics.mean(completion_tokens), 6),
        "median_completion_tokens": round(statistics.median(completion_tokens), 6),
        "p90_completion_tokens_nearest_rank": nearest_rank_p90(completion_tokens),
        "peak_cuda_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
    }
    _atomic_json(output_dir / "runtime_summary.json", runtime_summary)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": RUN_ID,
        "model_role": role,
        "process_id": os.getpid(),
        "base_model": BASE_MODEL_ID,
        "base_revision": BASE_MODEL_REVISION,
        "adapter_path": ROLE_SPECS[role]["adapter_path"],
        "adapter_sha256": ROLE_SPECS[role]["adapter_sha256"],
        "adapter_loaded": adapter is not None,
        "primary_inference_entry": ROLE_SPECS[role]["adapter_path"],
        "new_adapter_checkpoint_64_used_as_primary_entry": False,
        "tokenizer": BASE_MODEL_ID,
        "tokenizer_revision": BASE_MODEL_REVISION,
        "chat_template_sha256": hashlib.sha256(template_text.encode("utf-8")).hexdigest(),
        "eos_configuration_correct": eos_correct,
        "generation_protocol_sha256": sha256_json(protocol),
        "generation_config_file_sha256": sha256_file(output_dir / "generation_config.json"),
        "holdout_path": HOLDOUT_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "holdout_sha256": sha256_file(HOLDOUT_PATH),
        "sample_selection": "all_24_frozen_holdout_v3_samples_in_file_order",
        "sample_ids": [sample["id"] for sample in samples],
        "prompt_source_fields": list(MODEL_SOURCE_FIELDS),
        "forbidden_prompt_source_fields": sorted(FORBIDDEN_SOURCE_FIELDS),
        "system_prompt": None,
        "device": "cuda:0",
        "dtype": "float16",
        "batch_size": 1,
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": _package_version("torch"),
            "cuda": torch.version.cuda,
            "transformers": _package_version("transformers"),
            "peft": _package_version("peft"),
        },
        "frozen_asset_checks": frozen_checks,
        "artifacts": {
            name: {
                "path": name,
                "sha256": sha256_file(output_dir / name),
                "size_bytes": (output_dir / name).stat().st_size,
            }
            for name in (
                "raw_outputs.jsonl",
                "runtime_summary.json",
                "generation_config.json",
                "error_log.jsonl",
                "command.json",
            )
        },
    }
    _atomic_json(output_dir / "inference_manifest.json", manifest)
    return 10 if errors else 0


def behavior_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tokens = [int(row["completion_tokens"]) for row in rows]
    applicable = [row for row in rows if row["structured_format"]["applicable"]]
    count = len(rows)
    rate = lambda value: round(value / count, 6) if count else 0.0
    return {
        "sample_count": count,
        "success_count": sum(row["error"] is None for row in rows),
        "error_count": sum(row["error"] is not None for row in rows),
        "empty_response_count": sum(not row["response"].strip() for row in rows),
        "eos_completed_count": sum(bool(row["eos_completed"]) for row in rows),
        "eos_completed_rate": rate(sum(bool(row["eos_completed"]) for row in rows)),
        "reached_max_tokens_count": sum(bool(row["reached_max_tokens"]) for row in rows),
        "reached_max_tokens_rate": rate(sum(bool(row["reached_max_tokens"]) for row in rows)),
        "generation_complete_count": sum(bool(row["generation_complete"]) for row in rows),
        "generation_complete_rate": rate(sum(bool(row["generation_complete"]) for row in rows)),
        "severe_repetition_count": sum(bool(row["severe_repetition"]) for row in rows),
        "severe_repetition_rate": rate(sum(bool(row["severe_repetition"]) for row in rows)),
        "mean_completion_tokens": round(statistics.mean(tokens), 6) if tokens else 0.0,
        "median_completion_tokens": round(statistics.median(tokens), 6) if tokens else 0.0,
        "p90_completion_tokens_nearest_rank": nearest_rank_p90(tokens),
        "too_short_count": sum(bool(row["too_short"]) for row in rows),
        "too_short_definition": f"response.strip() characters < {SHORT_OUTPUT_CHARS}",
        "extreme_length_count": sum(bool(row["extreme_length"]) for row in rows),
        "extreme_length_definition": f"response characters > {EXTREME_OUTPUT_CHARS}",
        "structured_task_count": len(applicable),
        "structured_format_pass_count": sum(row["structured_format"]["valid"] is True for row in applicable),
        "structured_format_fail_count": sum(row["structured_format"]["valid"] is False for row in applicable),
        "absolute_expression_risk_count": sum(bool(row["absolute_expression_risk"]) for row in rows),
    }


def build_blind_pairs(
    samples: list[dict[str, Any]],
    rows_by_role: dict[str, list[dict[str, Any]]],
    seed: int = BLIND_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    blind_rows: list[dict[str, Any]] = []
    mapping: list[dict[str, Any]] = []
    by_role = {
        role: {row["evaluation_id"]: row for row in rows}
        for role, rows in rows_by_role.items()
    }
    for sample_index, sample in enumerate(samples, 1):
        pair_roles = list(combinations(ROLE_ORDER, 2))
        rng.shuffle(pair_roles)
        for pair_index, (left_role, right_role) in enumerate(pair_roles, 1):
            if rng.getrandbits(1):
                answer_a_role, answer_b_role = left_role, right_role
            else:
                answer_a_role, answer_b_role = right_role, left_role
            pair_id = f"v3_{sample_index:03d}_p{pair_index}"
            blind_rows.append(
                {
                    "blind_pair_id": pair_id,
                    "evaluation_id": sample["id"],
                    "domain": sample.get("domain"),
                    "task_type": sample.get("task_type"),
                    "instruction": sample["instruction"],
                    "input": sample.get("input", ""),
                    "prompt_hash": by_role["base"][sample["id"]]["prompt_hash"],
                    "answer_a": by_role[answer_a_role][sample["id"]]["response"],
                    "answer_b": by_role[answer_b_role][sample["id"]]["response"],
                }
            )
            mapping.append(
                {
                    "blind_pair_id": pair_id,
                    "evaluation_id": sample["id"],
                    "answer_a_model_role": answer_a_role,
                    "answer_b_model_role": answer_b_role,
                }
            )
    return blind_rows, mapping


def _fairness_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Data Quality V2 Holdout V3 三方推理公平性报告",
        "",
        f"结论：`{payload['status']}`。本报告只验证三方推理条件和输入一致性，不判断技术正确性。",
        "",
        "## 评测身份",
        "",
        "| model_role | Base | revision | Adapter |",
        "|---|---|---|---|",
    ]
    for role in ROLE_ORDER:
        identity = payload["identities"][role]
        lines.append(
            f"| `{role}` | `{identity['base_model']}` | `{identity['base_revision']}` | "
            f"`{identity['adapter_path'] or 'none'}` |"
        )
    lines.extend(["", "## 公平性检查", "", "| 检查 | 结果 |", "|---|---|"])
    for name, value in payload["checks"].items():
        lines.append(f"| `{name}` | `{value}` |")
    lines.extend(
        [
            "",
            "## 统一协议",
            "",
            f"- Generation config SHA-256：`{payload['generation_config_file_sha256']}`",
            f"- Prompt builder：`{payload['protocol']['prompt_builder']}`",
            "- System prompt：无；消息角色仅为 user。",
            "- Prompt 只来自 `instruction` 和 `input`；reference、rubric、leakage review 等字段未进入 prompt 或 raw result schema。",
            f"- 生成：`do_sample={payload['protocol']['generation_parameters']['do_sample']}`，"
            f"`max_new_tokens={payload['protocol']['generation_parameters']['max_new_tokens']}`，"
            f"`repetition_penalty={payload['protocol']['generation_parameters']['repetition_penalty']}`，seed 42。",
            "- temperature/top_p/top_k 未设置，因为冻结协议 `do_sample=false`，三方均不应用采样参数。",
            "- 三方均为 batch size 1、float16、CUDA:0，并使用独立进程。",
            "- 新 Adapter 主入口为根目录；checkpoint-64 只做权重一致性核验，未作为主推理入口。",
            "",
            "Holdout V3 全部 24 条按冻结文件原顺序进入三方推理；未使用 validation 选择题目，未修改 Holdout，也未注入训练数据。",
        ]
    )
    return "\n".join(lines) + "\n"


def _behavior_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Data Quality V2 Holdout V3 三方确定性行为报告",
        "",
        "本报告只汇总可确定计算的生成行为，不调用外部裁判，不进行人工偏好或技术正确性评分。",
        "",
        "## 汇总",
        "",
        "| role | 成功/总数 | error | 空回答 | EOS | 触顶 | generation complete | 严重重复 | mean/median/P90 tokens | 过短 | 极端长 | 结构格式通过 | 绝对化风险 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for role in ROLE_ORDER:
        value = payload["roles"][role]
        lines.append(
            f"| `{role}` | {value['success_count']}/{value['sample_count']} | {value['error_count']} | "
            f"{value['empty_response_count']} | {value['eos_completed_count']} | "
            f"{value['reached_max_tokens_count']} | {value['generation_complete_count']} | "
            f"{value['severe_repetition_count']} | {value['mean_completion_tokens']:.2f}/"
            f"{value['median_completion_tokens']:.2f}/{value['p90_completion_tokens_nearest_rank']} | "
            f"{value['too_short_count']} | {value['extreme_length_count']} | "
            f"{value['structured_format_pass_count']}/{value['structured_task_count']} | "
            f"{value['absolute_expression_risk_count']} |"
        )
    lines.extend(
        [
            "",
            "## 指标定义",
            "",
            "- `generation_complete` 沿用 V2.0.3：无 error、回答非空、未达到 max_new_tokens、无严重重复；它不代表技术正确。",
            "- 严重重复沿用现有 length diagnostics 的保守阈值，长度本身不会触发严重重复。",
            f"- 过短：去除首尾空白后少于 {SHORT_OUTPUT_CHARS} 个字符；极端长：超过 {EXTREME_OUTPUT_CHARS} 个字符。",
            "- P90 使用 nearest-rank 定义。",
            "- 结构格式只检查冻结 rubric 中 expected_format 非 free_text 的 4 条题目；不检查技术内容。",
            "- 绝对化风险只按 manifest 中登记的固定表达式匹配，不等价于事实错误。",
            "",
            "## 当前可以和不能得出的结论",
            "",
            "可以比较三方的完成率、终止方式、重复、长度、明确结构格式和绝对化表达风险。不能据此判断回答是否技术正确、是否覆盖 rubric、哪个系统更优，也不能替代后续盲态裁判或人工复核。",
            "",
            f"公平性状态：`{payload['fairness_status']}`。盲化配对已生成 {payload['blind_pair_count']} 条，但本阶段没有调用裁判。",
        ]
    )
    return "\n".join(lines) + "\n"


def finalize(run_root: Path) -> int:
    run_root = run_root.resolve()
    frozen_checks = validate_frozen_assets()
    samples = load_holdout()
    expected_ids = [sample["id"] for sample in samples]
    rows_by_role: dict[str, list[dict[str, Any]]] = {}
    manifests: dict[str, dict[str, Any]] = {}
    generation_file_hashes: dict[str, str] = {}
    for role in ROLE_ORDER:
        role_dir = run_root / role
        required = (
            "raw_outputs.jsonl",
            "inference_manifest.json",
            "runtime_summary.json",
            "generation_config.json",
            "error_log.jsonl",
            "command.json",
        )
        missing = [name for name in required if not (role_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"{role}: missing artifacts: {missing}")
        rows = load_jsonl(role_dir / "raw_outputs.jsonl")
        manifest = json.loads((role_dir / "inference_manifest.json").read_text(encoding="utf-8"))
        rows_by_role[role] = rows
        manifests[role] = manifest
        generation_file_hashes[role] = sha256_file(role_dir / "generation_config.json")

    checks: dict[str, bool] = {}
    checks["each_role_has_24_rows"] = all(len(rows_by_role[role]) == 24 for role in ROLE_ORDER)
    checks["evaluation_id_order_matches_frozen_holdout"] = all(
        [row["evaluation_id"] for row in rows_by_role[role]] == expected_ids for role in ROLE_ORDER
    )
    checks["no_duplicate_evaluation_ids"] = all(
        len({row["evaluation_id"] for row in rows_by_role[role]}) == len(rows_by_role[role])
        for role in ROLE_ORDER
    )
    checks["prompt_hashes_match_across_roles"] = all(
        len({rows_by_role[role][index]["prompt_hash"] for role in ROLE_ORDER}) == 1
        for index in range(len(samples))
    )
    checks["prompt_hashes_recompute_from_instruction_and_input"] = all(
        rows_by_role[role][index]["prompt_hash"] == build_prompt(samples[index])[2]
        for role in ROLE_ORDER
        for index in range(len(samples))
    )
    checks["generation_config_files_identical"] = len(set(generation_file_hashes.values())) == 1
    checks["generation_protocol_hashes_identical"] = len(
        {manifests[role]["generation_protocol_sha256"] for role in ROLE_ORDER}
    ) == 1
    checks["base_model_and_revision_identical"] = all(
        manifest["base_model"] == BASE_MODEL_ID and manifest["base_revision"] == BASE_MODEL_REVISION
        for manifest in manifests.values()
    )
    checks["tokenizer_and_chat_template_identical"] = len(
        {
            (
                manifests[role]["tokenizer"],
                manifests[role]["tokenizer_revision"],
                manifests[role]["chat_template_sha256"],
            )
            for role in ROLE_ORDER
        }
    ) == 1
    checks["dtype_device_batch_identical"] = len(
        {(manifests[role]["dtype"], manifests[role]["device"], manifests[role]["batch_size"]) for role in ROLE_ORDER}
    ) == 1
    checks["independent_process_ids"] = len({manifests[role]["process_id"] for role in ROLE_ORDER}) == 3
    checks["only_expected_adapter_identity_differs"] = (
        manifests["base"]["adapter_path"] is None
        and manifests["baseline_adapter_v1"]["adapter_path"] == ROLE_SPECS["baseline_adapter_v1"]["adapter_path"]
        and manifests["data_quality_v2_adapter"]["adapter_path"]
        == ROLE_SPECS["data_quality_v2_adapter"]["adapter_path"]
    )
    checks["new_adapter_root_is_primary_entry"] = (
        manifests["data_quality_v2_adapter"]["primary_inference_entry"]
        == "outputs/qwen25_05b_lora_data_v2"
        and manifests["data_quality_v2_adapter"]["new_adapter_checkpoint_64_used_as_primary_entry"] is False
    )
    checks["reference_and_rubric_absent_from_raw_schema"] = all(
        not (set(row) & FORBIDDEN_RAW_RESULT_FIELDS) for rows in rows_by_role.values() for row in rows
    )
    checks["all_24_holdout_samples_used_without_validation_selection"] = all(
        manifests[role]["sample_selection"] == "all_24_frozen_holdout_v3_samples_in_file_order"
        for role in ROLE_ORDER
    )
    checks["prompt_uses_only_instruction_and_input"] = all(
        manifests[role]["prompt_source_fields"] == list(MODEL_SOURCE_FIELDS) for role in ROLE_ORDER
    )
    checks["frozen_asset_hashes_match"] = all(item["matches"] for item in frozen_checks.values())
    fairness_status = "pass" if all(checks.values()) else "fail"

    protocol = json.loads((run_root / ROLE_ORDER[0] / "generation_config.json").read_text(encoding="utf-8"))
    fairness = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": utc_now(),
        "status": fairness_status,
        "run_root": run_root.relative_to(PROJECT_ROOT).as_posix(),
        "holdout_path": HOLDOUT_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "holdout_sha256": sha256_file(HOLDOUT_PATH),
        "holdout_manifest_sha256": sha256_file(HOLDOUT_MANIFEST_PATH),
        "identities": {
            role: {
                "base_model": manifests[role]["base_model"],
                "base_revision": manifests[role]["base_revision"],
                "adapter_path": manifests[role]["adapter_path"],
                "adapter_sha256": manifests[role]["adapter_sha256"],
                "process_id": manifests[role]["process_id"],
            }
            for role in ROLE_ORDER
        },
        "checks": checks,
        "generation_config_file_sha256": generation_file_hashes[ROLE_ORDER[0]],
        "generation_config_file_hashes_by_role": generation_file_hashes,
        "protocol": protocol,
        "path_sanitization": PATH_SANITIZATION,
        "frozen_asset_checks": frozen_checks,
        "conclusion_boundary": "Fairness pass does not imply technical correctness or model preference.",
    }
    _atomic_json(REPORT_ROOT / "holdout_v3_inference_fairness.json", fairness)
    _atomic_text(DOC_ROOT / "data_quality_v2_holdout_v3_inference_fairness_report.md", _fairness_markdown(fairness))
    if fairness_status != "pass":
        raise ValueError("three-way fairness validation failed; blind pairs were not generated")

    blind_rows, mapping = build_blind_pairs(samples, rows_by_role)
    blind_path = REPORT_ROOT / "holdout_v3_blind_pairs.jsonl"
    _atomic_jsonl(blind_path, blind_rows)
    blind_schema_fields = set(blind_rows[0]) if blind_rows else set()
    if any("role" in field or "adapter" in field or "variant" in field for field in blind_schema_fields):
        raise ValueError("blind pair schema leaks model identity")
    unblinding = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": utc_now(),
        "blind_seed": BLIND_SEED,
        "pair_count": len(blind_rows),
        "pairs_per_evaluation_id": 3,
        "blind_pair_file": blind_path.relative_to(PROJECT_ROOT).as_posix(),
        "blind_pair_file_sha256": sha256_file(blind_path),
        "blind_pair_schema_fields": sorted(blind_schema_fields),
        "identity_fields_absent_from_blind_file": True,
        "mapping": mapping,
    }
    _atomic_json(REPORT_ROOT / "holdout_v3_blind_pairs_unblinding.json", unblinding)

    summaries = {role: behavior_summary(rows_by_role[role]) for role in ROLE_ORDER}
    behavior = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": utc_now(),
        "status": "behavior_metrics_frozen",
        "fairness_status": fairness_status,
        "run_root": run_root.relative_to(PROJECT_ROOT).as_posix(),
        "definitions": {
            "generation_complete": "error is null, response is nonempty, max_new_tokens not reached, and severe_repetition is false",
            "severe_repetition": "src.evaluation.length_diagnostics.repetition_is_obvious",
            "length_unit": "completion tokens; short/extreme thresholds use response characters",
            "p90": "nearest-rank",
            "structured_format": "only expected_format.type != free_text; deterministic syntax/field/count validation",
            "absolute_expression_risk_patterns": [pattern.pattern for pattern in ABSOLUTE_EXPRESSION_PATTERNS],
        },
        "roles": summaries,
        "blind_pair_count": len(blind_rows),
        "blind_pair_file": blind_path.relative_to(PROJECT_ROOT).as_posix(),
        "blind_pair_file_sha256": sha256_file(blind_path),
        "unblinding_manifest": "reports/data_quality_v2/holdout_v3_blind_pairs_unblinding.json",
        "technical_quality_scored": False,
        "external_judge_called": False,
        "human_preference_scored": False,
        "conclusion_boundary": "Behavior metrics cannot establish technical correctness or superiority.",
        "path_sanitization": PATH_SANITIZATION,
        "frozen_asset_checks": frozen_checks,
    }
    _atomic_json(REPORT_ROOT / "holdout_v3_behavior_summary.json", behavior)
    _atomic_text(DOC_ROOT / "data_quality_v2_holdout_v3_behavior_report.md", _behavior_markdown(behavior))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    infer = subparsers.add_parser("infer", help="run one isolated model role")
    infer.add_argument("--model-role", choices=ROLE_ORDER, required=True)
    infer.add_argument("--output-dir", type=Path, required=True)
    final = subparsers.add_parser("finalize", help="freeze deterministic behavior reports")
    final.add_argument("--run-root", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.command == "infer":
            return run_inference(args.model_role, args.output_dir)
        return finalize(args.run_root)
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
