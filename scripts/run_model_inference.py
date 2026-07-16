#!/usr/bin/env python3
"""Run one isolated Base or LoRA process over one or more frozen tracks."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# These gates are set before importing Transformers/PEFT and are inherited by
# every process launched by the orchestration scripts.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from src.evaluation.inference_contract import (
    ADAPTER_PATH,
    ADAPTER_RELATIVE_PATH,
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    COVERAGE_PATH,
    HOLDOUT_PATH,
    GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS,
    HOLDOUT_SCORING_POLICY,
    MAX_TOTAL_TOKENS,
    PRIMARY_HOLDOUT_POLICY,
    RANDOM_SEED,
    SECONDARY_HOLDOUT_POLICY,
    adapter_config_errors,
    adapter_weights_sha256,
    load_adapter_config,
    load_generation_config,
    model_load_plan,
    sha256_file,
    sha256_json,
    validate_frozen_inputs,
)
from src.evaluation.prompt_builder import (
    FORBIDDEN_SOURCE_FIELDS,
    MESSAGE_ROLES,
    MODEL_SOURCE_FIELDS,
    build_prompt,
)


REQUIRED_RESULT_FIELDS = {
    "run_id",
    "variant",
    "dataset_track",
    "sample_id",
    "domain",
    "task_type",
    "difficulty",
    "prompt_sha256",
    "response",
    "response_sha256",
    "input_tokens",
    "output_tokens",
    "elapsed_ms",
    "input_truncated",
    "termination_reason",
    "hit_max_new_tokens",
    "last_token_id",
    "error",
}
FORBIDDEN_RESULT_FIELDS = {
    "reference_answer",
    "required_concepts",
    "optional_concepts",
    "forbidden_claims",
    "scoring_notes",
    "rubric",
    "leakage_risk",
    "leakage_review",
    "human_score",
    "automatic_score",
}
EXPECTED_DATASETS = {"coverage": COVERAGE_PATH, "holdout": HOLDOUT_PATH}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_value(args: list[str], cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=cwd, check=False, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else None


def _load_records(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError("dataset must contain a JSON object array")
    ids = [item.get("id") for item in payload]
    if any(not isinstance(sample_id, str) or not sample_id for sample_id in ids):
        raise ValueError("every dataset sample must have a non-empty string id")
    if len(ids) != len(set(ids)):
        raise ValueError("dataset contains duplicate sample ids")
    return payload


def _select_records(records: list[dict[str, Any]], sample_ids: list[str] | None) -> list[dict[str, Any]]:
    if not sample_ids:
        return list(records)
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("--sample-ids contains duplicates")
    by_id = {item["id"]: item for item in records}
    missing = [sample_id for sample_id in sample_ids if sample_id not in by_id]
    if missing:
        raise ValueError(f"requested sample ids are missing: {', '.join(missing)}")
    return [by_id[sample_id] for sample_id in sample_ids]


def _validate_job_path(track: str, path: Path) -> Path:
    if track not in EXPECTED_DATASETS:
        raise ValueError(f"unsupported dataset track: {track}")
    resolved = path.resolve()
    if resolved != EXPECTED_DATASETS[track].resolve():
        raise ValueError(f"{track} must use the frozen dataset path")
    return resolved


def _resolve_runtime(requested: str, torch: Any) -> tuple[str, str, Any]:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device_type = "cuda" if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()) else "cpu"
    dtype = torch.float16 if device_type == "cuda" else torch.float32
    return device_type, str(dtype).removeprefix("torch."), dtype


def termination_from_token_ids(
    token_ids: list[int], max_new_tokens: int, eos_token_id: int, error: str | None = None
) -> tuple[str, bool, int]:
    """Classify termination from generated token ids, never from decoded text."""
    last_token_id = int(token_ids[-1]) if token_ids else 0
    if error is not None:
        return "error", False, last_token_id
    if eos_token_id in token_ids:
        return "eos", False, last_token_id
    if len(token_ids) >= max_new_tokens:
        return "max_new_tokens", True, last_token_id
    # Generation without EOS before the hard limit violates this frozen contract.
    return "error", False, last_token_id


def generation_special_token_ids(tokenizer: Any) -> tuple[int, int]:
    """Return explicit EOS/PAD ids, with the contractually required PAD fallback."""
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        raise ValueError("tokenizer eos_token_id is missing")
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_token_id
    return int(eos_token_id), int(pad_token_id)


def load_jsonl_strict(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"{path.name}:{line_number} is blank")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{line_number} is corrupt JSONL") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number} must be an object")
            rows.append(row)
    return rows


def validate_resume_rows(
    rows: list[dict[str, Any]], selected: list[dict[str, Any]], run_id: str, variant: str, track: str
) -> None:
    if len(rows) > len(selected):
        raise ValueError("resume file has more rows than the selected dataset")
    ids = [row.get("sample_id") for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("resume file contains duplicate sample ids")
    expected_prefix = [sample["id"] for sample in selected[: len(rows)]]
    if ids != expected_prefix:
        raise ValueError("resume rows are not the exact fixed-order prefix")
    for row, sample in zip(rows, selected):
        missing = REQUIRED_RESULT_FIELDS - set(row)
        leaked = FORBIDDEN_RESULT_FIELDS & set(row)
        if missing:
            raise ValueError(f"{row.get('sample_id')}: missing fields: {sorted(missing)}")
        if leaked:
            raise ValueError(f"{row.get('sample_id')}: forbidden fields: {sorted(leaked)}")
        if row.get("run_id") != run_id or row.get("variant") != variant or row.get("dataset_track") != track:
            raise ValueError(f"{row.get('sample_id')}: resume identity mismatch")
        if row.get("prompt_sha256") != build_prompt(sample)[2]:
            raise ValueError(f"{row.get('sample_id')}: prompt hash mismatch")
        response = row.get("response")
        if not isinstance(response, str):
            raise ValueError(f"{row.get('sample_id')}: response must be a string")
        if row.get("response_sha256") != hashlib.sha256(response.encode("utf-8")).hexdigest():
            raise ValueError(f"{row.get('sample_id')}: response hash mismatch")
        if row.get("termination_reason") not in {"eos", "max_new_tokens", "error"}:
            raise ValueError(f"{row.get('sample_id')}: invalid termination_reason")


def prepare_resume_file(
    output: Path,
    selected: list[dict[str, Any]],
    run_id: str,
    variant: str,
    track: str,
    *,
    resume: bool,
    overwrite: bool,
) -> tuple[Path, list[dict[str, Any]], bool]:
    """Return temporary path, valid prefix, and whether the final file is complete."""
    temporary = output.with_name(output.name + ".tmp")
    if overwrite:
        if temporary.exists():
            temporary.unlink()
        return temporary, [], False
    if not resume:
        if output.exists() or temporary.exists():
            raise FileExistsError(f"output exists (use --resume or --overwrite): {output}")
        return temporary, [], False

    source = temporary if temporary.exists() else output if output.exists() else None
    if source is None:
        return temporary, [], False
    rows = load_jsonl_strict(source)
    validate_resume_rows(rows, selected, run_id, variant, track)
    complete = len(rows) == len(selected)
    if source == output and not complete:
        temporary.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output, temporary)
    return temporary, rows, complete


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _update_metadata(path: Path, common: dict[str, Any], variant: str, variant_data: dict[str, Any]) -> None:
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = {
            "schema_version": "v2_0_3b",
            "run_id": common["run_id"],
            "started_at_utc": utc_now(),
            "common": common,
            "variants": {},
        }
    if payload.get("common") != common:
        raise ValueError("existing run metadata conflicts with the frozen inference contract")
    payload.setdefault("variants", {})[variant] = variant_data
    payload["last_updated_at_utc"] = utc_now()
    _write_json_atomic(path, payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("base", "lora"), required=True)
    parser.add_argument(
        "--job",
        action="append",
        nargs=3,
        metavar=("TRACK", "DATASET", "OUTPUT"),
        required=True,
        help="Repeat for coverage and holdout; one model load serves all jobs.",
    )
    parser.add_argument("--sample-ids", nargs="+")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")
    return args


def main() -> int:
    args = parse_args()
    freeze_errors = validate_frozen_inputs()
    if freeze_errors:
        for error in freeze_errors:
            print(f"[FAIL] frozen input validation: {error}", file=sys.stderr)
        return 3
    try:
        generation_config = load_generation_config()
        adapter_config = load_adapter_config()
        config_errors = adapter_config_errors(adapter_config)
        if config_errors:
            raise ValueError("; ".join(config_errors))
        run_id = args.run_id or Path(args.job[0][2]).parent.name
        jobs: list[dict[str, Any]] = []
        tracks: set[str] = set()
        outputs: set[Path] = set()
        for track, dataset_text, output_text in args.job:
            if track in tracks:
                raise ValueError(f"duplicate track job: {track}")
            dataset = _validate_job_path(track, Path(dataset_text))
            output = Path(output_text).resolve()
            if output in outputs:
                raise ValueError("job outputs must be unique")
            records = _load_records(dataset)
            selected = _select_records(records, args.sample_ids)
            jobs.append({"track": track, "dataset": dataset, "output": output, "selected": selected})
            tracks.add(track)
            outputs.add(output)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        print(f"[FAIL] inference input validation: {exc}", file=sys.stderr)
        return 4

    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        if args.variant == "lora":
            from peft import PeftModel
    except Exception as exc:
        print(f"[FAIL] ML dependency import: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 5

    process_started = time.perf_counter()
    variant_started_at = utc_now()
    try:
        device_type, dtype_name, torch_dtype = _resolve_runtime(args.device, torch)
        random.seed(RANDOM_SEED)
        os.environ["PYTHONHASHSEED"] = str(RANDOM_SEED)
        torch.manual_seed(RANDOM_SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(RANDOM_SEED)

        load_kwargs = {
            "revision": BASE_MODEL_REVISION,
            "local_files_only": True,
            "trust_remote_code": False,
        }
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, **load_kwargs)
        model_config = AutoConfig.from_pretrained(BASE_MODEL_ID, **load_kwargs)
        actual_revision = getattr(model_config, "_commit_hash", None)
        if actual_revision != BASE_MODEL_REVISION:
            raise ValueError(f"Base revision mismatch: {actual_revision}")
        context_window = int(getattr(model_config, "max_position_embeddings", MAX_TOTAL_TOKENS))
        max_input_tokens = min(context_window, MAX_TOTAL_TOKENS) - int(generation_config["max_new_tokens"])
        if max_input_tokens < 1:
            raise ValueError("model context window is smaller than max_new_tokens")
        tokenizer_eos_token_id, tokenizer_pad_token_id = generation_special_token_ids(tokenizer)
        eos_token_id = int(generation_config["eos_token_id"])
        pad_token_id = int(generation_config["pad_token_id"])
        if eos_token_id != tokenizer_eos_token_id:
            raise ValueError("generation config eos_token_id does not match the fixed tokenizer")
        if pad_token_id != tokenizer_pad_token_id:
            raise ValueError("generation config pad_token_id does not match the fixed tokenizer")

        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID, dtype=torch_dtype, **load_kwargs
        )
        if args.variant == "lora":
            model = PeftModel.from_pretrained(
                model, str(ADAPTER_PATH), is_trainable=False, local_files_only=True
            )
        model.to(device_type)
        model.eval()
    except Exception as exc:
        print(f"[FAIL] model_load_error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 6

    template_text = tokenizer.chat_template or ""
    common = {
        "run_id": run_id,
        "base_model_id": BASE_MODEL_ID,
        "base_model_revision": BASE_MODEL_REVISION,
        "tokenizer_id": BASE_MODEL_ID,
        "tokenizer_revision": BASE_MODEL_REVISION,
        "chat_template_sha256": hashlib.sha256(template_text.encode("utf-8")).hexdigest(),
        "message_roles": list(MESSAGE_ROLES),
        "prompt_source_fields": list(MODEL_SOURCE_FIELDS),
        "forbidden_source_fields": sorted(FORBIDDEN_SOURCE_FIELDS),
        "generation_config": generation_config,
        "generation_config_sha256": sha256_json(generation_config),
        "random_seed": RANDOM_SEED,
        "eos_token_id": int(eos_token_id),
        "pad_token_id": int(pad_token_id),
        "max_total_tokens": MAX_TOTAL_TOKENS,
        "max_input_tokens": max_input_tokens,
        "truncation_side": tokenizer.truncation_side,
        "local_files_only": True,
        "offline_environment": {
            "HF_HUB_OFFLINE": os.environ["HF_HUB_OFFLINE"],
            "TRANSFORMERS_OFFLINE": os.environ["TRANSFORMERS_OFFLINE"],
            "HF_DATASETS_OFFLINE": os.environ["HF_DATASETS_OFFLINE"],
        },
        "adapter_path": ADAPTER_RELATIVE_PATH.as_posix(),
        "adapter_sha256": adapter_weights_sha256(),
        "generation_calibration_exposed_sample_ids": list(GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS),
        "primary_holdout_policy": PRIMARY_HOLDOUT_POLICY,
        "secondary_holdout_policy": SECONDARY_HOLDOUT_POLICY,
        "holdout_scoring_policy": dict(HOLDOUT_SCORING_POLICY),
        "device_type": device_type,
        "dtype": dtype_name,
        "datasets": {
            job["track"]: {
                "dataset_file_sha256": sha256_file(job["dataset"]),
                "sample_ids": [item["id"] for item in job["selected"]],
            }
            for job in jobs
        },
    }
    print(f"device={device_type} dtype={dtype_name}")
    print(f"base_model={BASE_MODEL_ID}@{BASE_MODEL_REVISION} (local cache only)")
    print(f"adapter={ADAPTER_RELATIVE_PATH.as_posix() if args.variant == 'lora' else 'not loaded for base'}")
    print(f"generation_config={json.dumps(generation_config, sort_keys=True)}")

    if device_type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    all_rows: dict[str, list[dict[str, Any]]] = {}
    any_error = False
    generation_kwargs = {
        key: value
        for key, value in generation_config.items()
        if key not in {"seed", "eos_token_id", "pad_token_id"}
    }

    for job in jobs:
        track = job["track"]
        selected = job["selected"]
        output = job["output"]
        output.parent.mkdir(parents=True, exist_ok=True)
        try:
            temporary, rows, complete = prepare_resume_file(
                output,
                selected,
                run_id,
                args.variant,
                track,
                resume=args.resume,
                overwrite=args.overwrite,
            )
        except (OSError, UnicodeError, ValueError, FileExistsError) as exc:
            print(f"[FAIL] output safety validation: {exc}", file=sys.stderr)
            return 7
        if complete:
            all_rows[track] = rows
            any_error = any_error or any(row["error"] is not None for row in rows)
            print(f"track={track} already_complete=true rows={len(rows)}")
            continue

        mode = "a" if rows else "w"
        with temporary.open(mode, encoding="utf-8", newline="\n") as handle:
            for sample in selected[len(rows) :]:
                response = ""
                input_tokens = 0
                token_ids: list[int] = []
                truncated = False
                error: str | None = None
                _, messages, prompt_hash = build_prompt(sample)
                started = time.perf_counter()
                try:
                    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    full_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
                    truncated = len(full_ids) > max_input_tokens
                    encoded = tokenizer(
                        rendered,
                        add_special_tokens=False,
                        return_tensors="pt",
                        truncation=True,
                        max_length=max_input_tokens,
                    )
                    input_tokens = int(encoded["input_ids"].shape[-1])
                    encoded = {key: value.to(device_type) for key, value in encoded.items()}
                    if device_type == "cuda":
                        torch.cuda.synchronize()
                        started = time.perf_counter()
                    with torch.inference_mode():
                        generated = model.generate(
                            **encoded,
                            **generation_kwargs,
                            eos_token_id=int(eos_token_id),
                            pad_token_id=int(pad_token_id),
                        )
                    if device_type == "cuda":
                        torch.cuda.synchronize()
                    token_ids = [int(value) for value in generated[0, input_tokens:].tolist()]
                    response = tokenizer.decode(
                        token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                    )
                    if not response.strip():
                        error = "empty_response"
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                elapsed_ms = int(round((time.perf_counter() - started) * 1000))
                reason, hit_limit, last_token_id = termination_from_token_ids(
                    token_ids,
                    int(generation_config["max_new_tokens"]),
                    int(eos_token_id),
                    error,
                )
                if reason == "error" and error is None:
                    error = "generation_stopped_without_eos_or_length_limit"
                row = {
                    "run_id": run_id,
                    "variant": args.variant,
                    "dataset_track": track,
                    "sample_id": sample["id"],
                    "domain": sample.get("domain"),
                    "task_type": sample.get("task_type"),
                    "difficulty": sample.get("difficulty"),
                    "prompt_sha256": prompt_hash,
                    "response": response,
                    "response_sha256": hashlib.sha256(response.encode("utf-8")).hexdigest(),
                    "input_tokens": input_tokens,
                    "output_tokens": len(token_ids),
                    "elapsed_ms": elapsed_ms,
                    "input_truncated": truncated,
                    "termination_reason": reason,
                    "hit_max_new_tokens": hit_limit,
                    "last_token_id": last_token_id,
                    "error": error,
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                rows.append(row)
                any_error = any_error or error is not None
                print(
                    f"track={track} sample_id={sample['id']} elapsed_ms={elapsed_ms} "
                    f"termination_reason={reason} error={error}",
                    flush=True,
                )
        validate_resume_rows(rows, selected, run_id, args.variant, track)
        if len(rows) != len(selected):
            print(f"[FAIL] {track} result count mismatch", file=sys.stderr)
            return 8
        os.replace(temporary, output)
        all_rows[track] = rows

    peak_bytes = int(torch.cuda.max_memory_allocated()) if device_type == "cuda" else None
    result_files = {
        job["track"]: {
            "path": job["output"].name,
            "sha256": sha256_file(job["output"]),
            "count": len(all_rows[job["track"]]),
        }
        for job in jobs
    }
    flattened = [row for job in jobs for row in all_rows[job["track"]]]
    termination_counts = {
        reason: sum(row["termination_reason"] == reason for row in flattened)
        for reason in ("eos", "max_new_tokens", "error")
    }
    variant_metadata = {
        "variant": args.variant,
        "process_id": os.getpid(),
        "load_plan": list(model_load_plan(args.variant)),
        "load_status": "success",
        "adapter_loaded": args.variant == "lora",
        "adapter_sha256": adapter_weights_sha256() if args.variant == "lora" else None,
        "device_type": device_type,
        "dtype": dtype_name,
        "started_at_utc": variant_started_at,
        "finished_at_utc": utc_now(),
        "elapsed_seconds": round(time.perf_counter() - process_started, 3),
        "sample_count": len(flattened),
        "success_count": sum(row["error"] is None for row in flattened),
        "error_count": sum(row["error"] is not None for row in flattened),
        "termination_counts": termination_counts,
        "input_truncated_count": sum(bool(row["input_truncated"]) for row in flattened),
        "average_input_tokens": sum(row["input_tokens"] for row in flattened) / len(flattened),
        "average_output_tokens": sum(row["output_tokens"] for row in flattened) / len(flattened),
        "average_elapsed_ms": sum(row["elapsed_ms"] for row in flattened) / len(flattened),
        "peak_cuda_memory_allocated_bytes": peak_bytes,
        "result_files": result_files,
        "environment": {
            "gpu": torch.cuda.get_device_name(0) if device_type == "cuda" else None,
            "pytorch": _package_version("torch"),
            "cuda": torch.version.cuda,
            "transformers": _package_version("transformers"),
            "peft": _package_version("peft"),
        },
    }
    failures = [
        {
            "variant": row["variant"],
            "dataset_track": row["dataset_track"],
            "sample_id": row["sample_id"],
            "error": row["error"],
        }
        for row in flattened
        if row["error"] is not None or not row["response"].strip()
    ]
    if failures:
        _write_json_atomic(Path(args.job[0][2]).resolve().parent / f"failures_{args.variant}.json", failures)
    metadata_path = args.metadata or Path(args.job[0][2]).resolve().parent / "run_metadata.json"
    try:
        _update_metadata(metadata_path, common, args.variant, variant_metadata)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        print(f"[FAIL] metadata write: {exc}", file=sys.stderr)
        return 9
    return 10 if any_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
