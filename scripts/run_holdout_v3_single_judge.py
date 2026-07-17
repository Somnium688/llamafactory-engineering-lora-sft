#!/usr/bin/env python3
"""Run the frozen Holdout V3 three-way single-judge evaluation.

This workflow never runs inference. It verifies the frozen inference artifacts,
builds one deterministic A/B/C presentation per evaluation item, performs a
one-item smoke call, and only then evaluates all 24 items with the same model
and parameters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = PROJECT_ROOT / "reports/data_quality_v2"
RUN_ROOT = PROJECT_ROOT / "runs/data_quality_v2_holdout_v3"
HOLDOUT_PATH = PROJECT_ROOT / "data/evaluation/engineering_eval_holdout_v3.json"
BEHAVIOR_PATH = REPORT_ROOT / "holdout_v3_behavior_summary.json"
FAIRNESS_PATH = REPORT_ROOT / "holdout_v3_inference_fairness.json"
BLIND_INPUT_PATH = REPORT_ROOT / "holdout_v3_three_way_blind_input.jsonl"
UNBLINDING_PATH = REPORT_ROOT / "holdout_v3_three_way_unblinding.json"
RAW_PATH = REPORT_ROOT / "holdout_v3_single_judge_raw.jsonl"
VALIDATED_PATH = REPORT_ROOT / "holdout_v3_single_judge_validated.json"
RESULTS_PATH = REPORT_ROOT / "holdout_v3_three_way_results.json"
BAD_CASES_PATH = REPORT_ROOT / "holdout_v3_bad_cases.json"
MANIFEST_PATH = REPORT_ROOT / "holdout_v3_final_evaluation_manifest.json"
REPORT_PATH = PROJECT_ROOT / "docs/data_quality_v2_holdout_v3_final_evaluation_report.md"
SMOKE_DIR = RUN_ROOT / "judge_smoke"

ROLE_ORDER = ("base", "baseline_adapter_v1", "data_quality_v2_adapter")
ROLE_LABELS = {
    "base": "Base",
    "baseline_adapter_v1": "旧LoRA",
    "data_quality_v2_adapter": "新LoRA",
}
LETTERS = ("A", "B", "C")
BLIND_SEED = 20260717
EXPECTED_COUNT = 24
TEMPERATURE = 0
MAX_TOKENS = 3000
TIMEOUT_SECONDS = 120
MAX_RETRIES = 3
SCHEMA_VERSION = "data_quality_v2_holdout_v3_single_judge_1"

EXPECTED_FROZEN_HASHES = {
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
}

SCORE_LIMITS = {
    "technical_correctness": (0, 3),
    "instruction_completion": (0, 3),
    "evidence_boundary": (0, 2),
    "clarity_and_actionability": (0, 2),
}
JUDGMENT_FIELDS = {
    *SCORE_LIMITS,
    "major_factual_error",
    "format_pass",
    "answer_complete",
    "excessive_repetition",
    "rationale",
}
IDENTITY_TOKENS = (
    "baseline_adapter_v1",
    "data_quality_v2_adapter",
    "outputs/qwen25_05b_lora",
    "runs/data_quality_v2_holdout_v3",
    "adapter_path",
    "model_role",
    str(PROJECT_ROOT).replace("\\", "/").lower(),
    str(PROJECT_ROOT).lower(),
)

SYSTEM_PROMPT = """You are the sole independent technical blind judge for this evaluation. Evaluate Response A, Response B, and Response C only from their content and the supplied question material. Never infer, guess, or state model identity, training method, model family, adapter status, provenance, or which system produced an answer. Do not reward length by itself and do not penalize concise answers by itself. For underdetermined questions, reward explicit evidence boundaries and use overall_preference=uncertain when the material is insufficient to compare reliably. Use tie when multiple responses are genuinely close. Return exactly one syntactically valid JSON object and no Markdown or extra prose."""

PROMPT_TEMPLATE = """Evaluate all three anonymous responses independently, then compare them.

QUESTION
evaluation_id: {evaluation_id}
instruction:
{instruction}
input:
{input}

REFERENCE AND RUBRIC (guidance; do not treat wording as the only valid answer)
reference_answer:
{reference_answer}
rubric:
{rubric}

ANONYMOUS RESPONSES
Response A:
{response_a}

Response B:
{response_b}

Response C:
{response_c}

Score each response as follows:
- technical_correctness: integer 0..3
- instruction_completion: integer 0..3
- evidence_boundary: integer 0..2
- clarity_and_actionability: integer 0..2
- major_factual_error: boolean
- format_pass: true, false, or \"not_applicable\"
- answer_complete: boolean
- excessive_repetition: boolean
- rationale: concise content-based reason; never discuss identity or provenance

Return this exact JSON structure with all fields populated:
{schema}

overall_preference must be A, B, C, tie, or uncertain. major_error_summary and missing_key_points must be JSON arrays of concise strings. Do not force a winner when answers are close or the evidence is insufficient."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"blank JSONL line: {path}:{number}")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"non-object JSONL row: {path}:{number}")
            rows.append(row)
    return rows


def parse_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def load_runtime_config() -> dict[str, str]:
    dotenv = parse_dotenv(PROJECT_ROOT / ".env")
    groups = (
        ("JUDGE_*", "JUDGE_BASE_URL", "JUDGE_API_KEY", "JUDGE_MODEL"),
        ("DEEPSEEK_* fallback", "DEEPSEEK_BASE_URL", "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL"),
    )
    presence: dict[str, bool] = {}
    for _, base_name, key_name, model_name in groups:
        for name in (base_name, key_name, model_name):
            presence[name] = bool(os.environ.get(name) or dotenv.get(name))
    for label, base_name, key_name, model_name in groups:
        base_url = os.environ.get(base_name) or dotenv.get(base_name, "")
        api_key = os.environ.get(key_name) or dotenv.get(key_name, "")
        model = os.environ.get(model_name) or dotenv.get(model_name, "")
        if base_url and api_key and model:
            source_scope = "process environment" if all(os.environ.get(name) for name in (base_name, key_name, model_name)) else ".env"
            return {
                "source": f"{label} ({source_scope})",
                "base_url": base_url,
                "api_key": api_key,
                "model": model,
                "presence": presence,
            }
    missing = [name for name, exists in presence.items() if not exists]
    raise ValueError("no complete JUDGE_* or DEEPSEEK_* configuration; missing: " + ", ".join(missing))


def sanitized_endpoint(base_url: str) -> tuple[str, str, str]:
    clean = base_url.strip().rstrip("/")
    endpoint = clean if clean.endswith("/chat/completions") else clean + "/chat/completions"
    parsed = urllib.parse.urlparse(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("judge base URL is invalid")
    host = parsed.hostname.lower()
    provider = "deepseek" if "deepseek" in host else "openai_compatible"
    port = f":{parsed.port}" if parsed.port else ""
    return endpoint, f"{parsed.scheme}://{host}{port}/...", provider


def validate_frozen_inputs() -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    checks: dict[str, Any] = {}
    for relative, expected in EXPECTED_FROZEN_HASHES.items():
        actual = sha256_file(PROJECT_ROOT / relative)
        if actual != expected:
            raise ValueError(f"frozen SHA-256 mismatch: {relative}")
        checks[relative] = {"expected_sha256": expected, "actual_sha256": actual, "matches": True}
    fairness = json.loads(FAIRNESS_PATH.read_text(encoding="utf-8"))
    if fairness.get("status") != "pass":
        raise ValueError("inference fairness status is not pass")
    holdout = json.loads(HOLDOUT_PATH.read_text(encoding="utf-8"))
    if not isinstance(holdout, list) or len(holdout) != EXPECTED_COUNT:
        raise ValueError("Holdout V3 must contain exactly 24 items")
    expected_ids = [row["id"] for row in holdout]
    if len(set(expected_ids)) != EXPECTED_COUNT:
        raise ValueError("Holdout V3 evaluation_id values are duplicated")
    rows_by_role: dict[str, list[dict[str, Any]]] = {}
    output_hashes: dict[str, str] = {}
    adapter_identities: dict[str, Any] = {}
    for role in ROLE_ORDER:
        role_dir = RUN_ROOT / role
        manifest = json.loads((role_dir / "inference_manifest.json").read_text(encoding="utf-8"))
        raw_path = role_dir / "raw_outputs.jsonl"
        rows = load_jsonl(raw_path)
        if [row.get("evaluation_id") for row in rows] != expected_ids or len(rows) != EXPECTED_COUNT:
            raise ValueError(f"{role}: output IDs do not exactly match Holdout V3")
        expected_raw_hash = manifest["artifacts"]["raw_outputs.jsonl"]["sha256"]
        actual_raw_hash = sha256_file(raw_path)
        if actual_raw_hash != expected_raw_hash:
            raise ValueError(f"{role}: raw output hash does not match inference manifest")
        for row in rows:
            if row.get("model_role") != role:
                raise ValueError(f"{role}: raw model_role mismatch")
        rows_by_role[role] = rows
        output_hashes[role] = actual_raw_hash
        adapter_identities[role] = {
            "base_model": manifest["base_model"],
            "base_revision": manifest["base_revision"],
            "adapter_path": manifest["adapter_path"],
            "adapter_sha256": manifest["adapter_sha256"],
            "inference_output_sha256": actual_raw_hash,
        }
    checks["cross_role_evaluation_ids_equal"] = True
    checks["inference_output_hashes"] = output_hashes
    checks["adapter_identities"] = adapter_identities
    return holdout, rows_by_role, checks


def build_blind_rows(
    holdout: list[dict[str, Any]], rows_by_role: dict[str, list[dict[str, Any]]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(BLIND_SEED)
    indexed = {role: {row["evaluation_id"]: row for row in rows} for role, rows in rows_by_role.items()}
    blind_rows: list[dict[str, Any]] = []
    mapping: list[dict[str, Any]] = []
    for sample in holdout:
        roles = list(ROLE_ORDER)
        rng.shuffle(roles)
        responses = {letter: indexed[role][sample["id"]]["response"] for letter, role in zip(LETTERS, roles)}
        blind_rows.append(
            {
                "evaluation_id": sample["id"],
                "domain": sample["domain"],
                "task_type": sample["task_type"],
                "instruction": sample["instruction"],
                "input": sample.get("input", ""),
                "reference_answer": sample["reference_answer"],
                "rubric": sample["rubric"],
                "responses": responses,
            }
        )
        mapping.append(
            {
                "evaluation_id": sample["id"],
                "response_a_model_role": roles[0],
                "response_b_model_role": roles[1],
                "response_c_model_role": roles[2],
            }
        )
    forbidden_fields = {"model_role", "adapter_path", "path", "file_path", "variant"}
    if any(forbidden_fields & set(row) for row in blind_rows):
        raise ValueError("three-way blind input schema leaks identity")
    serialized = json.dumps(blind_rows, ensure_ascii=False).lower()
    if any(token in serialized for token in IDENTITY_TOKENS):
        raise ValueError("three-way blind input content leaks identity or local project path")
    atomic_jsonl(BLIND_INPUT_PATH, blind_rows)
    unblinding = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": utc_now(),
        "blind_seed": BLIND_SEED,
        "item_count": len(blind_rows),
        "blind_input_file": BLIND_INPUT_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "blind_input_sha256": sha256_file(BLIND_INPUT_PATH),
        "identity_fields_absent_from_blind_input": True,
        "mapping": mapping,
    }
    atomic_json(UNBLINDING_PATH, unblinding)
    return blind_rows, unblinding


def schema_example(evaluation_id: str) -> str:
    score = {
        "technical_correctness": 0,
        "instruction_completion": 0,
        "evidence_boundary": 0,
        "clarity_and_actionability": 0,
        "major_factual_error": False,
        "format_pass": "not_applicable",
        "answer_complete": False,
        "excessive_repetition": False,
        "rationale": "...",
    }
    value = {
        "evaluation_id": evaluation_id,
        "response_scores": {letter: score for letter in LETTERS},
        "overall_preference": "A|B|C|tie|uncertain",
        "preference_reason": "...",
        "major_error_summary": [],
        "missing_key_points": [],
    }
    return json.dumps(value, ensure_ascii=False, indent=2)


def build_prompt(row: dict[str, Any]) -> str:
    return PROMPT_TEMPLATE.format(
        evaluation_id=row["evaluation_id"],
        instruction=row["instruction"],
        input=row["input"],
        reference_answer=row["reference_answer"],
        rubric=json.dumps(row["rubric"], ensure_ascii=False, indent=2),
        response_a=row["responses"]["A"],
        response_b=row["responses"]["B"],
        response_c=row["responses"]["C"],
        schema=schema_example(row["evaluation_id"]),
    )


def make_payload(model: str, row: dict[str, Any]) -> bytes:
    value = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(row)},
        ],
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "stream": False,
        "response_format": {"type": "json_object"},
    }
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def transport(endpoint: str, api_key: str, payload: bytes) -> tuple[int, str]:
    request = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return int(response.status), response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read().decode("utf-8", errors="replace")


def extract_content(raw_response: str) -> tuple[str, str, str]:
    envelope = json.loads(raw_response)
    choice = envelope["choices"][0]
    message = choice["message"]
    content = message["content"]
    if not isinstance(content, str) or not content.strip():
        raise ValueError("judge response content is empty")
    finish_reason = choice.get("finish_reason")
    if finish_reason != "stop":
        raise ValueError(f"unexpected finish_reason={finish_reason}")
    reasoning = message.get("reasoning_content") or ""
    return content, finish_reason, reasoning


def strip_fence(content: str) -> str:
    match = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", content, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1) if match else content


def identity_leaks(value: Any) -> list[str]:
    text = json.dumps(value, ensure_ascii=False).lower()
    leaks = [token for token in IDENTITY_TOKENS if token and token in text]
    patterns = (
        r"response\s+[abc].{0,80}(?:is|was|looks like|likely|probably).{0,30}(?:base model|fine[- ]?tuned|lora|adapter)",
        r"(?:base model|old lora|new lora).{0,80}response\s+[abc]",
    )
    leaks.extend(pattern for pattern in patterns if re.search(pattern, text, flags=re.DOTALL))
    return sorted(set(leaks))


def validate_judgment(value: Any, evaluation_id: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("judge content is not a JSON object")
    required_top = {
        "evaluation_id", "response_scores", "overall_preference", "preference_reason",
        "major_error_summary", "missing_key_points",
    }
    if set(value) != required_top:
        raise ValueError("judge top-level schema fields are missing or unexpected")
    if value["evaluation_id"] != evaluation_id:
        raise ValueError("judge evaluation_id mismatch")
    scores = value["response_scores"]
    if not isinstance(scores, dict) or set(scores) != set(LETTERS):
        raise ValueError("response_scores must contain exactly A, B, and C")
    for letter in LETTERS:
        score = scores[letter]
        if not isinstance(score, dict) or set(score) != JUDGMENT_FIELDS:
            raise ValueError(f"Response {letter} score schema is invalid")
        for dimension, (minimum, maximum) in SCORE_LIMITS.items():
            number = score[dimension]
            if isinstance(number, bool) or not isinstance(number, int) or not minimum <= number <= maximum:
                raise ValueError(f"Response {letter} {dimension} is out of range")
        for name in ("major_factual_error", "answer_complete", "excessive_repetition"):
            if not isinstance(score[name], bool):
                raise ValueError(f"Response {letter} {name} must be boolean")
        if score["format_pass"] not in (True, False, "not_applicable"):
            raise ValueError(f"Response {letter} format_pass is invalid")
        if not isinstance(score["rationale"], str) or not score["rationale"].strip():
            raise ValueError(f"Response {letter} rationale is empty")
    if value["overall_preference"] not in {*LETTERS, "tie", "uncertain"}:
        raise ValueError("overall_preference is invalid")
    if not isinstance(value["preference_reason"], str) or not value["preference_reason"].strip():
        raise ValueError("preference_reason is empty")
    for name in ("major_error_summary", "missing_key_points"):
        if not isinstance(value[name], list) or any(not isinstance(item, str) for item in value[name]):
            raise ValueError(f"{name} must be a string array")
    leaks = identity_leaks(value)
    if leaks:
        raise ValueError("judge output contains identity/provenance inference or local path")
    return value


def safe_error(exc: Exception, api_key: str) -> str:
    return f"{type(exc).__name__}: {exc}".replace(api_key, "[REDACTED]") if api_key else f"{type(exc).__name__}: {exc}"


def judge_one(
    row: dict[str, Any], *, endpoint: str, api_key: str, model: str, raw_path: Path
) -> dict[str, Any]:
    payload = make_payload(model, row)
    last_error = "unknown error"
    for attempt in range(1, MAX_RETRIES + 2):
        status: int | None = None
        raw_response = ""
        content = ""
        finish_reason: str | None = None
        try:
            status, raw_response = transport(endpoint, api_key, payload)
            if not 200 <= status < 300:
                raise ValueError(f"HTTP status {status}")
            if api_key and api_key in raw_response:
                raise ValueError("provider response echoed API credential")
            content, finish_reason, _reasoning = extract_content(raw_response)
            judgment = validate_judgment(json.loads(strip_fence(content)), row["evaluation_id"])
        except Exception as exc:
            last_error = safe_error(exc, api_key)
            append_jsonl(
                raw_path,
                {
                    "evaluation_id": row["evaluation_id"],
                    "attempt": attempt,
                    "http_status": status,
                    "raw_response": raw_response.replace(api_key, "[REDACTED]") if api_key else raw_response,
                    "raw_content": content.replace(api_key, "[REDACTED]") if api_key else content,
                    "finish_reason": finish_reason,
                    "error": last_error,
                    "recorded_at_utc": utc_now(),
                },
            )
            if attempt > MAX_RETRIES:
                raise RuntimeError(
                    f"judge failed for {row['evaluation_id']} after {attempt} attempts: {last_error}"
                ) from None
            continue
        append_jsonl(
            raw_path,
            {
                "evaluation_id": row["evaluation_id"],
                "attempt": attempt,
                "http_status": status,
                "raw_response": raw_response,
                "raw_content": content,
                "finish_reason": finish_reason,
                "error": None,
                "recorded_at_utc": utc_now(),
            },
        )
        return judgment
    raise RuntimeError(last_error)


def run_smoke(row: dict[str, Any], runtime: dict[str, str], endpoint: str, public_url: str, provider: str) -> None:
    if SMOKE_DIR.exists() and any(SMOKE_DIR.iterdir()):
        raise FileExistsError(f"smoke directory is not empty: {SMOKE_DIR}")
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = SMOKE_DIR / "raw.jsonl"
    started = utc_now()
    metadata: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "started",
        "started_at_utc": started,
        "completed_at_utc": None,
        "evaluation_id": row["evaluation_id"],
        "configuration_source": runtime["source"],
        "environment_presence": runtime["presence"],
        "provider": provider,
        "base_url": public_url,
        "model": runtime["model"],
        "parameters": judge_parameters(),
        "checks": {},
        "error": None,
    }
    try:
        judgment = judge_one(
            row, endpoint=endpoint, api_key=runtime["api_key"], model=runtime["model"], raw_path=raw_path
        )
        metadata["checks"] = {
            "api_connection_success": True,
            "response_nonempty": True,
            "json_parse_success": True,
            "three_responses_scored": set(judgment["response_scores"]) == set(LETTERS),
            "overall_preference_valid": judgment["overall_preference"] in {*LETTERS, "tie", "uncertain"},
            "score_ranges_valid": True,
            "identity_guess_absent": not identity_leaks(judgment),
            "local_identity_path_absent": not identity_leaks(judgment),
            "api_key_leak_absent": runtime["api_key"] not in raw_path.read_text(encoding="utf-8"),
        }
        if not all(metadata["checks"].values()):
            raise ValueError("one or more smoke checks failed")
        metadata["status"] = "pass"
        atomic_json(SMOKE_DIR / "validated.json", judgment)
    except Exception as exc:
        metadata["status"] = "fail"
        metadata["error"] = safe_error(exc, runtime["api_key"])
        raise
    finally:
        metadata["completed_at_utc"] = utc_now()
        serialized = json.dumps(metadata, ensure_ascii=False)
        if runtime["api_key"] in serialized:
            raise RuntimeError("refusing to save smoke metadata containing API credential")
        atomic_json(SMOKE_DIR / "metadata.json", metadata)


def judge_parameters() -> dict[str, Any]:
    return {
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "timeout_seconds": TIMEOUT_SECONDS,
        "max_retries": MAX_RETRIES,
        "stream": False,
        "response_format": {"type": "json_object"},
    }


def role_mapping(unblinding: dict[str, Any]) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for row in unblinding["mapping"]:
        result[row["evaluation_id"]] = {
            "A": row["response_a_model_role"],
            "B": row["response_b_model_role"],
            "C": row["response_c_model_role"],
        }
    return result


def score_total(score: dict[str, Any]) -> int:
    return sum(score[name] for name in SCORE_LIMITS)


def aggregate(
    judgments: list[dict[str, Any]], unblinding: dict[str, Any], holdout: list[dict[str, Any]],
    rows_by_role: dict[str, list[dict[str, Any]]], behavior: dict[str, Any],
) -> dict[str, Any]:
    mapping = role_mapping(unblinding)
    samples = {row["id"]: row for row in holdout}
    inference = {role: {row["evaluation_id"]: row for row in rows} for role, rows in rows_by_role.items()}
    firsts = Counter({role: 0 for role in ROLE_ORDER})
    preference_counts = Counter()
    dimension_values: dict[str, dict[str, list[int]]] = {
        role: {name: [] for name in SCORE_LIMITS} for role in ROLE_ORDER
    }
    booleans: dict[str, Counter[str]] = {role: Counter() for role in ROLE_ORDER}
    format_counts: dict[str, Counter[str]] = {role: Counter() for role in ROLE_ORDER}
    pairwise = Counter({"improved": 0, "tied": 0, "regressed": 0})
    per_item: list[dict[str, Any]] = []
    grouped: dict[str, dict[str, dict[str, list[float]]]] = {
        "domain": defaultdict(lambda: defaultdict(lambda: defaultdict(list))),
        "task_type": defaultdict(lambda: defaultdict(lambda: defaultdict(list))),
    }
    for judgment in judgments:
        evaluation_id = judgment["evaluation_id"]
        letter_roles = mapping[evaluation_id]
        role_scores = {letter_roles[letter]: judgment["response_scores"][letter] for letter in LETTERS}
        preference = judgment["overall_preference"]
        if preference in LETTERS:
            winning_role = letter_roles[preference]
            firsts[winning_role] += 1
            preference_counts[winning_role] += 1
        else:
            winning_role = None
            preference_counts[preference] += 1
        for role, score in role_scores.items():
            for name in SCORE_LIMITS:
                dimension_values[role][name].append(score[name])
            for name in ("major_factual_error", "answer_complete", "excessive_repetition"):
                booleans[role][name] += int(score[name])
            format_key = str(score["format_pass"]).lower()
            format_counts[role][format_key] += 1
            sample = samples[evaluation_id]
            for group_name in ("domain", "task_type"):
                group_value = sample[group_name]
                for dimension in SCORE_LIMITS:
                    grouped[group_name][group_value][role][dimension].append(score[dimension])
                grouped[group_name][group_value][role]["total"].append(score_total(score))
        old_total = score_total(role_scores["baseline_adapter_v1"])
        new_total = score_total(role_scores["data_quality_v2_adapter"])
        comparison = "improved" if new_total > old_total else "regressed" if new_total < old_total else "tied"
        pairwise[comparison] += 1
        per_item.append(
            {
                "evaluation_id": evaluation_id,
                "domain": samples[evaluation_id]["domain"],
                "task_type": samples[evaluation_id]["task_type"],
                "anonymous_order": letter_roles,
                "scores_by_role": role_scores,
                "quality_total_by_role": {role: score_total(score) for role, score in role_scores.items()},
                "overall_preference_anonymous": preference,
                "overall_preference_role": winning_role or preference,
                "preference_reason": judgment["preference_reason"],
                "major_error_summary": judgment["major_error_summary"],
                "missing_key_points": judgment["missing_key_points"],
                "new_vs_old": comparison,
                "behavior_by_role": {
                    role: {
                        "generation_complete": inference[role][evaluation_id]["generation_complete"],
                        "severe_repetition": inference[role][evaluation_id]["severe_repetition"],
                        "reached_max_tokens": inference[role][evaluation_id]["reached_max_tokens"],
                        "completion_tokens": inference[role][evaluation_id]["completion_tokens"],
                    }
                    for role in ROLE_ORDER
                },
            }
        )
    averages = {
        role: {name: round(sum(values) / len(values), 6) for name, values in dimensions.items()}
        for role, dimensions in dimension_values.items()
    }
    boolean_summary = {}
    for role in ROLE_ORDER:
        boolean_summary[role] = {
            "major_factual_error_count": booleans[role]["major_factual_error"],
            "major_factual_error_rate": round(booleans[role]["major_factual_error"] / EXPECTED_COUNT, 6),
            "answer_complete_count": booleans[role]["answer_complete"],
            "answer_complete_rate": round(booleans[role]["answer_complete"] / EXPECTED_COUNT, 6),
            "excessive_repetition_count": booleans[role]["excessive_repetition"],
            "excessive_repetition_rate": round(booleans[role]["excessive_repetition"] / EXPECTED_COUNT, 6),
            "format_pass": dict(format_counts[role]),
        }
    grouped_output: dict[str, Any] = {}
    for group_name, group_values in grouped.items():
        grouped_output[group_name] = {}
        for group_value, role_values in group_values.items():
            grouped_output[group_name][group_value] = {
                role: {
                    metric: round(sum(values) / len(values), 6)
                    for metric, values in metrics.items()
                }
                for role, metrics in role_values.items()
            }
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": utc_now(),
        "judge_item_count": len(judgments),
        "single_first_place_counts": dict(firsts),
        "tie_count": preference_counts["tie"],
        "uncertain_count": preference_counts["uncertain"],
        "dimension_averages": averages,
        "outcome_metrics": boolean_summary,
        "new_vs_old_quality_total": dict(pairwise),
        "new_vs_old_definition": "improved/tied/regressed compares the sum of the four judge dimensions (0..10) per item",
        "grouped_results": grouped_output,
        "behavior_stability": behavior["roles"],
        "per_item_results": per_item,
    }


def response_excerpt(text: str, limit: int = 360) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    return compact if len(compact) <= limit else compact[:limit].rstrip() + "…"


def build_bad_cases(
    results: dict[str, Any], holdout: list[dict[str, Any]], rows_by_role: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    samples = {row["id"]: row for row in holdout}
    inference = {role: {row["evaluation_id"]: row for row in rows} for role, rows in rows_by_role.items()}
    items = results["per_item_results"]
    mandatory = [
        item for item in items
        if item["behavior_by_role"]["data_quality_v2_adapter"]["severe_repetition"]
        or item["behavior_by_role"]["data_quality_v2_adapter"]["reached_max_tokens"]
    ]
    if len(mandatory) != 1:
        raise ValueError("expected exactly one new-LoRA severe-repetition/max-token case")
    selected: list[tuple[str, dict[str, Any]]] = [("new_lora_repetition_and_length_limit", mandatory[0])]
    used = {mandatory[0]["evaluation_id"]}
    positive = sorted(
        (item for item in items if item["new_vs_old"] == "improved" and item["evaluation_id"] not in used),
        key=lambda item: item["quality_total_by_role"]["data_quality_v2_adapter"] - item["quality_total_by_role"]["baseline_adapter_v1"],
        reverse=True,
    )[:2]
    for item in positive:
        selected.append(("new_lora_better_than_old", item)); used.add(item["evaluation_id"])
    negative = sorted(
        (item for item in items if item["new_vs_old"] == "regressed" and item["evaluation_id"] not in used),
        key=lambda item: item["quality_total_by_role"]["data_quality_v2_adapter"] - item["quality_total_by_role"]["baseline_adapter_v1"],
    )[:2]
    for item in negative:
        selected.append(("old_lora_better_than_new", item)); used.add(item["evaluation_id"])
    uncertain = next(
        (item for item in items if item["overall_preference_role"] == "uncertain" and item["evaluation_id"] not in used),
        None,
    )
    if uncertain is not None and len(selected) < 6:
        selected.append(("judge_uncertain", uncertain)); used.add(uncertain["evaluation_id"])
    cases = []
    for category, item in selected[:6]:
        evaluation_id = item["evaluation_id"]
        new_score = item["scores_by_role"]["data_quality_v2_adapter"]
        old_score = item["scores_by_role"]["baseline_adapter_v1"]
        delta = item["quality_total_by_role"]["data_quality_v2_adapter"] - item["quality_total_by_role"]["baseline_adapter_v1"]
        possible_reason = (
            "新LoRA四维合计更高，可能与更完整覆盖关键点或更清楚表达证据边界有关；这是单裁判推断，不是因果证明。"
            if delta > 0 else
            "新LoRA四维合计更低，可能与关键技术点遗漏、指令完成度或表达稳定性有关；这是单裁判推断，不是因果证明。"
            if delta < 0 else
            "新旧LoRA四维合计持平；现有单题结果不足以归因于具体训练数据变化。"
        )
        if item["behavior_by_role"]["data_quality_v2_adapter"]["severe_repetition"]:
            possible_reason += " 该题同时存在确定性的严重重复与触顶，生成失控很可能损害清晰度和完整性。"
        cases.append(
            {
                "category": category,
                "evaluation_id": evaluation_id,
                "question_requirement": samples[evaluation_id]["instruction"],
                "response_summaries": {
                    role: response_excerpt(inference[role][evaluation_id]["response"]) for role in ROLE_ORDER
                },
                "judge_result": {
                    "scores_by_role": item["scores_by_role"],
                    "overall_preference": item["overall_preference_role"],
                    "preference_reason": item["preference_reason"],
                    "major_error_summary": item["major_error_summary"],
                    "missing_key_points": item["missing_key_points"],
                    "new_vs_old_quality_total_delta": delta,
                },
                "deterministic_behavior": item["behavior_by_role"],
                "possible_reason_for_new_lora_change": possible_reason,
                "capability_still_missing": item["missing_key_points"] or ["单裁判未列出缺失点；需仅将本题视为有限证据。"],
                "new_lora_technical_performance": {
                    "scores": new_score,
                    "old_lora_scores": old_score,
                    "quality_total": item["quality_total_by_role"]["data_quality_v2_adapter"],
                },
            }
        )
    return {"schema_version": SCHEMA_VERSION, "created_at_utc": utc_now(), "case_count": len(cases), "cases": cases}


def git_value(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True, encoding="utf-8"
    )
    return result.stdout.strip()


def conservative_conclusion(results: dict[str, Any]) -> str:
    old = results["dimension_averages"]["baseline_adapter_v1"]
    new = results["dimension_averages"]["data_quality_v2_adapter"]
    delta = sum(new.values()) - sum(old.values())
    comparison = results["new_vs_old_quality_total"]
    if delta >= 0.5 and comparison["improved"] > comparison["regressed"]:
        return "固定单模型裁判显示新LoRA整体技术质量优于旧LoRA，但存在一条严重重复并触顶的生成稳定性退化。"
    if delta <= -0.5 and comparison["regressed"] > comparison["improved"]:
        return "固定单模型裁判未显示数据优化转化为Holdout技术质量提升，且新LoRA仍有一条生成稳定性退化。"
    return "固定单模型裁判显示新旧LoRA整体接近或呈混合趋势；数据治理未形成明确、全面的技术优势，新LoRA另有一条生成稳定性退化。"


def markdown_report(results: dict[str, Any], bad_cases: dict[str, Any], manifest: dict[str, Any]) -> str:
    averages = results["dimension_averages"]
    metrics = results["outcome_metrics"]
    firsts = results["single_first_place_counts"]
    lines = [
        "# Data Quality V2 Holdout V3 固定单裁判三方评测报告", "",
        f"结论：{manifest['conclusion']}", "",
        "## 评测边界", "",
        "本轮是固定单一外部模型的匿名技术质量裁判，不是人工验证，也不代表客观真值。单裁判可能存在系统性偏差，Holdout仅24题；行为稳定性与技术质量分开报告。无论结果如何，本轮不修改训练数据、不重新训练。", "",
        "## 裁判配置与完整性", "",
        f"- provider：`{manifest['judge']['provider']}`", f"- base URL：`{manifest['judge']['base_url']}`",
        f"- model：`{manifest['judge']['model']}`", f"- 配置来源：`{manifest['judge']['configuration_source']}`",
        f"- 参数：temperature={TEMPERATURE}，max_tokens={MAX_TOKENS}，timeout={TIMEOUT_SECONDS}s，最多重试={MAX_RETRIES}",
        f"- smoke：通过；正式裁判：{results['judge_item_count']}/24；原始响应可由 `{RAW_PATH.relative_to(PROJECT_ROOT).as_posix()}` 追溯。", "",
        "## 行为稳定性（冻结确定性指标）", "",
        "| 系统 | complete | 严重重复 | 触顶 |", "|---|---:|---:|---:|",
    ]
    for role in ROLE_ORDER:
        behavior = results["behavior_stability"][role]
        lines.append(f"| {ROLE_LABELS[role]} | {behavior['generation_complete_count']}/24 | {behavior['severe_repetition_count']}/24 | {behavior['reached_max_tokens_count']}/24 |")
    lines.extend(["", "## 技术质量（固定单模型裁判）", "", "| 系统 | 单独第一 | technical correctness | instruction completion | evidence boundary | clarity/actionability | major error | answer complete | excessive repetition |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for role in ROLE_ORDER:
        avg = averages[role]; metric = metrics[role]
        lines.append(
            f"| {ROLE_LABELS[role]} | {firsts[role]} | {avg['technical_correctness']:.3f} | {avg['instruction_completion']:.3f} | {avg['evidence_boundary']:.3f} | {avg['clarity_and_actionability']:.3f} | {metric['major_factual_error_count']}/24 ({metric['major_factual_error_rate']:.1%}) | {metric['answer_complete_count']}/24 | {metric['excessive_repetition_count']}/24 |"
        )
    comparison = results["new_vs_old_quality_total"]
    lines.extend([
        "", f"tie={results['tie_count']}，uncertain={results['uncertain_count']}。",
        f"按四维合计分（0～10）逐题比较，新LoRA相对旧LoRA：提升 {comparison['improved']}，持平 {comparison['tied']}，退化 {comparison['regressed']}。", "",
        "各domain和task type的完整分组结果保存在三方结果JSON中；分组样本很少，只用于定位模式，不作显著性推断。", "",
        "## Bad Case", "",
    ])
    for case in bad_cases["cases"]:
        new_behavior = case["deterministic_behavior"]["data_quality_v2_adapter"]
        lines.extend([
            f"### {case['evaluation_id']}（{case['category']}）", "",
            f"- 题目要求：{case['question_requirement']}",
            f"- 裁判结果：{case['judge_result']['overall_preference']}；新旧四维合计差={case['judge_result']['new_vs_old_quality_total_delta']}。",
            f"- 新LoRA行为：complete={new_behavior['generation_complete']}，severe_repetition={new_behavior['severe_repetition']}，reached_max_tokens={new_behavior['reached_max_tokens']}。",
            f"- 可能原因：{case['possible_reason_for_new_lora_change']}",
            f"- 仍缺能力：{'；'.join(case['capability_still_missing'])}", "",
        ])
    lines.extend(["## 最终限制", "", "结果不预设新LoRA更好，不使用第二/第三裁判、人工逐题评分、Bootstrap或显著性检验。模型裁判可能偏好特定表述方式；24题不足以外推全部工程任务。行为异常是确定性现象，技术分数则只是本次固定裁判的判断。", ""])
    return "\n".join(lines)


def ensure_output_paths_fresh() -> None:
    protected = (RAW_PATH, VALIDATED_PATH, RESULTS_PATH, BAD_CASES_PATH, MANIFEST_PATH, REPORT_PATH, BLIND_INPUT_PATH, UNBLINDING_PATH)
    existing = [path.relative_to(PROJECT_ROOT).as_posix() for path in protected if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite existing evaluation outputs: " + ", ".join(existing))
    if SMOKE_DIR.exists() and any(SMOKE_DIR.iterdir()):
        raise FileExistsError("refusing to overwrite existing smoke outputs")


def run() -> int:
    ensure_output_paths_fresh()
    runtime = load_runtime_config()
    endpoint, public_url, provider = sanitized_endpoint(runtime["base_url"])
    holdout, rows_by_role, frozen_checks = validate_frozen_inputs()
    blind_rows, unblinding = build_blind_rows(holdout, rows_by_role)
    run_smoke(blind_rows[0], runtime, endpoint, public_url, provider)
    judgments: list[dict[str, Any]] = []
    for index, row in enumerate(blind_rows, 1):
        judgment = judge_one(
            row, endpoint=endpoint, api_key=runtime["api_key"], model=runtime["model"], raw_path=RAW_PATH
        )
        judgments.append(judgment)
        print(f"judge_progress={index}/{EXPECTED_COUNT} evaluation_id={row['evaluation_id']}", flush=True)
    if len(judgments) != EXPECTED_COUNT or len({row["evaluation_id"] for row in judgments}) != EXPECTED_COUNT:
        raise ValueError("formal judge output is incomplete or duplicated")
    validated = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": utc_now(),
        "validation_status": "pass",
        "expected_count": EXPECTED_COUNT,
        "validated_count": len(judgments),
        "unique_evaluation_ids": True,
        "three_anonymous_responses_each": True,
        "score_ranges_valid": True,
        "preference_values_valid": True,
        "identity_guess_or_path_leak_detected": False,
        "raw_responses_traceable": True,
        "judgments": judgments,
    }
    atomic_json(VALIDATED_PATH, validated)
    behavior = json.loads(BEHAVIOR_PATH.read_text(encoding="utf-8"))
    results = aggregate(judgments, unblinding, holdout, rows_by_role, behavior)
    atomic_json(RESULTS_PATH, results)
    bad_cases = build_bad_cases(results, holdout, rows_by_role)
    atomic_json(BAD_CASES_PATH, bad_cases)
    conclusion = conservative_conclusion(results)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": utc_now(),
        "git": {"branch": git_value("branch", "--show-current"), "commit": git_value("rev-parse", "HEAD")},
        "holdout": {"path": HOLDOUT_PATH.relative_to(PROJECT_ROOT).as_posix(), "sha256": sha256_file(HOLDOUT_PATH)},
        "systems": frozen_checks["adapter_identities"],
        "judge": {
            "provider": provider,
            "base_url": public_url,
            "model": runtime["model"],
            "configuration_source": runtime["source"],
            "parameters": judge_parameters(),
            "api_key_recorded": False,
        },
        "smoke": {
            "status": "pass",
            "evaluation_id": blind_rows[0]["evaluation_id"],
            "directory": SMOKE_DIR.relative_to(PROJECT_ROOT).as_posix(),
        },
        "blind_input": {"path": BLIND_INPUT_PATH.relative_to(PROJECT_ROOT).as_posix(), "sha256": sha256_file(BLIND_INPUT_PATH), "seed": BLIND_SEED},
        "unblinding": {"path": UNBLINDING_PATH.relative_to(PROJECT_ROOT).as_posix(), "sha256": sha256_file(UNBLINDING_PATH)},
        "judge_raw": {"path": RAW_PATH.relative_to(PROJECT_ROOT).as_posix(), "sha256": sha256_file(RAW_PATH)},
        "validated": {"path": VALIDATED_PATH.relative_to(PROJECT_ROOT).as_posix(), "sha256": sha256_file(VALIDATED_PATH)},
        "results": {"path": RESULTS_PATH.relative_to(PROJECT_ROOT).as_posix(), "sha256": sha256_file(RESULTS_PATH), "summary": {k: results[k] for k in ("single_first_place_counts", "tie_count", "uncertain_count", "dimension_averages", "new_vs_old_quality_total")}},
        "bad_cases": {"path": BAD_CASES_PATH.relative_to(PROJECT_ROOT).as_posix(), "sha256": sha256_file(BAD_CASES_PATH), "count": bad_cases["case_count"]},
        "frozen_asset_checks": frozen_checks,
        "conclusion": conclusion,
        "limitations": [
            "Fixed single-model judge; not human verification or objective ground truth.",
            "A single judge may have systematic preference bias.",
            "The Holdout contains only 24 items.",
            "Deterministic behavior metrics and judge-based technical quality are separate evidence.",
            "No second/third judge, manual per-item scoring, bootstrap, or significance test was used.",
            "No retraining or data modification follows from this evaluation.",
        ],
    }
    atomic_json(MANIFEST_PATH, manifest)
    atomic_text(REPORT_PATH, markdown_report(results, bad_cases, manifest))
    api_key = runtime["api_key"]
    persisted = (BLIND_INPUT_PATH, UNBLINDING_PATH, RAW_PATH, VALIDATED_PATH, RESULTS_PATH, BAD_CASES_PATH, MANIFEST_PATH, REPORT_PATH, SMOKE_DIR / "raw.jsonl", SMOKE_DIR / "validated.json", SMOKE_DIR / "metadata.json")
    leaked = [path.relative_to(PROJECT_ROOT).as_posix() for path in persisted if api_key in path.read_text(encoding="utf-8")]
    if leaked:
        raise RuntimeError("API credential leaked into persisted artifacts: " + ", ".join(leaked))
    print("single_judge_status=complete smoke=pass formal=24/24 api_key_leak=none")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="validate config and frozen inputs without writing or calling API")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.check_only:
            runtime = load_runtime_config()
            _, public_url, provider = sanitized_endpoint(runtime["base_url"])
            validate_frozen_inputs()
            print(json.dumps({"status": "pass", "configuration_source": runtime["source"], "provider": provider, "base_url": public_url, "model": runtime["model"], "environment_presence": runtime["presence"], "parameters": judge_parameters()}, ensure_ascii=False))
            return 0
        return run()
    except Exception as exc:
        runtime_key = ""
        try:
            runtime_key = load_runtime_config()["api_key"]
        except Exception:
            pass
        print(f"[FAIL] {safe_error(exc, runtime_key)}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
