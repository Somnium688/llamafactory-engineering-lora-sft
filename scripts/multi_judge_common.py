#!/usr/bin/env python3
"""Shared, leakage-safe helpers for the V2.0.3d-2 blind multi-judge workflow."""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports/v2_0_3/multi_judge"
JUDGE_INPUT_FIELDS = (
    "sample_id",
    "instruction",
    "input",
    "reference_answer",
    "required_concepts",
    "forbidden_claims",
    "expected_format",
    "answer_a",
    "answer_b",
)
CORE_SCORE_FIELDS = (
    "technical_correctness_a",
    "technical_correctness_b",
    "instruction_completion_a",
    "instruction_completion_b",
    "evidence_boundary_a",
    "evidence_boundary_b",
    "clarity_a",
    "clarity_b",
    "major_factual_error_a",
    "major_factual_error_b",
    "preference",
    "confidence",
    "rationale_a",
    "rationale_b",
    "preference_reason",
)
FIXED_METADATA_FIELDS = (
    "sample_id",
    "reviewer_type",
)
NORMALIZATION_AUDIT_FIELDS = (
    "metadata_normalized",
    "normalized_fields",
)
LEGACY_SCORE_FIELDS = ("sample_id", *CORE_SCORE_FIELDS, "reviewer_type")
SCORE_FIELDS = (*LEGACY_SCORE_FIELDS, *NORMALIZATION_AUDIT_FIELDS)
DIMENSION_LIMITS = {
    "technical_correctness": 3,
    "instruction_completion": 3,
    "evidence_boundary": 2,
    "clarity": 2,
}

IDENTITY_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"(?:answer\s*)?a\s*(?:is|=|:|：|是|来自|对应)\s*(?:the\s*)?(?:base|lora|adapter|qwen)",
        r"(?:answer\s*)?b\s*(?:is|=|:|：|是|来自|对应)\s*(?:the\s*)?(?:base|lora|adapter|qwen)",
        r"(?:base|lora|adapter|qwen)\s*(?:is|=|:|：|是|对应)\s*(?:answer\s*)?[ab]",
        r"answer_[ab]_variant",
        r"blind[_ -]?mapping",
        r"model\s+identity\s*(?:is|=|:)",
        r"模型身份\s*(?:是|=|:|：)",
    )
)


class OutputTruncatedError(ValueError):
    """The provider stopped because the configured output-token limit was reached."""


class UnexpectedFinishReasonError(ValueError):
    """The provider returned a terminal reason that is unsafe to parse or retry."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path.name}:{line_number}: expected JSON object")
        rows.append(value)
    return rows


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def append_jsonl_fsync(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def ensure_unique_ids(rows: list[dict[str, Any]], expected_count: int | None = None) -> None:
    ids = [row.get("sample_id") for row in rows]
    if any(not isinstance(sample_id, str) or not sample_id for sample_id in ids):
        raise ValueError("every row must have a non-empty sample_id")
    if len(ids) != len(set(ids)):
        raise ValueError("sample_id values must be unique")
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"expected exactly {expected_count} rows, got {len(rows)}")


def scan_identity_leak(value: Any) -> list[str]:
    """Detect identity assertions, while allowing technical use of terms such as LoRA."""
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return sorted({match.group(0) for pattern in IDENTITY_PATTERNS for match in pattern.finditer(text)})


def validate_judge_input(row: dict[str, Any]) -> None:
    if tuple(row.keys()) != JUDGE_INPUT_FIELDS:
        raise ValueError("judge input schema must contain only the nine frozen blind fields")
    leaks = scan_identity_leak(row)
    if leaks:
        raise ValueError(f"identity assertion detected in judge input ({len(leaks)} match(es))")


def validate_external_model_id(model_id: str, role: str) -> None:
    if not model_id.strip():
        raise ValueError(f"{role} model ID is missing")
    if "qwen" in model_id.casefold():
        raise ValueError(f"{role} must be independent of the evaluated Qwen models")


def validate_core_score(row: dict[str, Any]) -> None:
    missing = sorted(set(CORE_SCORE_FIELDS) - set(row))
    if missing:
        raise ValueError(f"score schema mismatch; missing={missing}, extra=[]")
    core = {field: row[field] for field in CORE_SCORE_FIELDS}
    extra = sorted(set(core) - set(CORE_SCORE_FIELDS))
    if extra:
        raise ValueError(f"score schema mismatch; missing=[], extra={extra}")
    for dimension, maximum in DIMENSION_LIMITS.items():
        for side in ("a", "b"):
            value = core[f"{dimension}_{side}"]
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
                raise ValueError(f"{dimension}_{side} must be an integer from 0 to {maximum}")
    for side in ("a", "b"):
        if core[f"major_factual_error_{side}"] not in {"yes", "no"}:
            raise ValueError(f"major_factual_error_{side} must be yes or no")
    if core["preference"] not in {"A", "B", "tie"}:
        raise ValueError("preference must be A, B, or tie")
    if core["confidence"] not in {"low", "medium", "high"}:
        raise ValueError("confidence must be low, medium, or high")
    for field in ("rationale_a", "rationale_b", "preference_reason"):
        if not isinstance(core[field], str) or not core[field].strip():
            raise ValueError(f"{field} must be a non-empty string")


def normalize_external_score(row: dict[str, Any], sample_id: str, reviewer_type: str) -> dict[str, Any]:
    """Validate every judgment field and normalize only fixed runtime metadata."""
    allowed = set(CORE_SCORE_FIELDS) | set(FIXED_METADATA_FIELDS)
    missing = sorted(set(CORE_SCORE_FIELDS) - set(row))
    extra = sorted(set(row) - allowed)
    if missing or extra:
        raise ValueError(f"score schema mismatch; missing={missing}, extra={extra}")
    if "sample_id" in row and row["sample_id"] != sample_id:
        raise ValueError("score sample_id does not match the requested sample")
    validate_core_score(row)
    normalized_fields: list[str] = []
    if "sample_id" not in row:
        normalized_fields.append("sample_id")
    if row.get("reviewer_type") != reviewer_type:
        normalized_fields.append("reviewer_type")
    normalized = {"sample_id": sample_id}
    normalized.update({field: row[field] for field in CORE_SCORE_FIELDS})
    normalized["reviewer_type"] = reviewer_type
    normalized["metadata_normalized"] = bool(normalized_fields)
    normalized["normalized_fields"] = normalized_fields
    validate_score(normalized, sample_id, reviewer_type, require_normalization_audit=True)
    return normalized


def validate_score(
    row: dict[str, Any],
    sample_id: str,
    reviewer_type: str,
    *,
    require_normalization_audit: bool = False,
) -> None:
    fields = set(row)
    legacy = set(LEGACY_SCORE_FIELDS)
    audited = set(SCORE_FIELDS)
    if fields not in (legacy, audited) or (require_normalization_audit and fields != audited):
        expected = audited if require_normalization_audit else legacy
        missing = sorted(expected - fields)
        extra = sorted(fields - audited)
        raise ValueError(f"score schema mismatch; missing={missing}, extra={extra}")
    validate_core_score(row)
    if row["sample_id"] != sample_id:
        raise ValueError("score sample_id does not match the requested sample")
    if row["reviewer_type"] != reviewer_type:
        raise ValueError("reviewer_type does not match the requested judge role")
    if fields == audited:
        normalized_fields = row["normalized_fields"]
        if not isinstance(row["metadata_normalized"], bool):
            raise ValueError("metadata_normalized must be boolean")
        if not isinstance(normalized_fields, list) or any(field not in FIXED_METADATA_FIELDS for field in normalized_fields):
            raise ValueError("normalized_fields may contain only sample_id and reviewer_type")
        if len(normalized_fields) != len(set(normalized_fields)):
            raise ValueError("normalized_fields must not contain duplicates")
        if row["metadata_normalized"] != bool(normalized_fields):
            raise ValueError("metadata_normalized must match normalized_fields")
    leaks = scan_identity_leak({field: row[field] for field in LEGACY_SCORE_FIELDS})
    if leaks:
        raise ValueError(f"identity assertion detected in judge output ({len(leaks)} match(es))")


SYSTEM_PROMPT = """You are an independent technical blind judge. Evaluate Answer A and Answer B only on their content. Never infer or state model identity, training method, mapping, or provenance from length, style, terminology, or any other cue. Technical terms appearing in the question are subject matter, not identity evidence. Reference material is guidance, not the only valid answer. Return exactly one complete, syntactically valid JSON object matching the full JSON example. Do not omit fields, truncate strings, or add prose or Markdown."""

JUDGE_PROMPT_TEMPLATE = """Follow this order:
1. First assess the instruction, input, Answer A, and Answer B independently.
2. Then consult the reference and rubric below to check your assessment.
3. Score both answers. Do not infer their source or identity.

QUESTION MATERIAL
sample_id: {sample_id}
instruction:
{instruction}
input:
{input}
Answer A:
{answer_a}
Answer B:
{answer_b}

REFERENCE AND RUBRIC (guidance, not the only lawful answer)
reference_answer:
{reference_answer}
required_concepts:
{required_concepts}
forbidden_claims:
{forbidden_claims}
expected_format:
{expected_format}

Return one complete strict JSON object with these exact fields. This is the full expected JSON example:
{schema}

Score ranges: technical_correctness 0-3; instruction_completion 0-3; evidence_boundary 0-2; clarity 0-2. Return every judgment field shown above. Runtime metadata (sample_id and reviewer_type) may be omitted because the local runner validates and attaches it. The JSON must close every quoted string, object, and array."""


def score_schema_example() -> str:
    value: dict[str, Any] = {}
    for dimension in DIMENSION_LIMITS:
        value[f"{dimension}_a"] = 0
        value[f"{dimension}_b"] = 0
    value.update(
        {
            "major_factual_error_a": "yes|no",
            "major_factual_error_b": "yes|no",
            "preference": "A|B|tie",
            "confidence": "low|medium|high",
            "rationale_a": "...",
            "rationale_b": "...",
            "preference_reason": "...",
        }
    )
    return json.dumps(value, ensure_ascii=False, indent=2)


def build_prompt(row: dict[str, Any], reviewer_type: str) -> str:
    allowed = {field: row[field] for field in JUDGE_INPUT_FIELDS}
    validate_judge_input(allowed)
    return JUDGE_PROMPT_TEMPLATE.format(
        **{field: allowed[field] for field in ("sample_id", "instruction", "input", "answer_a", "answer_b", "reference_answer")},
        required_concepts=json.dumps(allowed["required_concepts"], ensure_ascii=False, indent=2),
        forbidden_claims=json.dumps(allowed["forbidden_claims"], ensure_ascii=False, indent=2),
        expected_format=json.dumps(allowed["expected_format"], ensure_ascii=False, indent=2),
        schema=score_schema_example(),
        reviewer_type=reviewer_type,
    )


def endpoint_from_base_url(base_url: str) -> str:
    clean = base_url.strip().rstrip("/")
    if not clean:
        raise ValueError("JUDGE_BASE_URL is missing")
    if clean.endswith("/chat/completions"):
        return clean
    return clean + "/chat/completions"


Transport = Callable[[str, str, bytes, int], tuple[int, str]]


def urllib_transport(endpoint: str, api_key: str, payload: bytes, timeout: int) -> tuple[int, str]:
    request = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read().decode("utf-8", errors="replace")


def extract_response_parts(response_text: str) -> tuple[str, str]:
    envelope = json.loads(response_text)
    choice = envelope["choices"][0]
    finish_reason = choice.get("finish_reason")
    content = choice["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("API response content must be a JSON string")
    if not isinstance(finish_reason, str) or not finish_reason:
        raise UnexpectedFinishReasonError("missing finish_reason")
    return content, finish_reason


def strip_outer_markdown_fence(content: str) -> str:
    """Remove only one complete outer JSON/Markdown fence; never edit JSON internals."""
    match = re.fullmatch(r"\s*```(?:json)?\s*\r?\n?(.*?)\r?\n?```\s*", content, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1) if match else content


def parse_score_content(content: str) -> dict[str, Any]:
    score = json.loads(strip_outer_markdown_fence(content))
    if not isinstance(score, dict):
        raise ValueError("judge content must decode to a JSON object")
    return score


def extract_score_from_response(response_text: str) -> dict[str, Any]:
    content, finish_reason = extract_response_parts(response_text)
    if finish_reason == "length":
        raise OutputTruncatedError("finish_reason=length")
    if finish_reason != "stop":
        raise UnexpectedFinishReasonError(f"unexpected finish_reason={finish_reason}")
    return parse_score_content(content)


def make_payload(model: str, prompt: str, temperature: int, max_tokens: int) -> bytes:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "response_format": {"type": "json_object"},
    }
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _safe_raw_record(
    sample_id: str,
    attempt: int,
    status: int | None,
    response: str,
    content: str | None,
    finish_reason: str | None,
    error_category: str | None,
    error: str | None,
    api_key: str,
) -> dict[str, Any]:
    safe_response = response.replace(api_key, "[REDACTED]") if api_key else response
    safe_content = content.replace(api_key, "[REDACTED]") if api_key and content is not None else content
    safe_error = error.replace(api_key, "[REDACTED]") if api_key and error is not None else error
    return {
        "sample_id": sample_id,
        "attempt": attempt,
        "http_status": status,
        "raw_response": safe_response,
        "raw_content": safe_content,
        "finish_reason": finish_reason,
        "error_category": error_category,
        "error": safe_error,
    }


def error_category(exc: Exception) -> str:
    if isinstance(exc, OutputTruncatedError):
        return "output_truncated"
    if isinstance(exc, UnexpectedFinishReasonError):
        return "unexpected_finish_reason"
    if isinstance(exc, json.JSONDecodeError):
        return "invalid_json"
    return type(exc).__name__


def recover_scores_from_raw(
    raw_path: Path,
    scores_path: Path,
    expected_ids: set[str],
    reviewer_type: str,
) -> set[str]:
    completed: dict[str, dict[str, Any]] = {}
    if scores_path.exists():
        for score in load_jsonl(scores_path):
            sample_id = score.get("sample_id")
            if sample_id not in expected_ids or sample_id in completed:
                raise ValueError("score checkpoint contains unknown or duplicate sample_id")
            validate_score(score, sample_id, reviewer_type)
            completed[sample_id] = score
    if not raw_path.exists():
        return set(completed)
    recovered: list[dict[str, Any]] = []
    for raw in load_jsonl(raw_path):
        sample_id = raw.get("sample_id")
        if sample_id not in expected_ids:
            raise ValueError("raw checkpoint contains unknown sample_id")
        if sample_id in completed:
            continue
        try:
            model_score = extract_score_from_response(raw["raw_response"])
            score = normalize_external_score(model_score, sample_id, reviewer_type)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
        completed[sample_id] = score
        recovered.append(score)
    for score in recovered:
        append_jsonl_fsync(scores_path, score)
    return set(completed)


def execute_reviews(
    rows: list[dict[str, Any]],
    raw_path: Path,
    scores_path: Path,
    *,
    model: str,
    reviewer_type: str,
    base_url: str,
    api_key: str,
    temperature: int,
    max_tokens: int,
    timeout_seconds: int,
    max_retries: int,
    transport: Transport = urllib_transport,
) -> dict[str, Any]:
    if temperature != 0:
        raise ValueError("blind judging requires temperature=0")
    validate_external_model_id(model, reviewer_type)
    if not api_key:
        raise ValueError("JUDGE_API_KEY is missing")
    ensure_unique_ids(rows)
    for row in rows:
        validate_judge_input({field: row[field] for field in JUDGE_INPUT_FIELDS})
    expected_ids = {row["sample_id"] for row in rows}
    completed = recover_scores_from_raw(raw_path, scores_path, expected_ids, reviewer_type)
    previous_attempts: Counter[str] = Counter()
    if raw_path.exists():
        for raw in load_jsonl(raw_path):
            sample_id = raw.get("sample_id")
            if sample_id not in expected_ids:
                raise ValueError("raw checkpoint contains unknown sample_id")
            previous_attempts[sample_id] += 1
    endpoint = endpoint_from_base_url(base_url)
    api_errors = 0
    for row in rows:
        sample_id = row["sample_id"]
        if sample_id in completed:
            continue
        prompt = build_prompt(row, reviewer_type)
        payload = make_payload(model, prompt, temperature, max_tokens)
        last_error = "unknown judge error"
        for retry_index in range(1, max_retries + 2):
            attempt = previous_attempts[sample_id] + retry_index
            status: int | None = None
            response_text = ""
            content: str | None = None
            finish_reason: str | None = None
            try:
                status, response_text = transport(endpoint, api_key, payload, timeout_seconds)
                if not 200 <= status < 300:
                    raise ValueError(f"HTTP status {status}")
                content, finish_reason = extract_response_parts(response_text)
                if api_key and api_key in response_text:
                    raise ValueError("provider response echoed the API credential")
                if finish_reason == "length":
                    raise OutputTruncatedError("finish_reason=length")
                if finish_reason != "stop":
                    raise UnexpectedFinishReasonError(f"unexpected finish_reason={finish_reason}")
                model_score = parse_score_content(content)
                score = normalize_external_score(model_score, sample_id, reviewer_type)
            except Exception as exc:  # network and malformed provider responses are checkpointed uniformly
                last_error = f"{type(exc).__name__}: {exc}"
                category = error_category(exc)
                append_jsonl_fsync(
                    raw_path,
                    _safe_raw_record(
                        sample_id,
                        attempt,
                        status,
                        response_text,
                        content,
                        finish_reason,
                        category,
                        last_error,
                        api_key,
                    ),
                )
                if isinstance(exc, UnexpectedFinishReasonError):
                    api_errors += 1
                    raise RuntimeError(f"judge stopped for {sample_id} at attempt {attempt}: {last_error}") from None
                if retry_index > max_retries:
                    api_errors += 1
                    raise RuntimeError(f"judge failed for {sample_id} after {retry_index} attempts in this run: {last_error}") from None
                continue
            append_jsonl_fsync(
                raw_path,
                _safe_raw_record(sample_id, attempt, status, response_text, content, finish_reason, None, None, api_key),
            )
            append_jsonl_fsync(scores_path, score)
            completed.add(sample_id)
            break
    return {"completed_count": len(completed), "api_error_count": api_errors}


def prompt_template_sha256() -> str:
    return sha256_text(SYSTEM_PROMPT + "\n" + JUDGE_PROMPT_TEMPLATE)
