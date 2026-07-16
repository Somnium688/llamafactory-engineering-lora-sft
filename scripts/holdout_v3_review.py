#!/usr/bin/env python3
"""Leakage-safe multi-model technical review and freeze gates for Holdout V3."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.multi_judge_common import (
    append_jsonl_fsync,
    endpoint_from_base_url,
    extract_response_parts,
    load_jsonl,
    parse_score_content,
    urllib_transport,
    write_jsonl_atomic,
)
from scripts.validate_holdout_v3 import validate_holdout_v3


EXPECTED_DRAFT_SHA256 = "7ec03984c5ad4776bc6ceff7e71b9d1ff93967f0a81fb39475fddbe73bf6bf4f"
EXPECTED_DOMAINS = {
    "agent_langgraph": 4,
    "general_engineering": 4,
    "lora_sft": 4,
    "python_git_environment": 4,
    "rag": 4,
    "wireless_80211b": 4,
}
INPUT_FIELDS = (
    "id",
    "domain",
    "task_type",
    "difficulty",
    "instruction",
    "input",
    "reference_answer",
    "rubric",
    "unique_scenario_note",
    "leakage_review",
    "nearest_existing_summaries",
)
CODEX_ADJUDICATION_INPUT_FIELDS = (
    "id",
    "domain",
    "task_type",
    "difficulty",
    "instruction",
    "input",
    "reference_answer",
    "rubric",
    "unique_scenario_note",
)
REVIEW_FIELDS = (
    "id",
    "technical_correct",
    "instruction_clear",
    "input_sufficient",
    "reference_correct",
    "rubric_quality",
    "leakage_risk",
    "nearest_existing_topic",
    "issue_summary",
    "recommended_revision",
    "confidence",
)
NORMALIZED_REVIEW_FIELDS = (*REVIEW_FIELDS, "reviewer_type", "metadata_normalized", "normalized_fields")
EXTERNAL_REVIEWER_TYPES = {
    "judge1": "independent_external_technical_judge_1",
    "judge2": "independent_external_technical_judge_2",
}
EXPECTED_EXTERNAL_MODELS = {
    "judge1": "deepseek-v4-flash",
    "judge2": "deepseek-v4-pro",
}
CODEX_REVIEWER_TYPE = "codex_model_assisted_blind_adjudicator"
FINAL_FIELDS = (
    "id",
    "final_technical_status",
    "final_reference_status",
    "final_rubric_status",
    "final_leakage_risk",
    "reviewer_count",
    "resolution_method",
    "still_uncertain",
    "revision_required",
    "revision_summary",
)
REPORT_DIR = ROOT / "reports/v2_1/holdout_v3_multi_model"
DEFAULT_DRAFT = ROOT / "data/evaluation/engineering_eval_holdout_v3_draft.json"
DEFAULT_TRAIN = ROOT / "data/engineering_train.json"
DEFAULT_V2 = (
    ROOT / "data/evaluation/engineering_eval_coverage_v2.json",
    ROOT / "data/evaluation/engineering_eval_holdout_v2.json",
)
DEFAULT_CONFIG = ROOT / "configs/evaluation/holdout_v3_judges.example.json"


SYSTEM_PROMPT = """You are an independent external technical reviewer of a held-out engineering evaluation item. Review the item itself, not any model answer. Treat the reference as a candidate answer, not unquestionable truth. Check ambiguity, evidence boundaries, atomic rubric concepts, false exclusions, genuinely insufficient information, executable structured formats, invented registers/thresholds/APIs/parameters, and semantic leakage from the supplied nearest-topic summaries. Return exactly one complete JSON object with the requested fields and no Markdown or prose outside JSON. If no change is needed, use an empty string for recommended_revision."""

PROMPT_TEMPLATE = """Independently review this item. No other reviewer's result, rationale, confidence, or recommendation is present in this input.

ITEM
{item}

Return strict JSON with exactly these fields and choose one value from every enum:
{schema}

technical_correct: pass|revise|uncertain
instruction_clear: pass|revise
input_sufficient: yes|no|intentionally_insufficient
reference_correct: pass|revise|uncertain
rubric_quality: pass|too_strict|too_loose|incomplete
leakage_risk: low|medium|high
confidence: low|medium|high

nearest_existing_topic, issue_summary, and recommended_revision must be strings. Use recommended_revision only for a concrete proposed change to the question or reference; otherwise return an empty string."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json_array(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise ValueError(f"{path}: expected a JSON array of objects")
    return value


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def verify_draft_hash(path: Path = DEFAULT_DRAFT) -> None:
    actual = sha256_file(path)
    if actual != EXPECTED_DRAFT_SHA256:
        raise ValueError(f"draft hash mismatch: expected {EXPECTED_DRAFT_SHA256}, got {actual}")


def preflight(
    draft_path: Path = DEFAULT_DRAFT,
    train_path: Path = DEFAULT_TRAIN,
    v2_paths: Iterable[Path] = DEFAULT_V2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    verify_draft_hash(draft_path)
    draft = load_json_array(draft_path)
    train = load_json_array(train_path)
    v2 = [row for path in v2_paths for row in load_json_array(path)]
    audit = validate_holdout_v3(draft, train, v2)
    if audit["status"] != "pass":
        raise ValueError("draft validation failed: " + "; ".join(audit["errors"]))
    exact = {
        "sample_count": len(draft),
        "domain_distribution": dict(sorted(Counter(row["domain"] for row in draft).items())),
        "non_empty_input_count": sum(bool(row.get("input", "").strip()) for row in draft),
        "log_config_count": sum(
            row["task_type"] in {"log_analysis", "command_config_explanation"} for row in draft
        ),
        "insufficient_count": sum(row["task_type"] == "insufficient_information" for row in draft),
        "structured_count": sum(row["task_type"] == "structured_output" for row in draft),
        "leakage": dict(
            sorted(Counter(row["leakage_review"]["risk"] for row in draft).items())
        ),
        "draft_status_count": sum(row.get("status") == "draft_for_review" for row in draft),
    }
    expected = {
        "sample_count": 24,
        "domain_distribution": EXPECTED_DOMAINS,
        "non_empty_input_count": 24,
        "log_config_count": 10,
        "insufficient_count": 4,
        "structured_count": 4,
        "leakage": {"low": 18, "medium": 6},
        "draft_status_count": 24,
    }
    if exact != expected:
        raise ValueError(f"draft exact-structure gate failed: {exact}")
    return draft, train, v2


def _training_summary(label: str, train: list[dict[str, Any]]) -> dict[str, str]:
    prefix, _, summary = label.partition(" ")
    if not prefix.startswith("T") or not prefix[1:].isdigit():
        raise ValueError(f"invalid training-neighbor label: {label}")
    index = int(prefix[1:]) - 1
    if not 0 <= index < len(train) or train[index].get("instruction") != summary:
        raise ValueError(f"training-neighbor label does not match immutable V1 data: {label}")
    return {"source": "training_v1", "id": prefix, "instruction_summary": summary}


def build_review_inputs(
    draft: list[dict[str, Any]], train: list[dict[str, Any]], v2: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    v2_by_id = {row["id"]: row for row in v2}
    rows: list[dict[str, Any]] = []
    for record in draft:
        leakage = record["leakage_review"]
        summaries = [_training_summary(label, train) for label in leakage["nearest_train_items"]]
        for sample_id in leakage["nearest_v2_items"]:
            if sample_id not in v2_by_id:
                raise ValueError(f"unknown V2 neighbor: {sample_id}")
            summaries.append(
                {
                    "source": "v2_evaluation",
                    "id": sample_id,
                    "instruction_summary": v2_by_id[sample_id]["instruction"],
                }
            )
        row = {field: record[field] for field in INPUT_FIELDS if field != "nearest_existing_summaries"}
        row["nearest_existing_summaries"] = summaries
        if tuple(row) != INPUT_FIELDS:
            raise ValueError("technical review input field order/schema mismatch")
        rows.append(row)
    return rows


def write_independent_inputs(rows: list[dict[str, Any]], report_dir: Path = REPORT_DIR) -> None:
    first = report_dir / "judge1_input.jsonl"
    second = report_dir / "judge2_input.jsonl"
    write_jsonl_atomic(first, rows)
    write_jsonl_atomic(second, rows)
    if first.read_bytes() != second.read_bytes():
        raise ValueError("the two independent judges did not receive identical item inputs")


def review_schema_example() -> str:
    return json.dumps(
        {
            "id": "...",
            "technical_correct": "pass",
            "instruction_clear": "pass",
            "input_sufficient": "yes",
            "reference_correct": "pass",
            "rubric_quality": "pass",
            "leakage_risk": "low",
            "nearest_existing_topic": "...",
            "issue_summary": "",
            "recommended_revision": "",
            "confidence": "high",
        },
        ensure_ascii=False,
        indent=2,
    )


def build_review_prompt(row: dict[str, Any]) -> str:
    if tuple(row) != INPUT_FIELDS:
        raise ValueError("review prompt accepts only the frozen technical-review input fields")
    return PROMPT_TEMPLATE.format(
        item=json.dumps(row, ensure_ascii=False, indent=2), schema=review_schema_example()
    )


def validate_review_core(row: dict[str, Any], sample_id: str) -> None:
    if tuple(row) != REVIEW_FIELDS:
        raise ValueError("technical review output schema mismatch")
    if row["id"] != sample_id:
        raise ValueError("technical review id mismatch")
    enums = {
        "technical_correct": {"pass", "revise", "uncertain"},
        "instruction_clear": {"pass", "revise"},
        "input_sufficient": {"yes", "no", "intentionally_insufficient"},
        "reference_correct": {"pass", "revise", "uncertain"},
        "rubric_quality": {"pass", "too_strict", "too_loose", "incomplete"},
        "leakage_risk": {"low", "medium", "high"},
        "confidence": {"low", "medium", "high"},
    }
    for field, allowed in enums.items():
        if row[field] not in allowed:
            raise ValueError(f"invalid {field}: {row[field]}")
    for field in ("nearest_existing_topic", "issue_summary", "recommended_revision"):
        if not isinstance(row[field], str):
            raise ValueError(f"{field} must be a string")
    if not row["nearest_existing_topic"].strip():
        raise ValueError("nearest_existing_topic must not be empty")


def normalize_review(
    row: dict[str, Any], sample_id: str, reviewer_type: str
) -> dict[str, Any]:
    validate_review_core(row, sample_id)
    normalized = dict(row)
    normalized["reviewer_type"] = reviewer_type
    normalized["metadata_normalized"] = True
    normalized["normalized_fields"] = ["reviewer_type"]
    validate_review(normalized, sample_id, reviewer_type)
    return normalized


def validate_review(row: dict[str, Any], sample_id: str, reviewer_type: str) -> None:
    if tuple(row) != NORMALIZED_REVIEW_FIELDS:
        raise ValueError("normalized technical review output schema mismatch")
    validate_review_core({field: row[field] for field in REVIEW_FIELDS}, sample_id)
    if row["reviewer_type"] != reviewer_type:
        raise ValueError("reviewer_type does not match the fixed local role")
    if row["metadata_normalized"] is not True or row["normalized_fields"] != ["reviewer_type"]:
        raise ValueError("fixed reviewer metadata normalization audit is invalid")


def _safe_raw_record(
    sample_id: str,
    attempt: int,
    status: int | None,
    response: str,
    content: str | None,
    finish_reason: str | None,
    error: str | None,
    api_key: str,
) -> dict[str, Any]:
    def redact(value: str | None) -> str | None:
        return value.replace(api_key, "[REDACTED]") if value is not None and api_key else value

    return {
        "id": sample_id,
        "attempt": attempt,
        "http_status": status,
        "raw_response": redact(response),
        "raw_content": redact(content),
        "finish_reason": finish_reason,
        "error": redact(error),
    }


def _recover_reviews(
    raw_path: Path, scores_path: Path, expected_ids: set[str], reviewer_type: str
) -> set[str]:
    complete: dict[str, dict[str, Any]] = {}
    if scores_path.exists():
        for row in load_jsonl(scores_path):
            sample_id = row.get("id")
            if sample_id not in expected_ids or sample_id in complete:
                raise ValueError("review checkpoint has an unknown or duplicate id")
            validate_review(row, sample_id, reviewer_type)
            complete[sample_id] = row
    if raw_path.exists():
        for raw in load_jsonl(raw_path):
            sample_id = raw.get("id")
            if sample_id not in expected_ids:
                raise ValueError("raw review checkpoint has an unknown id")
            if sample_id in complete or raw.get("error"):
                continue
            try:
                content, finish_reason = extract_response_parts(raw["raw_response"])
                if finish_reason != "stop":
                    continue
                review = normalize_review(parse_score_content(content), sample_id, reviewer_type)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
            append_jsonl_fsync(scores_path, review)
            complete[sample_id] = review
    return set(complete)


def execute_technical_reviews(
    rows: list[dict[str, Any]],
    raw_path: Path,
    scores_path: Path,
    *,
    model: str,
    reviewer_type: str,
    base_url: str,
    api_key: str,
    temperature: int = 0,
    max_tokens: int = 3000,
    timeout_seconds: int = 120,
    max_retries: int = 3,
    transport=urllib_transport,
) -> dict[str, int]:
    if temperature != 0:
        raise ValueError("technical review requires temperature=0")
    if not model.strip() or not api_key:
        raise ValueError("external model ID and API key are required")
    if "qwen" in model.casefold():
        raise ValueError("technical reviewer must be independent of the evaluated Qwen model family")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("review input ids must be unique")
    expected_ids = set(ids)
    complete = _recover_reviews(raw_path, scores_path, expected_ids, reviewer_type)
    attempts = Counter(
        row["id"] for row in load_jsonl(raw_path)
    ) if raw_path.exists() else Counter()
    endpoint = endpoint_from_base_url(base_url)
    errors = 0
    for row in rows:
        sample_id = row["id"]
        if sample_id in complete:
            continue
        payload = json.dumps(
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_review_prompt(row)},
                ],
                "temperature": 0,
                "max_tokens": max_tokens,
                "stream": False,
                "response_format": {"type": "json_object"},
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        for retry in range(max_retries + 1):
            attempt = attempts[sample_id] + retry + 1
            status: int | None = None
            response = ""
            content: str | None = None
            finish_reason: str | None = None
            error: str | None = None
            try:
                status, response = transport(endpoint, api_key, payload, timeout_seconds)
                if not 200 <= status < 300:
                    raise ValueError(f"HTTP status {status}")
                if api_key in response:
                    raise ValueError("provider response echoed the API credential")
                content, finish_reason = extract_response_parts(response)
                if finish_reason != "stop":
                    raise ValueError(f"unsafe finish_reason={finish_reason}")
                review = normalize_review(parse_score_content(content), sample_id, reviewer_type)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                append_jsonl_fsync(
                    raw_path,
                    _safe_raw_record(
                        sample_id, attempt, status, response, content, finish_reason, error, api_key
                    ),
                )
                if retry == max_retries:
                    errors += 1
                    raise RuntimeError(f"technical reviewer failed for {sample_id}: {error}") from None
                continue
            append_jsonl_fsync(
                raw_path,
                _safe_raw_record(
                    sample_id, attempt, status, response, content, finish_reason, None, api_key
                ),
            )
            append_jsonl_fsync(scores_path, review)
            complete.add(sample_id)
            break
    return {"completed_count": len(complete), "api_error_count": errors}


def _concrete_revision(text: str) -> bool:
    normalized = text.strip().casefold().rstrip("。.")
    return normalized not in {"", "none", "n/a", "no change", "无需修改", "无需修订"}


def disagreement_reasons(first: dict[str, Any], second: dict[str, Any]) -> list[str]:
    reasons = [
        f"{field}_disagreement"
        for field in ("technical_correct", "reference_correct", "rubric_quality")
        if first[field] != second[field]
    ]
    levels = {"low": 0, "medium": 1, "high": 2}
    if abs(levels[first["leakage_risk"]] - levels[second["leakage_risk"]]) == 2:
        reasons.append("leakage_two_level_disagreement")
    if "high" in {first["leakage_risk"], second["leakage_risk"]}:
        reasons.append("high_leakage")
    if "uncertain" in {
        first["technical_correct"], second["technical_correct"],
        first["reference_correct"], second["reference_correct"],
    }:
        reasons.append("uncertain")
    if "revise" in {
        first["technical_correct"], second["technical_correct"],
        first["instruction_clear"], second["instruction_clear"],
        first["reference_correct"], second["reference_correct"],
    } or any(row["rubric_quality"] != "pass" for row in (first, second)):
        reasons.append("revise")
    if "low" in {first["confidence"], second["confidence"]}:
        reasons.append("low_confidence")
    if _concrete_revision(first["recommended_revision"]) or _concrete_revision(
        second["recommended_revision"]
    ):
        reasons.append("question_or_reference_revision_recommended")
    return reasons


def build_codex_adjudication_input(row: dict[str, Any]) -> dict[str, Any]:
    """Project a disagreement item without reviewer data, training neighbors, or provider metadata."""
    if tuple(row) != INPUT_FIELDS:
        raise ValueError("Codex adjudication projection requires a canonical external-review input")
    projected = {field: row[field] for field in CODEX_ADJUDICATION_INPUT_FIELDS}
    if tuple(projected) != CODEX_ADJUDICATION_INPUT_FIELDS:
        raise AssertionError("internal Codex adjudication input schema mismatch")
    return projected


def compare_reviews(
    judge1: list[dict[str, Any]],
    judge2: list[dict[str, Any]],
    inputs: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    for rows, reviewer_type in (
        (judge1, EXTERNAL_REVIEWER_TYPES["judge1"]),
        (judge2, EXTERNAL_REVIEWER_TYPES["judge2"]),
    ):
        if len(rows) != 24:
            raise ValueError("both independent technical reviewers must complete all 24 items")
        for row in rows:
            validate_review(row, row.get("id", ""), reviewer_type)
    first = {row["id"]: row for row in judge1}
    second = {row["id"]: row for row in judge2}
    source = {row["id"]: row for row in inputs}
    if set(first) != set(second) or set(first) != set(source):
        raise ValueError("reviewer/input ids differ")
    fields = ("technical_correct", "reference_correct", "rubric_quality", "leakage_risk")
    exact_count = sum(all(first[sid][field] == second[sid][field] for field in fields) for sid in source)
    field_rates = {
        field: sum(first[sid][field] == second[sid][field] for sid in source) / 24
        for field in fields
    }
    cases: list[dict[str, Any]] = []
    third_inputs: list[dict[str, Any]] = []
    for sample_id, input_row in source.items():
        reasons = disagreement_reasons(first[sample_id], second[sample_id])
        if reasons:
            cases.append({"id": sample_id, "reasons": reasons})
            third_inputs.append(build_codex_adjudication_input(input_row))
    summary = {
        "sample_count": 24,
        "exact_core_agreement_count": exact_count,
        "exact_core_agreement_rate": exact_count / 24,
        "field_agreement_rates": field_rates,
        "disagreement_sample_count": len(cases),
    }
    return summary, cases, third_inputs


def import_codex_adjudication(
    draft_rows: list[dict[str, Any]],
    adjudication_inputs: list[dict[str, Any]],
    output_path: Path,
) -> list[dict[str, Any]]:
    expected_ids = [row["id"] for row in adjudication_inputs]
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Codex adjudication input ids must be unique")
    by_id = {row.get("id"): row for row in draft_rows}
    if set(by_id) != set(expected_ids) or len(by_id) != len(draft_rows):
        raise ValueError("Codex must adjudicate every and only blinded disagreement item")
    normalized = [
        normalize_review(by_id[sample_id], sample_id, CODEX_REVIEWER_TYPE)
        for sample_id in expected_ids
    ]
    write_jsonl_atomic(output_path, normalized)
    return normalized


def _majority(values: list[str]) -> str | None:
    counts = Counter(values)
    value, count = counts.most_common(1)[0]
    return value if count >= 2 else None


def resolve_reviews(
    judge1: list[dict[str, Any]],
    judge2: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    codex_adjudication: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    first = {row["id"]: row for row in judge1}
    second = {row["id"]: row for row in judge2}
    case_ids = {row["id"] for row in cases}
    third = {row["id"]: row for row in codex_adjudication}
    if set(first) != set(second) or len(first) != 24:
        raise ValueError("resolution requires both complete 24-item reviews")
    if case_ids != set(third):
        raise ValueError("Codex must adjudicate every and only disagreement item")
    for sample_id, row in third.items():
        validate_review(row, sample_id, CODEX_REVIEWER_TYPE)
    output: list[dict[str, Any]] = []
    risk_level = {"low": 0, "medium": 1, "high": 2}
    for sample_id in first:
        reviewers = [first[sample_id], second[sample_id]]
        if sample_id in third:
            reviewers.append(third[sample_id])
        has_third = len(reviewers) == 3
        technical = _majority([row["technical_correct"] for row in reviewers]) if has_third else reviewers[0]["technical_correct"]
        reference = _majority([row["reference_correct"] for row in reviewers]) if has_third else reviewers[0]["reference_correct"]
        rubric_votes = ["pass" if row["rubric_quality"] == "pass" else "revise" for row in reviewers]
        rubric = _majority(rubric_votes) if has_third else rubric_votes[0]
        leakage_votes = [row["leakage_risk"] for row in reviewers]
        leakage = _majority(leakage_votes) if has_third else max(leakage_votes, key=risk_level.get)
        no_majority = any(value is None for value in (technical, reference, rubric, leakage))
        still_uncertain = no_majority
        if no_majority:
            technical = "uncertain"
        technical_final = {"pass": "approved", "revise": "revise", "uncertain": "uncertain"}[technical]
        reference_final = {
            "pass": "approved", "revise": "revise", "uncertain": "uncertain"
        }[reference or "uncertain"]
        rubric_final = "approved" if rubric == "pass" else "revise"
        revision_required = "revise" in {technical_final, reference_final, rubric_final}
        revisions = [row["recommended_revision"].strip() for row in reviewers if _concrete_revision(row["recommended_revision"])]
        row = {
            "id": sample_id,
            "final_technical_status": technical_final,
            "final_reference_status": reference_final,
            "final_rubric_status": rubric_final,
            "final_leakage_risk": leakage or "high",
            "reviewer_count": len(reviewers),
            "resolution_method": "two_external_plus_codex_majority" if has_third and not no_majority else (
                "two_external_plus_codex_no_acceptable_majority" if no_majority else "two_external_reviewer_agreement_or_conservative_leakage"
            ),
            "still_uncertain": still_uncertain,
            "revision_required": revision_required,
            "revision_summary": " | ".join(dict.fromkeys(revisions)),
        }
        if tuple(row) != FINAL_FIELDS:
            raise AssertionError("internal final-decision schema mismatch")
        output.append(row)
    return output


def assert_freezable(final_rows: list[dict[str, Any]]) -> None:
    if len(final_rows) != 24:
        raise ValueError("freeze requires exactly 24 decisions")
    errors: list[str] = []
    for row in final_rows:
        if row["final_technical_status"] != "approved":
            errors.append(f"{row['id']}: technical={row['final_technical_status']}")
        if row["final_reference_status"] != "approved":
            errors.append(f"{row['id']}: reference={row['final_reference_status']}")
        if row["final_rubric_status"] != "approved":
            errors.append(f"{row['id']}: rubric={row['final_rubric_status']}")
        if row["final_leakage_risk"] == "high":
            errors.append(f"{row['id']}: high leakage")
        if row["still_uncertain"]:
            errors.append(f"{row['id']}: still uncertain")
        if row["revision_required"]:
            errors.append(f"{row['id']}: candidate revision required")
    risks = Counter(row["final_leakage_risk"] for row in final_rows)
    if risks["medium"] > 8 or risks["low"] < 16 or risks["high"]:
        errors.append(f"leakage distribution does not pass: {dict(risks)}")
    if errors:
        raise ValueError("freeze gate failed: " + "; ".join(errors))


def _record_summary(record: dict[str, Any]) -> str:
    concepts = [value.get("name", "") for value in record.get("rubric", {}).get("required_concepts", [])]
    return json.dumps(
        {
            "instruction": record.get("instruction", ""),
            "reference_answer": record.get("reference_answer", ""),
            "required_concepts": concepts,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def write_candidate_revision(
    draft_path: Path,
    final_rows: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    output_path: Path,
    log_path: Path,
) -> None:
    """Write a separate reviewed draft; the immutable source draft is never overwritten."""
    if output_path.resolve() == draft_path.resolve():
        raise ValueError("candidate revision must not overwrite the original draft")
    original_hash = sha256_file(draft_path)
    records = load_json_array(draft_path)
    by_id = {row["id"]: row for row in records}
    required_ids = {row["id"] for row in final_rows if row["revision_required"]}
    supplied = {row.get("id") for row in candidates}
    if supplied != required_ids:
        raise ValueError("candidate revisions must cover every and only revision-required item")
    allowed_changes = {
        "instruction", "input", "reference_answer", "rubric", "unique_scenario_note",
        "leakage_review", "technical_reference_review",
    }
    log_rows: list[dict[str, str]] = []
    for candidate in candidates:
        if set(candidate) != {"id", "updated_record", "reason", "reviewer_source"}:
            raise ValueError("candidate revision schema mismatch")
        sample_id = candidate["id"]
        old = by_id[sample_id]
        new = candidate["updated_record"]
        if not isinstance(new, dict) or new.get("id") != sample_id:
            raise ValueError("candidate revision must preserve id")
        if new.get("domain") != old["domain"]:
            raise ValueError("candidate revision must preserve domain quota")
        changed = {key for key in set(old) | set(new) if old.get(key) != new.get(key)}
        if not changed or not changed <= allowed_changes:
            raise ValueError(f"candidate revision changed forbidden fields: {sorted(changed - allowed_changes)}")
        by_id[sample_id] = new
        log_rows.append(
            {
                "id": sample_id,
                "changed_fields": ";".join(sorted(changed)),
                "old_summary": _record_summary(old),
                "new_summary": _record_summary(new),
                "reason": str(candidate["reason"]),
                "reviewer_source": str(candidate["reviewer_source"]),
            }
        )
    revised = [by_id[row["id"]] for row in records]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(revised, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("id", "changed_fields", "old_summary", "new_summary", "reason", "reviewer_source"),
        )
        writer.writeheader()
        writer.writerows(log_rows)
    if sha256_file(draft_path) != original_hash:
        raise RuntimeError("original draft changed while writing candidate revision")


def _artifact(path: Path) -> dict[str, Any]:
    return {"path": relative(path), "sha256": sha256_file(path), "size_bytes": path.stat().st_size}


def build_hash_registry(v3_path: Path) -> dict[str, Any]:
    baseline = json.loads((ROOT / "reports/v2_1/baseline_registry.json").read_text(encoding="utf-8"))
    paths = {
        "v2_coverage": ROOT / "data/evaluation/engineering_eval_coverage_v2.json",
        "v2_holdout": ROOT / "data/evaluation/engineering_eval_holdout_v2.json",
        "v3": v3_path,
        "v1_training": ROOT / "data/engineering_train.json",
        "baseline_adapter": ROOT / baseline["adapter_artifacts"]["weights"]["path"],
        "v2_final_evaluation_manifest": ROOT / baseline["v2_final_evaluation"]["manifest_path"],
    }
    return {
        "schema_version": "v2_1_1a",
        "status": "locked_before_v2_1_training_data_generation",
        "artifacts": {name: _artifact(path) for name, path in paths.items()},
        "verification_rule": "all artifact SHA-256 values must be recomputed before any training-data generation",
    }


def verify_hash_registry(registry: dict[str, Any]) -> None:
    for name, item in registry["artifacts"].items():
        path = ROOT / item["path"]
        if sha256_file(path) != item["sha256"] or path.stat().st_size != item["size_bytes"]:
            raise ValueError(f"hash registry mismatch: {name}")


def open_generation_gate(experiments_path: Path, manifest: dict[str, Any], registry: dict[str, Any]) -> None:
    if manifest["status"] != "frozen_before_v2_1_training_data_generation":
        raise ValueError("V3 manifest is not frozen")
    if manifest["leakage_distribution"].get("high", 0) or manifest["still_uncertain_count"]:
        raise ValueError("V3 manifest does not satisfy leakage/uncertainty gates")
    verify_hash_registry(registry)
    text = experiments_path.read_text(encoding="utf-8")
    closed = "training_data_generation_gate: closed_pending_v3_multi_model_review_and_freeze"
    opened = "training_data_generation_gate: open_for_pilot_generation"
    if text.count(closed) != 1 or opened in text:
        raise ValueError("experiment registry training-data gate is missing or already open")
    required_closed_training_gates = (
        "E1_training_gate: closed_pending_dataset_freeze",
        "E2_training_gate: closed_pending_E1_readiness_and_dataset_freeze",
    )
    if any(text.count(value) != 1 for value in required_closed_training_gates):
        raise ValueError("E1/E2 training gates are not explicitly closed")
    experiments_path.write_text(text.replace(closed, opened), encoding="utf-8")


def freeze(
    source_records: list[dict[str, Any]],
    final_rows: list[dict[str, Any]],
    comparison: dict[str, Any],
    model_ids: dict[str, str],
    *,
    frozen_at: str | None = None,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    assert_freezable(final_rows)
    third_count = sum(row["reviewer_count"] == 3 for row in final_rows)
    required_roles = {"judge1", "judge2"}
    if set(model_ids) != required_roles:
        raise ValueError(f"freeze model IDs must cover exactly the used reviewer roles: {sorted(required_roles)}")
    if model_ids != EXPECTED_EXTERNAL_MODELS:
        raise ValueError(f"external reviewer model IDs must match the frozen protocol: {EXPECTED_EXTERNAL_MODELS}")
    if len(set(value.casefold() for value in model_ids.values())) != len(required_roles):
        raise ValueError("every used technical reviewer must have a distinct external model ID")
    final_path = ROOT / "data/evaluation/engineering_eval_holdout_v3.json"
    records = json.loads(json.dumps(source_records, ensure_ascii=False))
    for row in records:
        row["status"] = "frozen"
    final_path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    risks = dict(sorted(Counter(row["final_leakage_risk"] for row in final_rows).items()))
    now = frozen_at or datetime.now(timezone.utc).isoformat()
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unavailable"
    manifest = {
        "schema_version": "v2_1_1a",
        "status": "frozen_before_v2_1_training_data_generation",
        "sample_count": 24,
        "domain_distribution": EXPECTED_DOMAINS,
        "v3_sha256": sha256_file(final_path),
        "draft_sha256": sha256_file(DEFAULT_DRAFT),
        "training_v1_sha256": sha256_file(DEFAULT_TRAIN),
        "v2_sha256": {relative(path): sha256_file(path) for path in DEFAULT_V2},
        "review_model_ids": model_ids,
        "adjudicator_reviewer_type": CODEX_REVIEWER_TYPE if third_count else None,
        "reviewer_exact_core_agreement_rate": comparison["exact_core_agreement_rate"],
        "disagreement_count": comparison["disagreement_sample_count"],
        "third_reviewer_count": third_count,
        "still_uncertain_count": 0,
        "leakage_distribution": risks,
        "frozen_at": now,
        "git_commit": commit,
        "evaluation_policy": "V3 is opened only after E1/E2 checkpoint selection and is never used for checkpoint selection",
        "manual_review_performed": False,
        "review_method": "two_deepseek_independent_reviews_with_codex_model_assisted_blind_adjudication",
    }
    manifest_path = ROOT / "data/evaluation/engineering_eval_holdout_v3_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    registry = build_hash_registry(final_path)
    registry_path = ROOT / "reports/v2_1/evaluation_hash_registry.json"
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return final_path, manifest, registry


def write_freeze_report(manifest: dict[str, Any], path: Path) -> None:
    text = f"""# V2.1.1a Holdout V3 冻结报告

## 结论

Holdout V3 已在新版训练数据生成前冻结，共 {manifest['sample_count']} 条，SHA-256 为 `{manifest['v3_sha256']}`。第一、第二独立技术审核分别使用 `deepseek-v4-flash` 与 `deepseek-v4-pro`；分歧样本由 Codex 以 `codex_model_assisted_blind_adjudicator` 身份执行模型辅助盲态复裁。本阶段是模型辅助技术审查，不是人工审核或人工认证；`manual_review_performed=false`。

两个 DeepSeek 裁判与 Codex 可能共享训练来源、知识盲点或系统性偏差。该流程仅用于本项目内部评测数据冻结，不属于行业级、合规级或安全级认证。

## 不可逆边界

- 后续训练结果不得反向修改当前 V3。
- 如发现明确技术错误，必须建立 V3.1 并留下版本与哈希记录，不能静默修改 V3。
- V3 不能用于 checkpoint 选择。
- V3 只能在 E1/E2 checkpoint 已选定后开启评测。
- 本次 review method 为 `two_deepseek_independent_reviews_with_codex_model_assisted_blind_adjudication`，未执行人工审核。

## 审查与泄漏门禁

- 两个独立裁判核心字段完全一致率：{manifest['reviewer_exact_core_agreement_rate']:.6f}
- 分歧/触发复裁样本：{manifest['disagreement_count']}
- Codex 模型辅助盲态复裁样本：{manifest['third_reviewer_count']}
- still uncertain：{manifest['still_uncertain_count']}
- leakage low/medium/high：{manifest['leakage_distribution'].get('low', 0)}/{manifest['leakage_distribution'].get('medium', 0)}/{manifest['leakage_distribution'].get('high', 0)}
"""
    path.write_text(text, encoding="utf-8")


def _load_runtime(config_path: Path, role: str) -> tuple[dict[str, Any], dict[str, str]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    names = {
        "base_url": config["base_url_env"],
        "api_key": config["api_key_env"],
        "model": config[f"{role}_model_env"],
    }
    values = {key: os.environ.get(name, "") for key, name in names.items()}
    missing = [names[key] for key, value in values.items() if not value]
    if missing:
        raise ValueError("missing environment variables: " + ", ".join(missing))
    return config, values


def prepare_command() -> None:
    draft, train, v2 = preflight()
    rows = build_review_inputs(draft, train, v2)
    write_independent_inputs(rows)
    print(f"holdout_v3_review_prepared samples={len(rows)} draft_sha256={EXPECTED_DRAFT_SHA256}")


def run_command(role: str, config_path: Path) -> None:
    if role not in {"judge1", "judge2"}:
        raise ValueError("external role must be judge1 or judge2")
    input_path = REPORT_DIR / f"{role}_input.jsonl"
    if not input_path.is_file():
        raise ValueError(f"missing prepared input: {input_path}")
    rows = load_jsonl(input_path)
    config, runtime = _load_runtime(config_path, role)
    if runtime["model"] != EXPECTED_EXTERNAL_MODELS[role]:
        raise ValueError(
            f"{role} model must be {EXPECTED_EXTERNAL_MODELS[role]}, got {runtime['model']}"
        )
    prior_models = []
    for prior in ("judge1", "judge2"):
        path = REPORT_DIR / f"{prior}_run_metadata.json"
        if path.is_file() and prior != role:
            prior_models.append(json.loads(path.read_text(encoding="utf-8"))["model_id"])
    if runtime["model"].casefold() in {value.casefold() for value in prior_models}:
        raise ValueError("every technical reviewer must use a different model ID")
    result = execute_technical_reviews(
        rows,
        REPORT_DIR / f"{role}_raw.jsonl",
        REPORT_DIR / f"{role}_scores.jsonl",
        model=runtime["model"],
        reviewer_type=EXTERNAL_REVIEWER_TYPES[role],
        base_url=runtime["base_url"],
        api_key=runtime["api_key"],
        temperature=config["temperature"],
        max_tokens=config["max_tokens"],
        timeout_seconds=config["timeout_seconds"],
        max_retries=config["max_retries"],
    )
    metadata = {
        "schema_version": "v2_1_1a",
        "status": "complete" if result["completed_count"] == len(rows) else "incomplete",
        "role": role,
        "model_id": runtime["model"],
        "sample_count": len(rows),
        **result,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    (REPORT_DIR / f"{role}_run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if metadata["status"] != "complete":
        raise ValueError(f"{role} did not complete its full assigned input")
    print(f"{role}_status=complete samples={len(rows)} model_id={runtime['model']}")


def compare_command() -> None:
    inputs = load_jsonl(REPORT_DIR / "judge1_input.jsonl")
    if (REPORT_DIR / "judge1_input.jsonl").read_bytes() != (REPORT_DIR / "judge2_input.jsonl").read_bytes():
        raise ValueError("independent reviewer inputs differ")
    summary, cases, codex_inputs = compare_reviews(
        load_jsonl(REPORT_DIR / "judge1_scores.jsonl"),
        load_jsonl(REPORT_DIR / "judge2_scores.jsonl"),
        inputs,
    )
    (REPORT_DIR / "judge_comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (REPORT_DIR / "disagreement_cases.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_jsonl_atomic(REPORT_DIR / "codex_adjudication_input.jsonl", codex_inputs)
    print(
        f"agreement={summary['exact_core_agreement_rate']:.6f} "
        f"codex_adjudication_samples={len(codex_inputs)}"
    )


def import_codex_command(input_path: Path) -> None:
    output = import_codex_adjudication(
        load_jsonl(input_path),
        load_jsonl(REPORT_DIR / "codex_adjudication_input.jsonl"),
        REPORT_DIR / "codex_adjudicator_scores.jsonl",
    )
    metadata = {
        "schema_version": "v2_1_1a",
        "status": "complete",
        "reviewer_type": CODEX_REVIEWER_TYPE,
        "sample_count": len(output),
        "review_method": "model_assisted_blind_adjudication",
        "manual_review_performed": False,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    (REPORT_DIR / "codex_adjudicator_run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"codex_adjudication_status=complete samples={len(output)}")


def resolve_command() -> None:
    cases = json.loads((REPORT_DIR / "disagreement_cases.json").read_text(encoding="utf-8"))
    codex_path = REPORT_DIR / "codex_adjudicator_scores.jsonl"
    codex = load_jsonl(codex_path) if codex_path.exists() else []
    final = resolve_reviews(
        load_jsonl(REPORT_DIR / "judge1_scores.jsonl"),
        load_jsonl(REPORT_DIR / "judge2_scores.jsonl"),
        cases,
        codex,
    )
    (REPORT_DIR / "final_decisions.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    counts = Counter(
        status
        for row in final
        for status in (
            row["final_technical_status"], row["final_reference_status"], row["final_rubric_status"]
        )
    )
    print(
        f"decisions=24 revise={counts['revise']} uncertain={counts['uncertain']} "
        f"high_leakage={sum(row['final_leakage_risk'] == 'high' for row in final)}"
    )


def freeze_command() -> None:
    final_path = ROOT / "data/evaluation/engineering_eval_holdout_v3.json"
    manifest_path = ROOT / "data/evaluation/engineering_eval_holdout_v3_manifest.json"
    if final_path.exists() or manifest_path.exists():
        raise ValueError("formal V3 already exists; create V3.1 instead of silently overwriting it")
    final_rows = json.loads((REPORT_DIR / "final_decisions.json").read_text(encoding="utf-8"))
    comparison = json.loads((REPORT_DIR / "judge_comparison.json").read_text(encoding="utf-8"))
    used_roles = {"judge1", "judge2"}
    model_ids: dict[str, str] = {}
    for role in sorted(used_roles):
        metadata_path = REPORT_DIR / f"{role}_run_metadata.json"
        if not metadata_path.is_file():
            raise ValueError(f"missing {role} run metadata")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("status") != "complete":
            raise ValueError(f"{role} metadata is not complete")
        model_ids[role] = metadata["model_id"]
    source, _, _ = preflight()
    _, manifest, registry = freeze(source, final_rows, comparison, model_ids)
    report_path = ROOT / "docs/v2_1_1a_holdout_v3_freeze_report.md"
    write_freeze_report(manifest, report_path)
    open_generation_gate(ROOT / "configs/experiments/v2_1_experiments.yaml", manifest, registry)
    print(
        f"holdout_v3_status=frozen sha256={manifest['v3_sha256']} "
        "training_data_generation_gate=open_for_pilot_generation E1_E2_training_gates=closed"
    )


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare")
    run = subparsers.add_parser("run")
    run.add_argument("role", choices=("judge1", "judge2"))
    run.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    subparsers.add_parser("compare")
    import_codex = subparsers.add_parser("import-codex")
    import_codex.add_argument(
        "--input", type=Path, default=REPORT_DIR / "codex_adjudication_draft.jsonl"
    )
    subparsers.add_parser("resolve")
    subparsers.add_parser("freeze")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "prepare":
            prepare_command()
        elif args.command == "run":
            run_command(args.role, args.config)
        elif args.command == "compare":
            compare_command()
        elif args.command == "import-codex":
            import_codex_command(args.input)
        elif args.command == "resolve":
            resolve_command()
        elif args.command == "freeze":
            freeze_command()
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"[FAIL] Holdout V3 technical review: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
