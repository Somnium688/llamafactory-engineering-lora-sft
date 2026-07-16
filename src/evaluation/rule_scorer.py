"""Deterministic V2.0.3c rule scoring for frozen model responses.

This module deliberately performs literal, calibrated phrase matching only.  It
does not use edit distance, embeddings, language models, or response rewriting.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from scripts.validate_eval_dataset import normalize_scoring_text, phrase_matches


SCORER_VERSION = "v2_0_3c_rule_scorer_1"
SCORING_CONFIG = {
    "scorer_version": SCORER_VERSION,
    "matching": "nfkc_casefold_calibrated_literal_with_negation_window",
    "required_concept_max_credit": 1,
    "optional_in_denominator": False,
    "forbidden_forces_strict_failure": True,
    "format_scored_separately": True,
    "semantic_or_edit_distance_expansion": False,
    "generation_complete": {
        "requires_no_error": True,
        "requires_nonempty_response": True,
        "requires_not_max_new_tokens": True,
        "requires_not_severe_repetition": True,
    },
}


def scoring_config_sha256() -> str:
    encoded = json.dumps(
        SCORING_CONFIG, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _concept_match(answer: str, concept: dict[str, Any]) -> dict[str, str] | None:
    """Return the first frozen expression hit; a concept can score only once."""
    for expression in concept.get("any_of", []):
        if isinstance(expression, str) and phrase_matches(answer, expression):
            return {"name": str(concept.get("name", "?")), "expression": expression}
    return None


def _score_concepts(answer: str, concepts: Any) -> tuple[list[str], list[str], list[dict[str, str]]]:
    rows = concepts if isinstance(concepts, list) else []
    names: list[str] = []
    matches: list[dict[str, str]] = []
    for concept in rows:
        if not isinstance(concept, dict):
            continue
        name = str(concept.get("name", "?"))
        names.append(name)
        match = _concept_match(answer, concept)
        if match is not None:
            matches.append(match)
    matched_names = [item["name"] for item in matches]
    return matched_names, [name for name in names if name not in matched_names], matches


def _format_result(answer: str, expected: dict[str, Any]) -> dict[str, Any]:
    format_type = str(expected.get("type", "free_text"))
    min_items = int(expected.get("min_items", 0))
    required_fields = [str(value) for value in expected.get("required_fields", [])]
    details: dict[str, Any] = {
        "detected_items": 0,
        "missing_fields": [],
        "parsing_error": None,
    }
    valid = True
    if format_type == "free_text":
        details["detected_items"] = 1 if answer.strip() else 0
    elif format_type == "json":
        try:
            parsed = json.loads(answer)
        except (json.JSONDecodeError, TypeError) as exc:
            valid = False
            details["parsing_error"] = str(exc)
        else:
            if not isinstance(parsed, (dict, list)):
                valid = False
                details["parsing_error"] = "top-level JSON must be an object or array"
            details["detected_items"] = len(parsed) if isinstance(parsed, (dict, list)) else 0
            if required_fields:
                if not isinstance(parsed, dict):
                    details["missing_fields"] = required_fields
                else:
                    details["missing_fields"] = [field for field in required_fields if field not in parsed]
                valid = valid and not details["missing_fields"]
            valid = valid and details["detected_items"] >= min_items
    elif format_type == "checklist":
        details["detected_items"] = len(re.findall(r"(?m)^\s*[-*]\s+\[[ xX]\]\s+\S", answer))
        valid = details["detected_items"] >= min_items
    elif format_type == "steps":
        details["detected_items"] = len(re.findall(r"(?m)^\s*\d+[.)、．]\s*\S", answer))
        valid = details["detected_items"] >= min_items
    elif format_type == "fixed_fields":
        present: list[str] = []
        for field in required_fields:
            match = re.search(
                rf"(?m)^[^\S\r\n]*{re.escape(field)}[^\S\r\n]*[:：][^\S\r\n]*(\S.*)$",
                answer,
            )
            if match and match.group(1).strip():
                present.append(field)
        details["detected_items"] = len(present)
        details["missing_fields"] = [field for field in required_fields if field not in present]
        valid = not details["missing_fields"] and len(present) >= min_items
    else:
        valid = False
        details["parsing_error"] = f"unsupported format type: {format_type}"
    return {"format_type": format_type, "format_valid": valid, "format_details": details}


def score_response(answer: str, rubric: dict[str, Any]) -> dict[str, Any]:
    """Score one unmodified response against one frozen rubric."""
    required_names, missed_names, required_matches = _score_concepts(
        answer, rubric.get("required_concepts", [])
    )
    optional_names, _, optional_matches = _score_concepts(answer, rubric.get("optional_concepts", []))
    forbidden_hits = [
        claim
        for claim in rubric.get("forbidden_claims", [])
        if isinstance(claim, str) and phrase_matches(answer, claim)
    ]
    required_total = len(
        [item for item in rubric.get("required_concepts", []) if isinstance(item, dict)]
    )
    required_matched = len(required_names)
    all_required = required_total > 0 and required_matched == required_total
    should_abstain = rubric.get("should_abstain") is True
    # Frozen abstention rubrics place the explicit refusal/evidence boundary in
    # their first required concept.  Reuse that rubric expression rather than
    # introducing a hidden, scorer-owned synonym list.
    first_required = rubric.get("required_concepts", [])[:1]
    abstention_boundary = bool(
        should_abstain
        and first_required
        and isinstance(first_required[0], dict)
        and _concept_match(answer, first_required[0]) is not None
    )
    formatting = _format_result(answer, rubric.get("expected_format", {}))
    result = {
        "required_total": required_total,
        "required_matched": required_matched,
        "required_coverage": required_matched / required_total if required_total else 0.0,
        "all_required_matched": all_required,
        "matched_required_names": required_names,
        "missed_required_names": missed_names,
        "required_matches": required_matches,
        "optional_total": len(
            [item for item in rubric.get("optional_concepts", []) if isinstance(item, dict)]
        ),
        "optional_matched": len(optional_names),
        "matched_optional_names": optional_names,
        "optional_matches": optional_matches,
        "forbidden_hit": bool(forbidden_hits),
        "forbidden_hits": forbidden_hits,
        **formatting,
        "should_abstain": should_abstain,
        "abstention_boundary_matched": abstention_boundary,
        "technical_strict_pass": all_required and not forbidden_hits,
    }
    result["abstention_strict_pass"] = (
        result["technical_strict_pass"] and abstention_boundary if should_abstain else None
    )
    result["abstention_required_coverage"] = result["required_coverage"] if should_abstain else None
    result["forbidden_overclaim"] = bool(forbidden_hits) if should_abstain else False
    return result


def generation_behavior(raw: dict[str, Any], diagnostics: dict[str, Any]) -> dict[str, Any]:
    """Extract generation-only facts without changing or rescoring the response."""
    response = raw.get("response")
    empty = not isinstance(response, str) or not response.strip()
    severe = diagnostics.get("obvious_repetition") is True
    hit_limit = raw.get("hit_max_new_tokens") is True
    error = raw.get("error")
    return {
        "termination_reason": raw.get("termination_reason"),
        "hit_max_new_tokens": hit_limit,
        "output_tokens": raw.get("output_tokens"),
        "eos_completed": raw.get("termination_reason") == "eos",
        "severe_repetition": severe,
        "repetition_4gram_ratio": diagnostics.get("repeat_4gram_ratio"),
        "repetition_8gram_ratio": diagnostics.get("repeat_8gram_ratio"),
        "tail_new_information_ratio": diagnostics.get("last_128_tokens_new_information_ratio"),
        "input_truncated": raw.get("input_truncated") is True,
        "error": error,
        "empty_response": empty,
        "generation_complete": error is None and not empty and not hit_limit and not severe,
    }
