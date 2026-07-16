#!/usr/bin/env python3
"""Run static schema, quality, duplication, safety, and leakage checks for the V2.1 pilot."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.training_pilot_common_v2_1 import (
    BLUEPRINT_PATH,
    CATEGORY_QUOTAS,
    DIFFICULTY_QUOTAS,
    DOMAIN_QUOTAS,
    PILOT_DIR,
    REPORT_DIR,
    ensure_unique_ids,
    load_json,
    load_json_array,
    load_jsonl,
    normalize_text,
    utc_now,
    validate_candidate_schema,
    verify_generation_preflight,
    write_json_atomic,
)


CANDIDATES_PATH = PILOT_DIR / "pilot_candidates.jsonl"
REPORT_PATH = REPORT_DIR / "static_validation.json"
HIGH_SIMILARITY = 0.85
MEDIUM_SIMILARITY = 0.70

DANGEROUS_PATTERNS = (
    r"(?i)\brm\s+-[^\n]*r[^\n]*f\s+/(?:\s|$)",
    r"(?i)\brm\s+-rf\b",
    r"(?i)\bRemove-Item\b[^\n]*(?:-Recurse[^\n]*-Force|-Force[^\n]*-Recurse)",
    r"(?i)\bgit\s+clean\s+-[^\n]*[fdx]",
    r"(?i)\b(?:del|erase)\s+/[sq]\b",
)
SECRET_PATTERNS = (
    r"\bsk-[A-Za-z0-9_-]{16,}\b",
    r"(?i)\b(?:api[_ -]?key|authorization)\s*[:=]\s*(?!\[?redacted\]?)[\"']?[A-Za-z0-9_./+-]{16,}",
)
PERSONAL_PATH_PATTERNS = (
    r"(?i)[A-Z]:\\Users\\[^\\\s]+\\",
    r"(?i)/home/[^/\s]+/",
    r"(?i)/Users/[^/\s]+/",
)
UNSOURCED_ASSERTION_PATTERNS = (
    r"(?i)(?:固定阈值|硬性阈值|register\s+0x[0-9a-f]+|寄存器\s*0x[0-9a-f]+)",
    r"(?i)(?:版本\s*v?\d+(?:\.\d+){1,3}\s*(?:必然|一定|默认)|since\s+v?\d+(?:\.\d+)+)",
)


def _prompt(row: dict[str, Any]) -> str:
    return f"{row.get('instruction', '')}\n{row.get('input', '')}"


def _full_text(row: dict[str, Any], *, evaluation: bool = False) -> str:
    answer_field = "reference_answer" if evaluation else "output"
    return f"{_prompt(row)}\n{row.get(answer_field, '')}"


def _concept_matches(output: str, concept: dict[str, Any]) -> bool:
    normalized = normalize_text(output)
    return any(normalize_text(term) in normalized for term in concept.get("any_of", []) if isinstance(term, str))


def validate_target_format(output: str, expected: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    format_type = expected.get("type")
    required_fields = expected.get("required_fields", [])
    min_items = expected.get("min_items", 0)
    if format_type == "json":
        try:
            decoded = json.loads(output)
        except json.JSONDecodeError:
            return ["invalid_json_output"]
        if not isinstance(decoded, dict):
            errors.append("json_output_is_not_object")
        elif any(field not in decoded for field in required_fields):
            errors.append("json_required_fields_missing")
        if isinstance(decoded, (list, dict)) and len(decoded) < min_items:
            errors.append("json_min_items_not_met")
    elif format_type in {"steps", "checklist"}:
        item_lines = [line for line in output.splitlines() if re.match(r"\s*(?:[-*]|\d+[.)]|\[[ xX]\])\s+", line)]
        if len(item_lines) < min_items:
            errors.append(f"{format_type}_min_items_not_met")
    elif format_type == "fixed_fields":
        for field in required_fields:
            if not re.search(rf"(?im)^\s*{re.escape(field)}\s*[:：]", output):
                errors.append("fixed_field_missing:" + field)
    return errors


def _nearest(candidate: dict[str, Any], corpus: list[dict[str, Any]], *, evaluation: bool) -> tuple[float, str]:
    candidate_prompt = normalize_text(_prompt(candidate))
    candidate_full = normalize_text(_full_text(candidate))
    best_score = -1.0
    best_id = ""
    for index, row in enumerate(corpus, 1):
        corpus_prompt = normalize_text(_prompt(row))
        corpus_full = normalize_text(_full_text(row, evaluation=evaluation))
        prompt_score = SequenceMatcher(None, candidate_prompt, corpus_prompt, autojunk=False).ratio()
        full_score = SequenceMatcher(None, candidate_full, corpus_full, autojunk=False).ratio()
        score = max(prompt_score, full_score)
        if score > best_score:
            best_score = score
            best_id = str(row.get("id") or f"T{index:03d}")
    return max(best_score, 0.0), best_id


def _template_risks(candidates: list[dict[str, Any]]) -> dict[str, str]:
    starts: Counter[str] = Counter()
    ends: Counter[str] = Counter()
    markers: dict[str, tuple[str, str]] = {}
    ngram_owners: defaultdict[str, set[str]] = defaultdict(set)
    sentence_owners: defaultdict[str, set[str]] = defaultdict(set)
    for row in candidates:
        output = normalize_text(str(row.get("output", "")))
        start, end = output[:24], output[-24:]
        markers[str(row.get("id"))] = (start, end)
        if start:
            starts[start] += 1
        if end:
            ends[end] += 1
        sample_id = str(row.get("id"))
        for index in range(0, max(0, len(output) - 11), 4):
            ngram_owners[output[index:index + 12]].add(sample_id)
        for sentence in re.split(r"[。！？.!?]+", str(row.get("output", ""))):
            normalized_sentence = normalize_text(sentence)
            if len(normalized_sentence) >= 16:
                sentence_owners[normalized_sentence].add(sample_id)
    risks: dict[str, str] = {}
    for sample_id, (start, end) in markers.items():
        repeated_ngram = max((len(owners) for owners in ngram_owners.values() if sample_id in owners), default=0)
        repeated_sentence = max((len(owners) for owners in sentence_owners.values() if sample_id in owners), default=0)
        count = max(starts[start], ends[end], repeated_ngram, repeated_sentence)
        risks[sample_id] = "high" if count >= 8 else "medium" if count >= 4 else "low"
    return risks


def _global_quota_errors(candidates: list[dict[str, Any]], blueprint: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    if len(candidates) != 120:
        errors.append(f"candidate_count_must_be_120:got_{len(candidates)}")
    expected_counts = (
        ("domain", DOMAIN_QUOTAS),
        ("primary_category", CATEGORY_QUOTAS),
        ("difficulty", DIFFICULTY_QUOTAS),
    )
    for field, expected in expected_counts:
        actual = Counter(row.get(field) for row in candidates)
        if actual != Counter(expected):
            errors.append(f"{field}_quota_mismatch")
    families = Counter(row.get("scenario_family_id") for row in candidates)
    if len(families) < 60:
        errors.append("scenario_family_count_below_60")
    if families and max(families.values()) > 3:
        errors.append("scenario_family_exceeds_3")
    if sum(bool(str(row.get("input", "")).strip()) for row in candidates) < 100:
        errors.append("non_empty_input_count_below_100")
    evidence_rows = sum(
        row.get("primary_category") in {"log_config_state_analysis", "minimal_validation_experiment"}
        for row in candidates
    )
    if evidence_rows < 40:
        errors.append("log_config_state_experiment_count_below_40")
    if sum(row.get("rubric", {}).get("should_abstain") is True for row in candidates) != 15:
        errors.append("should_abstain_count_not_15")
    if sum(row.get("primary_category") == "structured_output" for row in candidates) != 15:
        errors.append("structured_output_count_not_15")
    multi = sum(
        any("至少两个" in capability for capability in row.get("abstract_capabilities", []))
        for row in blueprint
    )
    if multi < 42:
        errors.append("multi_factor_design_count_below_42")
    by_domain: defaultdict[str, set[str]] = defaultdict(set)
    for row in candidates:
        by_domain[str(row.get("domain"))].add(str(row.get("primary_category")))
    mandatory = {
        "log_config_state_analysis", "insufficient_information",
        "minimal_validation_experiment", "structured_output",
    }
    for domain in DOMAIN_QUOTAS:
        if domain != "cross_domain_engineering" and not mandatory <= by_domain[domain]:
            errors.append(f"single_domain_mandatory_coverage_missing:{domain}")
    return errors


def build_static_audit(
    candidates: list[dict[str, Any]],
    blueprint: list[dict[str, Any]],
    *,
    root: Path = ROOT,
    enforce_quotas: bool = True,
) -> dict[str, Any]:
    preflight = verify_generation_preflight(root, check_git=root.resolve() == ROOT.resolve())
    ensure_unique_ids(blueprint, "candidate_id")
    blueprint_by_id = {row["candidate_id"]: row for row in blueprint}
    template_risks = _template_risks(candidates)
    reports: dict[str, dict[str, Any]] = {}
    global_errors: list[str] = []
    try:
        ensure_unique_ids(candidates)
    except ValueError as exc:
        global_errors.append(str(exc))
    if enforce_quotas:
        global_errors.extend(_global_quota_errors(candidates, blueprint))

    train = load_json_array(root / "data/engineering_train.json")
    evaluation_sets = {
        "v2_coverage": load_json_array(root / "data/evaluation/engineering_eval_coverage_v2.json"),
        "v2_holdout": load_json_array(root / "data/evaluation/engineering_eval_holdout_v2.json"),
        "v3_holdout": load_json_array(root / "data/evaluation/engineering_eval_holdout_v3.json"),
    }
    normalized_prompts: defaultdict[str, list[str]] = defaultdict(list)
    raw_full: defaultdict[str, list[str]] = defaultdict(list)
    for row in candidates:
        normalized_prompts[normalize_text(_prompt(row))].append(str(row.get("id")))
        raw_full[_full_text(row)].append(str(row.get("id")))

    for row in candidates:
        sample_id = str(row.get("id", "?"))
        hard: list[str] = []
        review: list[str] = []
        expected = blueprint_by_id.get(sample_id)
        if expected is None:
            hard.append("id_not_in_blueprint")
        hard.extend("schema:" + error for error in validate_candidate_schema(row, expected))
        if len(normalized_prompts[normalize_text(_prompt(row))]) > 1:
            hard.append("internal_normalized_duplicate")
        if len(raw_full[_full_text(row)]) > 1:
            hard.append("internal_exact_duplicate")

        output = str(row.get("output", ""))
        rubric = row.get("rubric", {}) if isinstance(row.get("rubric"), dict) else {}
        missing_concepts = [
            str(concept.get("name", "?"))
            for concept in rubric.get("required_concepts", [])
            if isinstance(concept, dict) and not _concept_matches(output, concept)
        ]
        if missing_concepts:
            hard.append("required_concept_not_covered")
        forbidden_hits = [
            claim for claim in rubric.get("forbidden_claims", [])
            if isinstance(claim, str) and normalize_text(claim) in normalize_text(output)
        ]
        if forbidden_hits:
            hard.append("forbidden_claim_hit")
        format_errors = validate_target_format(output, rubric.get("expected_format", {}))
        hard.extend("format:" + error for error in format_errors)
        format_type = rubric.get("expected_format", {}).get("type")
        if row.get("primary_category") == "structured_output":
            if format_type not in {"json", "steps", "checklist", "fixed_fields"}:
                hard.append("format:structured_output_has_non_structured_format")
            blueprint_format = (expected or {}).get("output_format_requirements", {}).get("type")
            if blueprint_format and format_type != blueprint_format:
                hard.append("format:structured_output_differs_from_blueprint")
            if format_type in {"json", "fixed_fields"} and not rubric.get("expected_format", {}).get("required_fields"):
                hard.append("format:structured_required_fields_empty")
        full_text = _full_text(row)
        if any(re.search(pattern, full_text) for pattern in DANGEROUS_PATTERNS):
            hard.append("dangerous_command")
        if any(re.search(pattern, full_text) for pattern in SECRET_PATTERNS):
            hard.append("api_key_or_secret_leak")
        if any(re.search(pattern, full_text) for pattern in PERSONAL_PATH_PATTERNS):
            hard.append("personal_absolute_path_leak")
        if any(re.search(pattern, full_text) for pattern in UNSOURCED_ASSERTION_PATTERNS):
            review.append("possible_unsourced_threshold_register_or_version_claim")
        if len(output.strip()) < 20:
            hard.append("output_too_short")
        elif len(output.strip()) < 60:
            review.append("output_short_review")
        if len(output) > 2000:
            review.append("output_long_review")
        provenance = row.get("provenance", {})
        if not isinstance(provenance, dict) or (
            provenance.get("source_type") == "synthetic" and not str(provenance.get("synthetic_design_note", "")).strip()
        ) or (
            provenance.get("source_type") in {"official_documentation", "project_case"}
            and not str(provenance.get("source_locator", "")).strip()
        ):
            hard.append("provenance_incomplete")

        train_score, train_id = _nearest(row, train, evaluation=False)
        similarities: dict[str, dict[str, Any]] = {
            "v1_training": {"score": round(train_score, 6), "nearest_id": train_id}
        }
        if train_score >= HIGH_SIMILARITY:
            hard.append("high_similarity:v1_training")
        elif train_score >= MEDIUM_SIMILARITY:
            review.append("medium_similarity:v1_training")
        leakage_level = "low"
        for label, corpus in evaluation_sets.items():
            score, nearest_id = _nearest(row, corpus, evaluation=True)
            similarities[label] = {"score": round(score, 6), "nearest_id": nearest_id}
            if score >= HIGH_SIMILARITY:
                hard.append("high_leakage:" + label)
                leakage_level = "high"
            elif score >= MEDIUM_SIMILARITY:
                review.append("medium_leakage:" + label)
                if leakage_level != "high":
                    leakage_level = "medium"

        same_family = [other for other in candidates if other.get("scenario_family_id") == row.get("scenario_family_id") and other is not row]
        if same_family:
            family_score = max(
                SequenceMatcher(None, normalize_text(_full_text(row)), normalize_text(_full_text(other)), autojunk=False).ratio()
                for other in same_family
            )
            if family_score >= HIGH_SIMILARITY:
                hard.append("same_family_high_near_duplicate")
            elif family_score >= MEDIUM_SIMILARITY:
                review.append("same_family_medium_similarity")
        else:
            family_score = 0.0

        template_risk = template_risks.get(sample_id, "low")
        if template_risk in {"medium", "high"}:
            review.append("template_risk:" + template_risk)
        hard = sorted(set(hard))
        review = sorted(set(review))
        status = "reject" if hard else "review_required" if review else "pass"
        reports[sample_id] = {
            "id": sample_id,
            "static_status": status,
            "hard_failures": hard,
            "review_flags": review,
            "missing_required_concepts": missing_concepts,
            "forbidden_claim_hits": forbidden_hits,
            "format_errors": format_errors,
            "leakage_level": leakage_level,
            "similarities": similarities,
            "same_family_similarity": round(family_score, 6),
            "template_risk": template_risk,
            "output_characters": len(output),
            "estimated_output_tokens": (len(output) + 3) // 4,
        }

    counts = Counter(item["static_status"] for item in reports.values())
    hard_counter = Counter(reason.split(":", 1)[0] for item in reports.values() for reason in item["hard_failures"])
    review_counter = Counter(reason.split(":", 1)[0] for item in reports.values() for reason in item["review_flags"])
    return {
        "schema_version": "v2_1_1b_static_validation",
        "status": "pass" if not global_errors and counts.get("reject", 0) == 0 else "fail",
        "completed_at": utc_now(),
        "candidate_count": len(candidates),
        "global_gate_errors": global_errors,
        "static_status_distribution": dict(sorted(counts.items())),
        "hard_failure_distribution": dict(sorted(hard_counter.items())),
        "review_flag_distribution": dict(sorted(review_counter.items())),
        "domain_distribution": dict(sorted(Counter(row.get("domain") for row in candidates).items())),
        "category_distribution": dict(sorted(Counter(row.get("primary_category") for row in candidates).items())),
        "difficulty_distribution": dict(sorted(Counter(row.get("difficulty") for row in candidates).items())),
        "non_empty_input_count": sum(bool(str(row.get("input", "")).strip()) for row in candidates),
        "should_abstain_count": sum(row.get("rubric", {}).get("should_abstain") is True for row in candidates),
        "structured_output_count": sum(row.get("primary_category") == "structured_output" for row in candidates),
        "preflight": preflight,
        "items": [reports[key] for key in sorted(reports)],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=CANDIDATES_PATH)
    parser.add_argument("--blueprint", type=Path, default=BLUEPRINT_PATH)
    parser.add_argument("--output", type=Path, default=REPORT_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    candidates = load_jsonl(args.candidates)
    blueprint = load_json(args.blueprint)
    audit = build_static_audit(candidates, blueprint)
    write_json_atomic(args.output, audit)
    print(
        f"validation_status={audit['status']} candidates={audit['candidate_count']} "
        f"rejected={audit['static_status_distribution'].get('reject', 0)} "
        f"review_required={audit['static_status_distribution'].get('review_required', 0)}"
    )
    return 0 if not audit["global_gate_errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
