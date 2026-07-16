#!/usr/bin/env python3
"""Compare two blind judges descriptively and freeze the adjudication case list."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.multi_judge_common import (
    DIMENSION_LIMITS,
    JUDGE_INPUT_FIELDS,
    REPORT_DIR,
    ensure_unique_ids,
    load_jsonl,
    validate_score,
    write_jsonl_atomic,
)


DEFAULT_JUDGE1 = PROJECT_ROOT / "reports/v2_0_3/human_review/model_assisted_blind_review.json"
DEFAULT_JUDGE2 = REPORT_DIR / "judge2_scores.jsonl"
DEFAULT_INPUT = REPORT_DIR / "judge2_input.jsonl"
DEFAULT_DATASET = PROJECT_ROOT / "data/evaluation/engineering_eval_holdout_v2.json"
DEFAULT_COMPARISON = REPORT_DIR / "judge_comparison.json"
DEFAULT_DISAGREEMENTS = REPORT_DIR / "disagreement_cases.jsonl"


def cohen_kappa(left: list[str], right: list[str]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("kappa requires equal non-empty label sequences")
    labels = ("A", "B", "tie")
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    expected = sum(left.count(label) * right.count(label) for label in labels) / (len(left) ** 2)
    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return (observed - expected) / (1 - expected)


def normalize_judge1(row: dict[str, Any]) -> dict[str, Any]:
    value = dict(row)
    notes = value.pop("reviewer_notes")
    value["rationale_a"] = notes
    value["rationale_b"] = notes
    value["preference_reason"] = notes
    value["reviewer_type"] = "model_assisted_blind_judge"
    return value


def disagreement_reasons(judge1: dict[str, Any], judge2: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if judge1["preference"] != judge2["preference"]:
        reasons.append("preference_disagreement")
    if "low" in {judge1["confidence"], judge2["confidence"]}:
        reasons.append("low_confidence")
    for side in ("a", "b"):
        if abs(judge1[f"technical_correctness_{side}"] - judge2[f"technical_correctness_{side}"]) >= 2:
            reasons.append(f"technical_correctness_{side}_difference_at_least_2")
        if judge1[f"major_factual_error_{side}"] != judge2[f"major_factual_error_{side}"]:
            reasons.append(f"major_factual_error_{side}_disagreement")
    if (judge1["preference"] == "tie") != (judge2["preference"] == "tie"):
        reasons.append("tie_vs_decisive_preference")
    if all(judge[f"major_factual_error_{side}"] == "yes" for judge in (judge1, judge2) for side in ("a", "b")):
        reasons.append("both_judges_mark_both_answers_major_error")
    return reasons


def agreement_rate(rows: list[tuple[dict, dict]]) -> float:
    return sum(left["preference"] == right["preference"] for left, right in rows) / len(rows)


def grouped_rates(pairs: list[tuple[dict, dict]], metadata: dict[str, dict], field: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for left, right in pairs:
        grouped[str(metadata[left["sample_id"]][field])].append((left, right))
    return {
        name: {"count": len(values), "preference_exact_agreement_rate": agreement_rate(values)}
        for name, values in sorted(grouped.items())
    }


def compare(
    judge1_rows: list[dict[str, Any]],
    judge2_rows: list[dict[str, Any]],
    input_rows: list[dict[str, Any]],
    dataset_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ensure_unique_ids(judge1_rows, 32)
    ensure_unique_ids(judge2_rows, 32)
    ensure_unique_ids(input_rows, 32)
    first = {row["sample_id"]: normalize_judge1(row) for row in judge1_rows}
    second = {row["sample_id"]: row for row in judge2_rows}
    inputs = {row["sample_id"]: row for row in input_rows}
    if set(first) != set(second) or set(first) != set(inputs):
        raise ValueError("judge and frozen input sample IDs do not match")
    for sample_id, row in first.items():
        validate_score(row, sample_id, "model_assisted_blind_judge")
    for sample_id, row in second.items():
        validate_score(row, sample_id, "independent_llm_blind_judge")
    pairs = [(first[sample_id], second[sample_id]) for sample_id in inputs]
    left_preferences = [left["preference"] for left, _ in pairs]
    right_preferences = [right["preference"] for _, right in pairs]

    dimensions: dict[str, Any] = {}
    for dimension in DIMENSION_LIMITS:
        dimensions[dimension] = {}
        for side in ("a", "b"):
            differences = [abs(left[f"{dimension}_{side}"] - right[f"{dimension}_{side}"]) for left, right in pairs]
            dimensions[dimension][side.upper()] = {
                "mean_absolute_difference": mean(differences),
                "exact_agreement_rate": sum(value == 0 for value in differences) / len(differences),
                "within_one_rate": sum(value <= 1 for value in differences) / len(differences),
            }
    major_by_side = {
        side.upper(): sum(left[f"major_factual_error_{side}"] == right[f"major_factual_error_{side}"] for left, right in pairs) / len(pairs)
        for side in ("a", "b")
    }
    metadata = {row["id"]: row for row in dataset_rows if row.get("id") in inputs}
    if set(metadata) != set(inputs):
        raise ValueError("dataset metadata does not cover all blind samples")
    comparison = {
        "schema_version": "v2_0_3d_2",
        "sample_count": 32,
        "descriptive_only": True,
        "preference_distribution": {
            "judge1": dict(Counter(left_preferences)),
            "judge2": dict(Counter(right_preferences)),
        },
        "preference_exact_agreement_rate": agreement_rate(pairs),
        "cohen_kappa": cohen_kappa(left_preferences, right_preferences),
        "dimension_agreement": dimensions,
        "major_factual_error_agreement_rate": {
            **major_by_side,
            "combined": mean(major_by_side.values()),
        },
        "confidence_distribution": {
            "judge1": dict(Counter(left["confidence"] for left, _ in pairs)),
            "judge2": dict(Counter(right["confidence"] for _, right in pairs)),
        },
        "by_domain": grouped_rates(pairs, metadata, "domain"),
        "by_task_type": grouped_rates(pairs, metadata, "task_type"),
    }
    disagreements: list[dict[str, Any]] = []
    for sample_id, input_row in inputs.items():
        reasons = disagreement_reasons(first[sample_id], second[sample_id])
        if reasons:
            case = {field: input_row[field] for field in JUDGE_INPUT_FIELDS}
            case["disagreement_reasons"] = reasons
            disagreements.append(case)
    comparison["disagreement_count"] = len(disagreements)
    comparison["disagreement_rate"] = len(disagreements) / 32
    return comparison, disagreements


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge1", type=Path, default=DEFAULT_JUDGE1)
    parser.add_argument("--judge2", type=Path, default=DEFAULT_JUDGE2)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--disagreements", type=Path, default=DEFAULT_DISAGREEMENTS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        comparison, disagreements = compare(
            json.loads(args.judge1.read_text(encoding="utf-8")),
            load_jsonl(args.judge2),
            load_jsonl(args.input),
            json.loads(args.dataset.read_text(encoding="utf-8")),
        )
        args.comparison.parent.mkdir(parents=True, exist_ok=True)
        args.comparison.write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        write_jsonl_atomic(args.disagreements, disagreements)
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"[FAIL] blind judge comparison: {exc}", file=sys.stderr)
        return 2
    print(
        f"judge_comparison_status=pass samples=32 preference_agreement={comparison['preference_exact_agreement_rate']:.6f} "
        f"kappa={comparison['cohen_kappa']:.6f} disagreements={len(disagreements)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
