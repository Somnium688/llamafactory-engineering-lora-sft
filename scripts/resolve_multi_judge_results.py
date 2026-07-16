#!/usr/bin/env python3
"""Resolve complete blind judge outputs and freeze the pre-unblinding manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import median
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.compare_blind_judges import normalize_judge1
from scripts.multi_judge_common import DIMENSION_LIMITS, REPORT_DIR, ensure_unique_ids, load_jsonl, prompt_template_sha256, sha256_file, validate_score, write_jsonl_atomic


DEFAULT_JUDGE1 = PROJECT_ROOT / "reports/v2_0_3/human_review/model_assisted_blind_review.json"
DEFAULT_JUDGE2 = REPORT_DIR / "judge2_scores.jsonl"
DEFAULT_CASES = REPORT_DIR / "disagreement_cases.jsonl"
DEFAULT_ADJUDICATOR = REPORT_DIR / "adjudicator_scores.jsonl"
DEFAULT_OUTPUT = REPORT_DIR / "final_blind_scores.jsonl"
DEFAULT_MANIFEST = REPORT_DIR / "multi_judge_manifest.json"


def majority(values: list[str]) -> str:
    return max(set(values), key=values.count)


def resolve(
    judge1_rows: list[dict[str, Any]],
    judge2_rows: list[dict[str, Any]],
    case_rows: list[dict[str, Any]],
    adjudicator_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    ensure_unique_ids(judge1_rows, 32)
    ensure_unique_ids(judge2_rows, 32)
    ensure_unique_ids(case_rows)
    ensure_unique_ids(adjudicator_rows)
    judge1 = {row["sample_id"]: normalize_judge1(row) for row in judge1_rows}
    judge2 = {row["sample_id"]: row for row in judge2_rows}
    cases = {row["sample_id"] for row in case_rows}
    adjudicator = {row["sample_id"]: row for row in adjudicator_rows}
    if set(judge1) != set(judge2):
        raise ValueError("judge1 and judge2 sample IDs differ")
    if cases != set(adjudicator):
        raise ValueError("every and only disagreement case must be adjudicated")
    for sample_id in judge1:
        validate_score(judge1[sample_id], sample_id, "model_assisted_blind_judge")
        validate_score(judge2[sample_id], sample_id, "independent_llm_blind_judge")
    for sample_id in adjudicator:
        validate_score(adjudicator[sample_id], sample_id, "independent_llm_blind_adjudicator")

    output: list[dict[str, Any]] = []
    for sample_id in judge1:
        first, second = judge1[sample_id], judge2[sample_id]
        third = adjudicator.get(sample_id)
        reviewers = [first, second] + ([third] if third else [])
        preferences = [row["preference"] for row in reviewers]
        still_uncertain = len(preferences) == 3 and len(set(preferences)) == 3
        if still_uncertain:
            final_preference = None
            resolution_method = "three_way_preference_disagreement"
        elif first["preference"] == second["preference"]:
            final_preference = first["preference"]
            resolution_method = "two_judge_preference_agreement_with_adjudicated_scores" if third else "two_judge_agreement"
        else:
            if third is None:
                raise ValueError(f"preference disagreement lacks adjudication: {sample_id}")
            final_preference = third["preference"]
            resolution_method = "adjudicator_preference"

        scores: dict[str, Any] = {}
        for dimension in DIMENSION_LIMITS:
            for side in ("a", "b"):
                values = [row[f"{dimension}_{side}"] for row in reviewers]
                scores[f"{dimension}_{side}"] = median(values) if third else sum(values) / 2
        for side in ("a", "b"):
            field = f"major_factual_error_{side}"
            scores[field] = first[field] if first[field] == second[field] else majority([row[field] for row in reviewers])
        output.append(
            {
                "sample_id": sample_id,
                "judge1": first,
                "judge2": second,
                "adjudicator": third,
                "final_blind_scores": scores,
                "final_preference": final_preference,
                "resolution_method": resolution_method,
                "reviewer_count": len(reviewers),
                "still_uncertain": still_uncertain,
            }
        )
    return output


def build_manifest(output_path: Path, manifest_path: Path, final_rows: list[dict[str, Any]]) -> dict[str, Any]:
    required = {
        "judge2_input": REPORT_DIR / "judge2_input.jsonl",
        "judge2_raw": REPORT_DIR / "judge2_raw.jsonl",
        "judge2_scores": REPORT_DIR / "judge2_scores.jsonl",
        "disagreement_cases": REPORT_DIR / "disagreement_cases.jsonl",
        "adjudicator_raw": REPORT_DIR / "adjudicator_raw.jsonl",
        "adjudicator_scores": REPORT_DIR / "adjudicator_scores.jsonl",
        "final_blind_scores": output_path,
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise ValueError("cannot freeze incomplete artifacts: " + ", ".join(missing))
    judge_meta = json.loads((REPORT_DIR / "judge2_run_metadata.json").read_text(encoding="utf-8"))
    adjudicator_meta = json.loads((REPORT_DIR / "adjudicator_run_metadata.json").read_text(encoding="utf-8"))
    if judge_meta.get("status") != "complete" or adjudicator_meta.get("status") != "complete":
        raise ValueError("cannot freeze incomplete judge runs")
    cases = load_jsonl(required["disagreement_cases"])
    value = {
        "schema_version": "v2_0_3d_2",
        "artifact_sha256": {name: sha256_file(path) for name, path in required.items()},
        "judge_model_id": judge_meta["judge_model_id"],
        "adjudicator_model_id": adjudicator_meta["adjudicator_model_id"],
        "prompt_template_sha256": prompt_template_sha256(),
        "run_parameters": {
            "judge2": judge_meta["run_parameters"],
            "adjudicator": adjudicator_meta["run_parameters"],
        },
        "sample_count": len(final_rows),
        "api_error_count": judge_meta["api_error_count"] + adjudicator_meta["api_error_count"],
        "disagreement_sample_count": len(cases),
        "still_uncertain_count": sum(row["still_uncertain"] for row in final_rows),
        "status": "blind_multi_judge_results_frozen_before_unblinding",
    }
    if value["sample_count"] != 32 or value["api_error_count"] != 0:
        raise ValueError("cannot freeze unless all 32 samples completed without API errors")
    manifest_path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge1", type=Path, default=DEFAULT_JUDGE1)
    parser.add_argument("--judge2", type=Path, default=DEFAULT_JUDGE2)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--adjudicator", type=Path, default=DEFAULT_ADJUDICATOR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        final_rows = resolve(
            json.loads(args.judge1.read_text(encoding="utf-8")),
            load_jsonl(args.judge2),
            load_jsonl(args.cases),
            load_jsonl(args.adjudicator),
        )
        write_jsonl_atomic(args.output, final_rows)
        manifest = build_manifest(args.output, args.manifest, final_rows)
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"[FAIL] multi-judge resolution: {exc}", file=sys.stderr)
        return 2
    print(
        f"multi_judge_status=frozen samples={manifest['sample_count']} disagreements={manifest['disagreement_sample_count']} "
        f"still_uncertain={manifest['still_uncertain_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
