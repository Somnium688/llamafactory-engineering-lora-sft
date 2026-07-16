#!/usr/bin/env python3
"""Build a model-ID-free Codex boundary-review packet only for triggered pilot candidates."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.training_pilot_common_v2_1 import PILOT_DIR, REPORT_DIR, ensure_unique_ids, load_json, load_jsonl, write_jsonl_atomic


CANDIDATES_PATH = PILOT_DIR / "pilot_candidates.jsonl"
STATIC_PATH = REPORT_DIR / "static_validation.json"
REVIEWER_PATH = REPORT_DIR / "reviewer_scores.jsonl"
OUTPUT_PATH = REPORT_DIR / "codex_review_input.jsonl"


def needs_codex_review(static: dict[str, Any], reviewer: dict[str, Any]) -> list[str]:
    triggers: list[str] = []
    if reviewer.get("technical_status") in {"revise", "uncertain"}:
        triggers.append("reviewer_technical_boundary")
    for field in (
        "instruction_quality", "input_quality", "output_correctness", "rubric_quality",
        "format_quality", "evidence_boundary_quality",
    ):
        if reviewer.get(field) in {"revise", "uncertain"}:
            triggers.append("reviewer_" + field)
    if reviewer.get("confidence") == "low":
        triggers.append("reviewer_low_confidence")
    if static.get("leakage_level") == "medium":
        triggers.append("medium_leakage")
    if reviewer.get("template_risk") in {"medium", "high"} or static.get("template_risk") in {"medium", "high"}:
        triggers.append("template_risk")
    static_pass = static.get("static_status") == "pass"
    reviewer_pass = all(
        reviewer.get(field) == "pass"
        for field in ("technical_status", "output_correctness", "rubric_quality", "evidence_boundary_quality")
    )
    if static_pass != reviewer_pass:
        triggers.append("static_reviewer_conflict")
    return sorted(set(triggers))


def sanitized_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    value = {key: candidate[key] for key in (
        "id", "domain", "primary_category", "task_type", "difficulty", "scenario_family_id",
        "instruction", "input", "output", "rubric", "provenance",
    )}
    provenance = dict(value["provenance"])
    provenance.pop("generated_by", None)
    provenance.pop("generated_at", None)
    value["provenance"] = provenance
    return value


def build_codex_packet(
    candidates: list[dict[str, Any]],
    static_audit: dict[str, Any],
    reviewer_scores: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    ensure_unique_ids(candidates)
    ensure_unique_ids(reviewer_scores)
    static_by_id = {row["id"]: row for row in static_audit.get("items", [])}
    reviewer_by_id = {row["id"]: row for row in reviewer_scores}
    if set(static_by_id) != {row["id"] for row in candidates} or set(reviewer_by_id) != set(static_by_id):
        raise ValueError("candidate, static, and reviewer ID sets must match")
    packet: list[dict[str, Any]] = []
    for candidate in candidates:
        sample_id = candidate["id"]
        static = static_by_id[sample_id]
        reviewer = reviewer_by_id[sample_id]
        triggers = needs_codex_review(static, reviewer)
        if not triggers:
            continue
        packet.append({
            "id": sample_id,
            "candidate": sanitized_candidate(candidate),
            "review_triggers": triggers,
            "static_review": {
                "static_status": static["static_status"],
                "hard_failures": static["hard_failures"],
                "review_flags": static["review_flags"],
                "leakage_level": static["leakage_level"],
                "template_risk": static["template_risk"],
            },
            "independent_model_review": {
                key: value for key, value in reviewer.items() if key != "id"
            },
            "allowed_decisions": ["accept", "reject", "review_required"],
            "review_boundary": "Decide only; do not rewrite the candidate. Static hard failures cannot be repaired here.",
        })
    serialized = str(packet).casefold()
    forbidden_keys = ("generator_model", "generated_by", "reviewer_model", "api_provider", "future_experiment")
    if any(key in serialized for key in forbidden_keys):
        raise ValueError("Codex packet contains forbidden identity or future-result metadata")
    return packet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=CANDIDATES_PATH)
    parser.add_argument("--static", type=Path, default=STATIC_PATH)
    parser.add_argument("--reviewer", type=Path, default=REVIEWER_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    packet = build_codex_packet(load_jsonl(args.candidates), load_json(args.static), load_jsonl(args.reviewer))
    write_jsonl_atomic(args.output, packet)
    print(f"codex_review_input_status=complete candidates={len(packet)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
