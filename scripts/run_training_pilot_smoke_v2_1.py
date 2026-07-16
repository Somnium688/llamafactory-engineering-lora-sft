#!/usr/bin/env python3
"""Generate and independently review the fixed six-item V2.1 pilot smoke set."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_training_pilot_generation_v2_1 import execute_generation
from scripts.run_training_pilot_reviewer_v2_1 import execute_reviews
from scripts.training_pilot_common_v2_1 import (
    AUDIT_PATH,
    BLUEPRINT_PATH,
    REPORT_DIR,
    load_json,
    load_jsonl,
    sha256_file,
    utc_now,
    write_json_atomic,
)
from scripts.validate_training_pilot_v2_1 import build_static_audit


SMOKE_DIR = REPORT_DIR / "smoke"
SMOKE_METADATA = SMOKE_DIR / "smoke_run_metadata.json"
SELECTION = {
    "rag": "log_config_state_analysis",
    "agent_langgraph": "insufficient_information",
    "lora_sft": "structured_output",
    "python_git_environment": "minimal_validation_experiment",
    "wireless_80211b": "multi_factor_evidence_boundary",
    "general_engineering": "concept_command_config",
}


def select_smoke_blueprint(blueprint: list[dict]) -> list[dict]:
    selected: list[dict] = []
    for domain, category in SELECTION.items():
        match = next(
            (row for row in blueprint if row["domain"] == domain and row["primary_category"] == category),
            None,
        )
        if match is None:
            raise ValueError(f"smoke blueprint cannot satisfy {domain}/{category}")
        selected.append(match)
    if any(row["domain"] == "cross_domain_engineering" for row in selected):
        raise ValueError("smoke must not include cross-domain candidates")
    return selected


def main() -> int:
    audit = load_json(AUDIT_PATH)
    if audit.get("status") != "pass" or sha256_file(BLUEPRINT_PATH) != audit.get("blueprint_sha256"):
        raise ValueError("audited blueprint is missing or changed")
    runtime = {
        "base_url": os.environ.get("DATA_GEN_BASE_URL", ""),
        "api_key": os.environ.get("DATA_GEN_API_KEY", ""),
        "generator_model": os.environ.get("DATA_GENERATOR_MODEL", ""),
        "reviewer_model": os.environ.get("DATA_REVIEWER_MODEL", ""),
    }
    missing = [name for name, value in runtime.items() if not value]
    if missing:
        raise ValueError("missing runtime environment: " + ", ".join(missing))
    blueprint = select_smoke_blueprint(load_json(BLUEPRINT_PATH))
    metadata = {
        "schema_version": "v2_1_1b_smoke",
        "status": "running",
        "started_at": utc_now(),
        "completed_at": None,
        "candidate_count": 6,
        "checks": {},
    }
    write_json_atomic(SMOKE_METADATA, metadata)
    try:
        execute_generation(
            blueprint,
            raw_path=SMOKE_DIR / "smoke_candidates_raw.jsonl",
            candidates_path=SMOKE_DIR / "smoke_candidates.jsonl",
            metadata_path=SMOKE_DIR / "smoke_generation_metadata.json",
            **runtime,
            require_smoke=False,
        )
        candidates = load_jsonl(SMOKE_DIR / "smoke_candidates.jsonl")
        static = build_static_audit(candidates, blueprint, enforce_quotas=False)
        write_json_atomic(SMOKE_DIR / "smoke_static_validation.json", static)
        execute_reviews(
            candidates,
            raw_path=SMOKE_DIR / "smoke_reviewer_raw.jsonl",
            scores_path=SMOKE_DIR / "smoke_reviewer_scores.jsonl",
            metadata_path=SMOKE_DIR / "smoke_reviewer_metadata.json",
            **runtime,
        )
        scores = load_jsonl(SMOKE_DIR / "smoke_reviewer_scores.jsonl")
        static_items = static["items"]
        checks = {
            "six_valid_json_candidates": len(candidates) == 6,
            "schema_and_rubric_self_check": all(not item["hard_failures"] for item in static_items),
            "non_empty_instruction_and_output": all(
                bool(row["instruction"].strip()) and bool(row["output"].strip()) for row in candidates
            ),
            "no_v2_v3_text_leakage": all(item["leakage_level"] == "low" for item in static_items),
            "no_obvious_template_repetition": all(item["template_risk"] == "low" for item in static_items),
            "reviewer_completed": len(scores) == 6,
        }
        metadata["checks"] = checks
        if not all(checks.values()):
            raise ValueError("smoke quality gate failed: " + ", ".join(key for key, value in checks.items() if not value))
        metadata["status"] = "pass"
    except Exception as exc:
        metadata["status"] = "fail"
        metadata["error"] = str(exc).replace(runtime["api_key"], "[REDACTED]")
        raise
    finally:
        metadata["completed_at"] = utc_now()
        write_json_atomic(SMOKE_METADATA, metadata)
    print("smoke_status=pass generated=6 reviewed=6")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
