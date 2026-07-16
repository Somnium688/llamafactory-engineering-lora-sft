"""Deterministic V2.0.3b-2 generation-calibration and holdout policies."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from src.evaluation.inference_contract import (
    GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS,
    sha256_file,
)


CALIBRATION_DOMAIN_ORDER = (
    "rag",
    "agent_langgraph",
    "lora_sft",
    "python_git_environment",
    "wireless_80211b",
    "general_engineering",
)
TASK_PRIORITY = ("log_analysis", "context_troubleshooting")


def expected_format_type(sample: dict[str, Any]) -> str | None:
    rubric = sample.get("rubric")
    if not isinstance(rubric, dict):
        return None
    expected = rubric.get("expected_format")
    return expected.get("type") if isinstance(expected, dict) else None


def select_coverage_calibration_samples(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select one immutable Coverage sample per domain without model-output input."""
    selected: list[dict[str, Any]] = []
    for domain in CALIBRATION_DOMAIN_ORDER:
        eligible = [
            sample
            for sample in records
            if sample.get("domain") == domain
            and isinstance(sample.get("input"), str)
            and bool(sample["input"])
            and expected_format_type(sample) == "free_text"
        ]
        choice = None
        for task_type in TASK_PRIORITY:
            candidates = sorted(
                (sample for sample in eligible if sample.get("task_type") == task_type),
                key=lambda sample: sample["id"],
            )
            if candidates:
                choice = candidates[0]
                break
        if choice is None:
            raise ValueError(f"no eligible calibration sample for domain: {domain}")
        selected.append(choice)
    return selected


def primary_holdout_sample_ids(records: Sequence[dict[str, Any]]) -> list[str]:
    exposed = set(GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS)
    ids = [sample.get("id") for sample in records]
    if any(not isinstance(sample_id, str) for sample_id in ids):
        raise ValueError("holdout contains a non-string id")
    if len(ids) != 36 or len(set(ids)) != 36:
        raise ValueError("secondary holdout must contain exactly 36 unique samples")
    primary = [sample_id for sample_id in ids if sample_id not in exposed]
    if len(primary) != 32:
        raise ValueError("primary holdout must contain exactly 32 untouched samples")
    return primary


def assert_frozen_generation_config(path: Path, expected_sha256: str) -> None:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(
            f"generation config changed after calibration (expected={expected_sha256}, actual={actual})"
        )
