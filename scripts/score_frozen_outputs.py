#!/usr/bin/env python3
"""Validate and score the four frozen V2.0.3 inference files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.calibration_policy import primary_holdout_sample_ids
from src.evaluation.inference_contract import (
    COVERAGE_MANIFEST_PATH,
    COVERAGE_PATH,
    GENERATION_CONFIG_PATH,
    HOLDOUT_MANIFEST_PATH,
    HOLDOUT_PATH,
    sha256_file,
    validate_frozen_inputs,
)
from src.evaluation.prompt_builder import build_prompt
from src.evaluation.rule_scorer import (
    SCORER_VERSION,
    generation_behavior,
    score_response,
    scoring_config_sha256,
)


DEFAULT_MANIFEST = PROJECT_ROOT / "reports/v2_0_3/raw_inference_manifest.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports/v2_0_3/scoring"
FROZEN_MANIFEST_HASHES = {
    COVERAGE_MANIFEST_PATH.name: "0ab88cc859e018f8624e8ee130bc5728fa0202ae677e4e807ff8f2a498e9dd2c",
    HOLDOUT_MANIFEST_PATH.name: "079e70c8dcac8147869ddeccebfa12bc5d2b35a09677734310c6467a22264906",
}
EXPECTED_GENERATION_CONFIG_SHA256 = "0998c5070dfa04cf60da370d8e20a1e154b1233672cdb7a450dfb8127ffd0352"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"{path.name}:{number}: blank JSONL line")
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path.name}:{number}: row is not an object")
        rows.append(value)
    return rows


def _check_file(path: Path, entry: dict[str, Any], errors: list[str]) -> None:
    if not path.is_file():
        errors.append(f"missing file: {path}")
        return
    actual = sha256_file(path)
    if actual != entry.get("sha256"):
        errors.append(f"{path.name}: SHA-256 mismatch")


def validate_scoring_inputs(manifest_path: Path = DEFAULT_MANIFEST) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], dict[tuple[str, str], dict[str, Any]], list[str]]:
    """Validate every frozen contract required before scoring.

    Callers must not score when the returned error list is non-empty.
    """
    errors = validate_frozen_inputs()
    for path in (COVERAGE_MANIFEST_PATH, HOLDOUT_MANIFEST_PATH):
        if path.is_file() and sha256_file(path) != FROZEN_MANIFEST_HASHES[path.name]:
            errors.append(f"{path.name}: frozen Manifest SHA-256 mismatch")
    try:
        manifest = load_json(manifest_path)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return {}, {}, {}, errors + [f"raw inference Manifest unreadable: {exc}"]
    if manifest.get("status") != "raw_outputs_frozen_before_scoring":
        errors.append("raw inference status is not raw_outputs_frozen_before_scoring")
    run_dir = PROJECT_ROOT / str(manifest.get("run_directory", ""))
    datasets = {
        "coverage": load_json(COVERAGE_PATH),
        "holdout": load_json(HOLDOUT_PATH),
    }
    if len(datasets["coverage"]) != 60 or len(datasets["holdout"]) != 36:
        errors.append("frozen dataset count is not coverage=60/holdout=36")
    try:
        primary_ids = primary_holdout_sample_ids(datasets["holdout"])
    except ValueError as exc:
        errors.append(str(exc))
        primary_ids = []
    policy = manifest.get("holdout_scoring_policy", {})
    exposed = policy.get("exposed_sample_ids") if isinstance(policy, dict) else None
    if len(primary_ids) != 32 or policy.get("primary_sample_count") != 32 or policy.get("secondary_sample_count") != 36:
        errors.append("Holdout primary 32 / secondary 36 policy mismatch")
    if exposed != ["holdout_rag_001", "holdout_agent_001", "holdout_lora_001", "holdout_wifi_001"]:
        errors.append("Holdout exposed sample policy mismatch")
    if sha256_file(GENERATION_CONFIG_PATH) != EXPECTED_GENERATION_CONFIG_SHA256:
        errors.append("generation config file SHA-256 mismatch")
    if manifest.get("generation_config_file_sha256") != EXPECTED_GENERATION_CONFIG_SHA256:
        errors.append("Manifest generation config SHA-256 mismatch")

    raw_rows: dict[str, list[dict[str, Any]]] = {}
    for variant in ("base", "lora"):
        for track in ("coverage", "holdout"):
            name = f"{variant}_{track}.jsonl"
            entry = manifest.get("raw_result_files", {}).get(name, {})
            path = run_dir / name
            _check_file(path, entry, errors)
            try:
                rows = load_jsonl(path)
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
                errors.append(f"{name}: unreadable: {exc}")
                rows = []
            raw_rows[f"{variant}_{track}"] = rows
            expected_samples = datasets[track]
            expected_ids = [sample["id"] for sample in expected_samples]
            if len(rows) != entry.get("count") or len(rows) != len(expected_samples):
                errors.append(f"{name}: count mismatch")
            if [row.get("sample_id") for row in rows] != expected_ids:
                errors.append(f"{name}: sample id/order mismatch")
            for row, sample in zip(rows, expected_samples):
                if row.get("variant") != variant or row.get("dataset_track") != track:
                    errors.append(f"{name}:{row.get('sample_id')}: variant/track mismatch")
                if row.get("prompt_sha256") != build_prompt(sample)[2]:
                    errors.append(f"{name}:{row.get('sample_id')}: Prompt SHA mismatch")
                if row.get("error") is not None:
                    errors.append(f"{name}:{row.get('sample_id')}: error is not null")
                if not isinstance(row.get("response"), str) or not row["response"].strip():
                    errors.append(f"{name}:{row.get('sample_id')}: response is empty")
                elif hashlib.sha256(row["response"].encode("utf-8")).hexdigest() != row.get("response_sha256"):
                    errors.append(f"{name}:{row.get('sample_id')}: response SHA mismatch")

    for name, entry in manifest.get("blind_files", {}).items():
        path = run_dir / name
        _check_file(path, entry, errors)
        try:
            count = len(load_jsonl(path))
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"{name}: unreadable: {exc}")
        else:
            if count != entry.get("count"):
                errors.append(f"{name}: count mismatch")
    mapping_path = run_dir / "blind_mapping.json"
    _check_file(mapping_path, manifest.get("blind_mapping", {}), errors)
    try:
        mapping = load_json(mapping_path)
        if not isinstance(mapping, list) or len(mapping) != manifest.get("blind_mapping", {}).get("count"):
            errors.append("blind_mapping.json: count mismatch")
    except (OSError, UnicodeError, json.JSONDecodeError):
        errors.append("blind_mapping.json: unreadable")

    diagnostics_path = run_dir / "full_inference_repetition_diagnostics.json"
    diag_entry = manifest.get("full_inference_repetition_diagnostics", {})
    _check_file(diagnostics_path, diag_entry, errors)
    diagnostics: dict[tuple[str, str], dict[str, Any]] = {}
    try:
        diag_payload = load_json(diagnostics_path)
        for item in diag_payload.get("records", []):
            key = (str(item.get("variant")), str(item.get("sample_id")))
            if key in diagnostics:
                errors.append(f"duplicate diagnostic record: {key}")
            diagnostics[key] = item
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        errors.append(f"repetition diagnostics unreadable: {exc}")
    expected_diag_count = sum(len(rows) for rows in raw_rows.values())
    if len(diagnostics) != expected_diag_count:
        errors.append(f"repetition diagnostic count mismatch: {len(diagnostics)} != {expected_diag_count}")
    return manifest, raw_rows, diagnostics, errors


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def score_all(output_dir: Path = DEFAULT_OUTPUT_DIR, manifest_path: Path = DEFAULT_MANIFEST) -> dict[str, list[dict[str, Any]]]:
    manifest, raw_rows, diagnostics, errors = validate_scoring_inputs(manifest_path)
    if errors:
        raise ValueError("frozen validation failed; scoring stopped:\n- " + "\n- ".join(errors))
    datasets = {
        "coverage": load_json(COVERAGE_PATH),
        "holdout": load_json(HOLDOUT_PATH),
    }
    outputs: dict[str, list[dict[str, Any]]] = {}
    config_sha = scoring_config_sha256()
    for variant in ("base", "lora"):
        for track in ("coverage", "holdout"):
            key = f"{variant}_{track}"
            scored: list[dict[str, Any]] = []
            for sample, raw in zip(datasets[track], raw_rows[key]):
                response = raw["response"]
                rule = score_response(response, sample["rubric"])
                format_score = {
                    "format_type": rule["format_type"],
                    "format_valid": rule["format_valid"],
                    **rule["format_details"],
                }
                abstention_score = {
                    "should_abstain": rule["should_abstain"],
                    "abstention_boundary_matched": rule["abstention_boundary_matched"],
                    "abstention_strict_pass": rule["abstention_strict_pass"],
                    "abstention_required_coverage": rule["abstention_required_coverage"],
                    "forbidden_overclaim": rule["forbidden_overclaim"],
                }
                rubric_score = {k: v for k, v in rule.items() if k not in {
                    "format_type", "format_valid", "format_details", "should_abstain",
                    "abstention_boundary_matched", "abstention_strict_pass",
                    "abstention_required_coverage", "forbidden_overclaim",
                }}
                scored.append({
                    "sample_id": sample["id"],
                    "variant": variant,
                    "dataset_track": track,
                    "domain": sample["domain"],
                    "task_type": sample["task_type"],
                    "difficulty": sample["difficulty"],
                    "response_sha256": raw["response_sha256"],
                    "rubric_score": rubric_score,
                    "format_score": format_score,
                    "abstention_score": abstention_score,
                    "generation_behavior": generation_behavior(raw, diagnostics[(variant, sample["id"])]),
                    "scorer_version": SCORER_VERSION,
                    "scoring_config_sha256": config_sha,
                })
            outputs[key] = scored
            _atomic_jsonl(output_dir / f"{key}_scores.jsonl", scored)
    validation = {
        "status": "pass",
        "raw_manifest_sha256": sha256_file(manifest_path),
        "run_id": manifest["run_id"],
        "counts": {key: len(rows) for key, rows in outputs.items()},
        "scorer_version": SCORER_VERSION,
        "scoring_config_sha256": config_sha,
    }
    (output_dir / "frozen_input_validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        outputs = score_all(args.output_dir, args.manifest)
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, ValueError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 2
    print("frozen_validation_status=pass raw_counts=60/36/60/36")
    print("scoring_status=pass " + " ".join(f"{key}={len(value)}" for key, value in outputs.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
