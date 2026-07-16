#!/usr/bin/env python3
"""Shared, leakage-safe utilities for the V2.1 training-data pilot."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = ROOT / "data/v2_1/pilot"
REPORT_DIR = ROOT / "reports/v2_1/pilot"
BLUEPRINT_PATH = PILOT_DIR / "pilot_generation_blueprint.json"
AUDIT_PATH = REPORT_DIR / "generation_input_audit.json"
SCHEMA_PATH = ROOT / "configs/data/v2_1_pilot_candidate.schema.json"
REGISTRY_PATH = ROOT / "reports/v2_1/evaluation_hash_registry.json"
V3_MANIFEST_PATH = ROOT / "data/evaluation/engineering_eval_holdout_v3_manifest.json"
EXPERIMENTS_PATH = ROOT / "configs/experiments/v2_1_experiments.yaml"

DOMAINS = (
    "rag",
    "agent_langgraph",
    "lora_sft",
    "python_git_environment",
    "wireless_80211b",
    "general_engineering",
    "cross_domain_engineering",
)
SINGLE_DOMAINS = DOMAINS[:-1]
DOMAIN_QUOTAS = {**{domain: 15 for domain in SINGLE_DOMAINS}, "cross_domain_engineering": 30}
CATEGORY_QUOTAS = {
    "multi_factor_evidence_boundary": 24,
    "log_config_state_analysis": 30,
    "minimal_validation_experiment": 18,
    "insufficient_information": 15,
    "structured_output": 15,
    "concept_command_config": 12,
    "concise_complete_answer": 6,
}
DIFFICULTY_QUOTAS = {"easy": 24, "medium": 72, "hard": 24}
ALLOWED_FORMATS = {"free_text", "json", "steps", "checklist", "fixed_fields"}

CANDIDATE_FIELDS = {
    "id",
    "dataset_version",
    "domain",
    "primary_category",
    "task_type",
    "difficulty",
    "scenario_family_id",
    "instruction",
    "input",
    "output",
    "rubric",
    "provenance",
    "quality_metadata",
}
RUBRIC_FIELDS = {
    "required_concepts",
    "optional_concepts",
    "forbidden_claims",
    "expected_format",
    "should_abstain",
    "scoring_notes",
}
PROVENANCE_FIELDS = {
    "source_type",
    "source_locator",
    "synthetic_design_note",
    "license_note",
    "generated_by",
    "generated_at",
}
QUALITY_FIELDS = {
    "generation_prompt_sha256",
    "generator_model",
    "review_status",
    "technical_review_status",
    "leakage_status",
}
REVIEW_FIELDS = {
    "id",
    "technical_status",
    "instruction_quality",
    "input_quality",
    "output_correctness",
    "rubric_quality",
    "format_quality",
    "evidence_boundary_quality",
    "template_risk",
    "issue_summary",
    "recommended_action",
    "confidence",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_json_array(path: Path) -> list[dict[str, Any]]:
    value = load_json(path)
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise ValueError(f"{path}: expected a JSON array of objects")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{number}: expected a JSON object")
        rows.append(value)
    return rows


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def append_jsonl_fsync(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def relative(path: Path, root: Path = ROOT) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _git_changed_protected_paths(root: Path) -> list[str]:
    protected = (
        "data/engineering_train.json",
        "data/evaluation/engineering_eval_coverage_v2.json",
        "data/evaluation/engineering_eval_holdout_v2.json",
        "data/evaluation/engineering_eval_holdout_v3.json",
    )
    result = subprocess.run(
        ["git", "status", "--porcelain", "--", *protected],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise ValueError("unable to verify protected Git paths")
    return [line[3:].strip().replace("\\", "/") for line in result.stdout.splitlines() if line.strip()]


def _load_gate_scalars(path: Path) -> dict[str, str]:
    """Read only the flat gates mapping without adding a runtime YAML dependency."""
    gates: dict[str, str] = {}
    in_gates = False
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if raw_line.strip() == "gates:":
            in_gates = True
            continue
        if not in_gates:
            continue
        if raw_line and not raw_line[0].isspace():
            break
        match = re.fullmatch(r"\s{2}([A-Za-z0-9_]+):\s*([^#\s][^#]*?)\s*", raw_line)
        if match:
            gates[match.group(1)] = match.group(2).strip().strip("\"'")
    return gates


def verify_generation_preflight(root: Path = ROOT, *, check_git: bool = True) -> dict[str, Any]:
    manifest = load_json(root / V3_MANIFEST_PATH.relative_to(ROOT))
    if manifest.get("status") != "frozen_before_v2_1_training_data_generation":
        raise ValueError("V3 manifest is not frozen_before_v2_1_training_data_generation")

    gates = _load_gate_scalars(root / EXPERIMENTS_PATH.relative_to(ROOT))
    if gates.get("training_data_generation_gate") != "open_for_pilot_generation":
        raise ValueError("training_data_generation_gate is not open_for_pilot_generation")
    if not str(gates.get("E1_training_gate", "")).startswith("closed"):
        raise ValueError("E1 training gate is not closed")
    if not str(gates.get("E2_training_gate", "")).startswith("closed"):
        raise ValueError("E2 training gate is not closed")

    registry = load_json(root / REGISTRY_PATH.relative_to(ROOT))
    if registry.get("status") != "locked_before_v2_1_training_data_generation":
        raise ValueError("evaluation hash registry is not locked")
    required = {"v2_coverage", "v2_holdout", "v3", "v1_training", "baseline_adapter"}
    missing = required - set(registry.get("artifacts", {}))
    if missing:
        raise ValueError("hash registry missing artifacts: " + ", ".join(sorted(missing)))
    verified: dict[str, dict[str, Any]] = {}
    for name, item in registry["artifacts"].items():
        path = root / item["path"]
        if not path.is_file():
            raise ValueError(f"registered artifact is missing: {item['path']}")
        actual_hash = sha256_file(path)
        actual_size = path.stat().st_size
        if actual_hash != item.get("sha256") or actual_size != item.get("size_bytes"):
            raise ValueError(f"hash registry mismatch for {name}")
        verified[name] = {"path": item["path"], "sha256": actual_hash, "size_bytes": actual_size}
    if manifest.get("v3_sha256") != verified["v3"]["sha256"]:
        raise ValueError("V3 manifest hash does not match the registry")

    changed = _git_changed_protected_paths(root) if check_git else []
    if changed:
        raise ValueError("protected V1/V2/V3 content has Git modifications: " + ", ".join(changed))
    return {
        "status": "pass",
        "checked_at": utc_now(),
        "v3_manifest_status": manifest["status"],
        "training_data_generation_gate": gates["training_data_generation_gate"],
        "E1_training_gate": gates["E1_training_gate"],
        "E2_training_gate": gates["E2_training_gate"],
        "verified_artifacts": verified,
        "protected_git_changes": changed,
    }


def normalize_text(value: str) -> str:
    return re.sub(r"[^\w]+", "", value.casefold(), flags=re.UNICODE)


def validate_candidate_schema(candidate: dict[str, Any], expected: dict[str, Any] | None = None) -> list[str]:
    errors: list[str] = []
    sample_id = str(candidate.get("id", "?"))
    if set(candidate) != CANDIDATE_FIELDS:
        errors.append(f"{sample_id}: top-level fields do not exactly match the candidate schema")
    string_fields = (
        "id", "dataset_version", "domain", "primary_category", "task_type", "difficulty",
        "scenario_family_id", "instruction", "input", "output",
    )
    for field in string_fields:
        if not isinstance(candidate.get(field), str):
            errors.append(f"{sample_id}: {field} must be a string")
    if isinstance(candidate.get("instruction"), str) and not candidate["instruction"].strip():
        errors.append(f"{sample_id}: instruction must not be empty")
    if isinstance(candidate.get("output"), str) and not candidate["output"].strip():
        errors.append(f"{sample_id}: output must not be empty")
    if (
        isinstance(candidate.get("input"), str)
        and not candidate["input"].strip()
        and candidate.get("task_type") != "concept_explanation"
    ):
        errors.append(f"{sample_id}: input may be empty only for concept_explanation")
    if candidate.get("dataset_version") != "engineering_train_v2_1_pilot":
        errors.append(f"{sample_id}: dataset_version is invalid")
    if candidate.get("domain") not in DOMAIN_QUOTAS:
        errors.append(f"{sample_id}: domain is invalid")
    if candidate.get("primary_category") not in CATEGORY_QUOTAS:
        errors.append(f"{sample_id}: primary_category is invalid")
    if candidate.get("difficulty") not in DIFFICULTY_QUOTAS:
        errors.append(f"{sample_id}: difficulty is invalid")
    if expected:
        mapping = {
            "id": "candidate_id", "domain": "domain", "primary_category": "primary_category",
            "task_type": "task_type", "difficulty": "difficulty", "scenario_family_id": "scenario_family_id",
        }
        for field, blueprint_field in mapping.items():
            if candidate.get(field) != expected.get(blueprint_field):
                errors.append(f"{sample_id}: {field} does not match blueprint")

    rubric = candidate.get("rubric")
    if not isinstance(rubric, dict) or set(rubric) != RUBRIC_FIELDS:
        errors.append(f"{sample_id}: rubric fields are invalid")
    else:
        concepts = rubric.get("required_concepts")
        if not isinstance(concepts, list) or not concepts:
            errors.append(f"{sample_id}: required_concepts must be a non-empty list")
        else:
            for concept in concepts:
                if not isinstance(concept, dict) or set(concept) != {"name", "any_of"}:
                    errors.append(f"{sample_id}: required concept is not atomic schema")
                    continue
                if not isinstance(concept.get("name"), str) or not concept["name"].strip():
                    errors.append(f"{sample_id}: required concept name is empty")
                terms = concept.get("any_of")
                if not isinstance(terms, list) or not terms or not all(isinstance(x, str) and x.strip() for x in terms):
                    errors.append(f"{sample_id}: required concept any_of is invalid")
        for field in ("optional_concepts", "forbidden_claims"):
            if not isinstance(rubric.get(field), list) or not all(isinstance(x, str) for x in rubric.get(field, [])):
                errors.append(f"{sample_id}: rubric.{field} must be a string list")
        expected_format = rubric.get("expected_format")
        if not isinstance(expected_format, dict) or set(expected_format) != {"type", "min_items", "required_fields"}:
            errors.append(f"{sample_id}: expected_format fields are invalid")
        else:
            if expected_format.get("type") not in ALLOWED_FORMATS:
                errors.append(f"{sample_id}: expected_format.type is invalid")
            if not isinstance(expected_format.get("min_items"), int) or expected_format["min_items"] < 0:
                errors.append(f"{sample_id}: expected_format.min_items is invalid")
            if not isinstance(expected_format.get("required_fields"), list) or not all(
                isinstance(x, str) and x.strip() for x in expected_format.get("required_fields", [])
            ):
                errors.append(f"{sample_id}: expected_format.required_fields is invalid")
        if not isinstance(rubric.get("should_abstain"), bool):
            errors.append(f"{sample_id}: rubric.should_abstain must be boolean")
        if not isinstance(rubric.get("scoring_notes"), str):
            errors.append(f"{sample_id}: rubric.scoring_notes must be a string")

    provenance = candidate.get("provenance")
    if not isinstance(provenance, dict) or set(provenance) != PROVENANCE_FIELDS:
        errors.append(f"{sample_id}: provenance fields are invalid")
    else:
        if provenance.get("source_type") not in {"synthetic", "official_documentation", "project_case"}:
            errors.append(f"{sample_id}: provenance.source_type is invalid")
        for field in PROVENANCE_FIELDS - {"source_type"}:
            if not isinstance(provenance.get(field), str):
                errors.append(f"{sample_id}: provenance.{field} must be a string")
        if provenance.get("source_type") == "synthetic" and not str(provenance.get("synthetic_design_note", "")).strip():
            errors.append(f"{sample_id}: synthetic_design_note is required")
        if provenance.get("source_type") != "synthetic" and not str(provenance.get("source_locator", "")).strip():
            errors.append(f"{sample_id}: source_locator is required for non-synthetic provenance")
        if not str(provenance.get("license_note", "")).strip():
            errors.append(f"{sample_id}: provenance.license_note is required")

    quality = candidate.get("quality_metadata")
    if not isinstance(quality, dict) or set(quality) != QUALITY_FIELDS:
        errors.append(f"{sample_id}: quality_metadata fields are invalid")
    else:
        for field in QUALITY_FIELDS:
            if not isinstance(quality.get(field), str):
                errors.append(f"{sample_id}: quality_metadata.{field} must be a string")
        for field in ("review_status", "technical_review_status", "leakage_status"):
            if quality.get(field) != "pending":
                errors.append(f"{sample_id}: quality_metadata.{field} must initially be pending")
    return errors


def validate_reviewer_score(score: dict[str, Any], expected_id: str) -> None:
    if set(score) != REVIEW_FIELDS:
        raise ValueError("review fields do not exactly match the schema")
    if score.get("id") != expected_id:
        raise ValueError("review id does not match candidate id")
    enums = {
        "technical_status": {"pass", "revise", "reject", "uncertain"},
        "instruction_quality": {"pass", "revise"},
        "input_quality": {"pass", "revise"},
        "output_correctness": {"pass", "revise", "reject", "uncertain"},
        "rubric_quality": {"pass", "revise", "reject"},
        "format_quality": {"pass", "revise"},
        "evidence_boundary_quality": {"pass", "revise", "reject"},
        "template_risk": {"low", "medium", "high"},
        "confidence": {"low", "medium", "high"},
    }
    for field, allowed in enums.items():
        if score.get(field) not in allowed:
            raise ValueError(f"review {field} is invalid")
    for field in ("issue_summary", "recommended_action"):
        if not isinstance(score.get(field), str):
            raise ValueError(f"review {field} must be a string")


def endpoint_from_base_url(base_url: str) -> str:
    clean = base_url.strip().rstrip("/")
    if not clean:
        raise ValueError("DATA_GEN_BASE_URL is missing")
    return clean if clean.endswith("/chat/completions") else clean + "/chat/completions"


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


def make_payload(model: str, system_prompt: str, user_prompt: str, *, temperature: float, max_tokens: int) -> bytes:
    value = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "response_format": {"type": "json_object"},
    }
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def extract_content(response_text: str) -> str:
    envelope = json.loads(response_text)
    choice = envelope["choices"][0]
    if choice.get("finish_reason") != "stop":
        raise ValueError(f"unexpected finish_reason={choice.get('finish_reason')}")
    content = choice["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise ValueError("API response content is empty")
    return content


def strip_outer_fence(value: str) -> str:
    match = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", value, flags=re.I | re.S)
    return match.group(1) if match else value


def parse_json_object(value: str) -> dict[str, Any]:
    decoded = json.loads(strip_outer_fence(value))
    if not isinstance(decoded, dict):
        raise ValueError("model content must decode to one JSON object")
    return decoded


def redact(value: str | None, secret: str) -> str | None:
    if value is None:
        return None
    safe = value.replace(secret, "[REDACTED]") if secret else value
    safe = re.sub(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s\"']+", r"\1[REDACTED]", safe)
    return safe


def distinct_model_ids(generator_model: str, reviewer_model: str) -> None:
    if not generator_model.strip() or not reviewer_model.strip():
        raise ValueError("DATA_GENERATOR_MODEL and DATA_REVIEWER_MODEL are required")
    if generator_model.strip().casefold() == reviewer_model.strip().casefold():
        raise ValueError("generator and reviewer model IDs must be different")


def model_call(
    *,
    item_id: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    endpoint: str,
    api_key: str,
    raw_path: Path,
    timeout_seconds: int = 120,
    max_retries: int = 3,
    transport: Transport = urllib_transport,
    response_validator: Callable[[dict[str, Any]], Any] | None = None,
) -> Any:
    if not api_key:
        raise ValueError("DATA_GEN_API_KEY is missing")
    payload = make_payload(model, system_prompt, user_prompt, temperature=temperature, max_tokens=max_tokens)
    previous_attempts = sum(row.get("id") == item_id for row in load_jsonl(raw_path))
    last_error = "unknown error"
    for retry in range(max_retries + 1):
        status: int | None = None
        response_text = ""
        content: str | None = None
        try:
            status, response_text = transport(endpoint, api_key, payload, timeout_seconds)
            if not 200 <= status < 300:
                raise ValueError(f"HTTP status {status}")
            if api_key in response_text:
                raise ValueError("provider response echoed the API credential")
            content = extract_content(response_text)
            parsed = parse_json_object(content)
            result = response_validator(parsed) if response_validator is not None else parsed
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            append_jsonl_fsync(raw_path, {
                "id": item_id,
                "attempt": previous_attempts + retry + 1,
                "http_status": status,
                "raw_response": redact(response_text, api_key),
                "raw_content": redact(content, api_key),
                "error": redact(last_error, api_key),
            })
            if retry >= max_retries:
                raise RuntimeError(f"model call failed for {item_id}: {last_error}") from None
            continue
        append_jsonl_fsync(raw_path, {
            "id": item_id,
            "attempt": previous_attempts + retry + 1,
            "http_status": status,
            "raw_response": redact(response_text, api_key),
            "raw_content": redact(content, api_key),
            "error": None,
        })
        return result
    raise RuntimeError(last_error)


def ensure_unique_ids(rows: Iterable[dict[str, Any]], field: str = "id") -> None:
    ids = [row.get(field) for row in rows]
    duplicates = [str(value) for value, count in Counter(ids).items() if count > 1]
    if duplicates or any(not isinstance(value, str) or not value for value in ids):
        raise ValueError("invalid or duplicate IDs: " + ", ".join(sorted(duplicates)))
