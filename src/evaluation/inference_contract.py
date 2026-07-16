"""Frozen inputs and shared inference-contract helpers for V2.0.3."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
BASE_MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
ADAPTER_RELATIVE_PATH = Path("outputs/qwen25_05b_lora")
ADAPTER_PATH = PROJECT_ROOT / ADAPTER_RELATIVE_PATH
GENERATION_CONFIG_PATH = PROJECT_ROOT / "configs/evaluation/generation_v2_0_3.json"

COVERAGE_PATH = PROJECT_ROOT / "data/evaluation/engineering_eval_coverage_v2.json"
HOLDOUT_PATH = PROJECT_ROOT / "data/evaluation/engineering_eval_holdout_v2.json"
TRAIN_PATH = PROJECT_ROOT / "data/engineering_train.json"
COVERAGE_MANIFEST_PATH = PROJECT_ROOT / "data/evaluation/engineering_eval_coverage_v2_manifest.json"
HOLDOUT_MANIFEST_PATH = PROJECT_ROOT / "data/evaluation/engineering_eval_holdout_v2_manifest.json"

FROZEN_HASHES = {
    "coverage": "4d5e2b810f81d6e338de4bc7b873f53d76cc1d7c73f533b98d3d8ebcfcde6f72",
    "holdout": "d27d3408962540204c1b17db17785b82c928276136da838b26966d07b289ed18",
    "training": "b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d",
}
FREEZE_STATUS = "frozen_for_v2_0_3_evaluation"
FREEZE_APPROVAL = "approved_for_v2_0_3"
REQUIRED_POLICY = {
    "combine_scores": False,
    "rule_score_is_sufficient_alone": False,
    "requires_blind_human_review": True,
}
EXPECTED_ADAPTER = {
    "base_model_name_or_path": BASE_MODEL_ID,
    "r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "target_modules": {"q_proj", "k_proj", "v_proj", "o_proj"},
}
GENERATION_CONFIG = {
    "do_sample": False,
    "max_new_tokens": 768,
    "num_beams": 1,
    "repetition_penalty": 1.05,
    "use_cache": True,
    "seed": 42,
    "eos_token_id": 151645,
    "pad_token_id": 151643,
}
RANDOM_SEED = 42
MAX_TOTAL_TOKENS = 4096
GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS = (
    "holdout_rag_001",
    "holdout_agent_001",
    "holdout_lora_001",
    "holdout_wifi_001",
)
PRIMARY_HOLDOUT_POLICY = "untouched_32_samples"
SECONDARY_HOLDOUT_POLICY = "all_36_samples"
HOLDOUT_SCORING_POLICY = {
    "primary_sample_count": 32,
    "primary_excludes_generation_calibration_samples": True,
    "secondary_sample_count": 36,
    "exposed_sample_ids": list(GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS),
}
SMOKE_SAMPLE_IDS = (
    "holdout_rag_001",
    "holdout_agent_001",
    "holdout_lora_001",
    "holdout_wifi_001",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def adapter_weights_sha256() -> str:
    return sha256_file(ADAPTER_PATH / "adapter_model.safetensors")


def sha256_json(payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_frozen_inputs(
    *,
    data_paths: dict[str, Path] | None = None,
    manifest_paths: Iterable[Path] | None = None,
) -> list[str]:
    """Return all freeze errors; callers must stop before model loading on any error."""
    paths = data_paths or {
        "coverage": COVERAGE_PATH,
        "holdout": HOLDOUT_PATH,
        "training": TRAIN_PATH,
    }
    manifests = tuple(
        (COVERAGE_MANIFEST_PATH, HOLDOUT_MANIFEST_PATH)
        if manifest_paths is None
        else manifest_paths
    )
    errors: list[str] = []
    for name, expected in FROZEN_HASHES.items():
        path = paths.get(name)
        if path is None or not path.is_file():
            errors.append(f"{name}: frozen file missing")
            continue
        actual = sha256_file(path)
        if actual != expected:
            errors.append(f"{name}: SHA-256 mismatch (expected={expected}, actual={actual})")

    for path in manifests:
        try:
            manifest = _read_json(path)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            errors.append(f"{path.name}: manifest unreadable: {type(exc).__name__}")
            continue
        if not isinstance(manifest, dict):
            errors.append(f"{path.name}: manifest must be a JSON object")
            continue
        if manifest.get("status") != FREEZE_STATUS:
            errors.append(f"{path.name}: status mismatch")
        if manifest.get("approval") != FREEZE_APPROVAL:
            errors.append(f"{path.name}: approval mismatch")
        policy = manifest.get("evaluation_policy")
        if not isinstance(policy, dict):
            errors.append(f"{path.name}: evaluation_policy missing")
        else:
            for key, expected in REQUIRED_POLICY.items():
                if policy.get(key) is not expected:
                    errors.append(f"{path.name}: evaluation_policy.{key} mismatch")
        expected_dataset = FROZEN_HASHES["coverage" if "coverage" in path.name else "holdout"]
        if manifest.get("dataset_sha256") != expected_dataset:
            errors.append(f"{path.name}: dataset_sha256 mismatch")
        if manifest.get("train_sha256") != FROZEN_HASHES["training"]:
            errors.append(f"{path.name}: train_sha256 mismatch")
    return errors


def load_generation_config(path: Path = GENERATION_CONFIG_PATH) -> dict[str, Any]:
    payload = _read_json(path)
    if payload != GENERATION_CONFIG:
        raise ValueError("generation config does not match the frozen V2.0.3 contract")
    return payload


def load_adapter_config(path: Path = ADAPTER_PATH / "adapter_config.json") -> dict[str, Any]:
    payload = _read_json(path)
    if not isinstance(payload, dict):
        raise ValueError("adapter_config.json must contain a JSON object")
    return payload


def adapter_config_errors(config: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in ("base_model_name_or_path", "r", "lora_alpha", "lora_dropout"):
        if config.get(key) != EXPECTED_ADAPTER[key]:
            errors.append(f"adapter {key} mismatch")
    targets = config.get("target_modules")
    if not isinstance(targets, list) or set(targets) != EXPECTED_ADAPTER["target_modules"]:
        errors.append("adapter target_modules mismatch")
    if config.get("peft_type") != "LORA" or config.get("task_type") != "CAUSAL_LM":
        errors.append("adapter PEFT/task type mismatch")
    return errors


def model_load_plan(variant: str) -> tuple[str, ...]:
    """Describe the isolated load sequence without importing ML dependencies."""
    if variant == "base":
        return ("AutoModelForCausalLM.from_pretrained(base_model)",)
    if variant == "lora":
        return (
            "AutoModelForCausalLM.from_pretrained(base_model)",
            "PeftModel.from_pretrained(base_model, adapter)",
        )
    raise ValueError(f"unknown variant: {variant}")
