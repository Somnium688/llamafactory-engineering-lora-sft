#!/usr/bin/env python3
"""Fail-closed environment and artifact preflight for V2.0.3 inference."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.inference_contract import (
    ADAPTER_PATH,
    ADAPTER_RELATIVE_PATH,
    BASE_MODEL_ID,
    COVERAGE_PATH,
    FROZEN_HASHES,
    GENERATION_CONFIG_PATH,
    HOLDOUT_PATH,
    PROJECT_ROOT,
    TRAIN_PATH,
    adapter_config_errors,
    load_adapter_config,
    load_generation_config,
    sha256_file,
    validate_frozen_inputs,
)


REPORT_DIR = PROJECT_ROOT / "reports/v2_0_3"
JSON_REPORT = REPORT_DIR / "preflight.json"
MARKDOWN_REPORT = REPORT_DIR / "preflight.md"


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _safe_hash(path: Path) -> str | None:
    try:
        return sha256_file(path)
    except OSError:
        return None


def _git_value(args: list[str], cwd: Path, *, safe_directory: bool = False) -> str | None:
    command = ["git"]
    if safe_directory:
        command.extend(["-c", f"safe.directory={cwd.as_posix()}"])
    command.extend(args)
    try:
        result = subprocess.run(command, cwd=cwd, check=False, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else None


def _cache_roots() -> list[Path]:
    roots: list[Path] = []
    for variable in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        value = os.environ.get(variable)
        if value:
            roots.append(Path(value).expanduser())
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(Path(hf_home).expanduser() / "hub")
    user_home = Path(os.environ.get("USERPROFILE") or Path.home())
    roots.append(user_home / ".cache/huggingface/hub")
    unique: list[Path] = []
    for root in roots:
        resolved = root.resolve(strict=False)
        if resolved not in unique:
            unique.append(resolved)
    return unique


def find_local_model_snapshot(model_id: str = BASE_MODEL_ID, cache_roots: list[Path] | None = None) -> Path | None:
    """Locate a plausibly complete local snapshot without contacting the network."""
    cache_name = "models--" + "--".join(model_id.split("/"))
    for root in cache_roots or _cache_roots():
        model_root = root / cache_name
        snapshots = model_root / "snapshots"
        candidates: list[Path] = []
        ref = model_root / "refs/main"
        if ref.is_file():
            try:
                revision = ref.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeError):
                revision = ""
            if revision:
                candidates.append(snapshots / revision)
        if snapshots.is_dir():
            candidates.extend(path for path in snapshots.iterdir() if path.is_dir())
        for candidate in candidates:
            has_config = (candidate / "config.json").is_file()
            has_tokenizer = any((candidate / name).is_file() for name in ("tokenizer.json", "tokenizer_config.json"))
            has_weights = any(candidate.glob("*.safetensors")) or any(candidate.glob("pytorch_model*.bin"))
            if has_config and has_tokenizer and has_weights:
                return candidate
    return None


def _torch_environment() -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    result: dict[str, Any] = {
        "version": _package_version("torch"),
        "cuda_available": False,
        "cuda_runtime": None,
        "gpu_name": None,
        "gpu_memory_free_bytes": None,
        "gpu_memory_total_bytes": None,
        "imports": {},
    }
    try:
        import torch
    except Exception as exc:  # dependency/binary errors must be reported, not hidden
        errors.append(f"torch import failed: {type(exc).__name__}: {exc}")
        result["imports"]["torch"] = "error"
        return result, errors
    result["imports"]["torch"] = "ok"
    result["cuda_available"] = bool(torch.cuda.is_available())
    result["cuda_runtime"] = torch.version.cuda
    if result["cuda_available"]:
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            result["gpu_name"] = torch.cuda.get_device_name(0)
            result["gpu_memory_free_bytes"] = int(free_bytes)
            result["gpu_memory_total_bytes"] = int(total_bytes)
        except Exception as exc:
            errors.append(f"CUDA inspection failed: {type(exc).__name__}: {exc}")
    return result, errors


def _ml_imports() -> tuple[dict[str, str], list[str]]:
    statuses: dict[str, str] = {}
    errors: list[str] = []
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F401
    except Exception as exc:
        statuses["AutoModelForCausalLM"] = "error"
        statuses["AutoTokenizer"] = "error"
        errors.append(f"transformers class import failed: {type(exc).__name__}: {exc}")
    else:
        statuses["AutoModelForCausalLM"] = "ok"
        statuses["AutoTokenizer"] = "ok"
    try:
        from peft import PeftModel  # noqa: F401
    except Exception as exc:
        statuses["PeftModel"] = "error"
        errors.append(f"PeftModel import failed: {type(exc).__name__}: {exc}")
    else:
        statuses["PeftModel"] = "ok"
    return statuses, errors


def collect_preflight() -> dict[str, Any]:
    frozen_errors = validate_frozen_inputs()
    hashes = {
        "coverage": {"expected": FROZEN_HASHES["coverage"], "actual": _safe_hash(COVERAGE_PATH)},
        "holdout": {"expected": FROZEN_HASHES["holdout"], "actual": _safe_hash(HOLDOUT_PATH)},
        "training": {"expected": FROZEN_HASHES["training"], "actual": _safe_hash(TRAIN_PATH)},
    }
    base: dict[str, Any] = {
        "model_id": BASE_MODEL_ID,
        "local_files_only": True,
        "cache_status": "not_checked_due_to_frozen_input_error" if frozen_errors else None,
        "snapshot_revision": None,
    }
    adapter: dict[str, Any] = {
        "path": ADAPTER_RELATIVE_PATH.as_posix(),
        "exists": False,
        "weights_sha256": None,
        "config": None,
        "config_errors": [],
        "load_status": "not_attempted_preflight_only",
    }
    payload: dict[str, Any] = {
        "schema_version": "v2_0_3a",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "frozen_input_mismatch" if frozen_errors else "checking",
        "frozen_inputs": {"status": "fail" if frozen_errors else "pass", "hashes": hashes, "errors": frozen_errors},
        "environment": {},
        "repository": {},
        "base_model": base,
        "adapter": adapter,
        "generation_config": None,
        "errors": list(frozen_errors),
    }
    if frozen_errors:
        return payload

    torch_info, torch_errors = _torch_environment()
    imports, import_errors = _ml_imports()
    payload["environment"] = {
        "operating_system": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "python_version": platform.python_version(),
        "packages": {
            "torch": _package_version("torch"),
            "transformers": _package_version("transformers"),
            "peft": _package_version("peft"),
            "tokenizers": _package_version("tokenizers"),
        },
        "torch": torch_info,
        "required_class_imports": imports,
    }
    llama_factory = PROJECT_ROOT / "LLaMA-Factory"
    payload["repository"] = {
        "root_commit": _git_value(["rev-parse", "HEAD"], PROJECT_ROOT),
        "root_tag": _git_value(["describe", "--tags", "--always"], PROJECT_ROOT),
        "llama_factory_commit": _git_value(["rev-parse", "HEAD"], llama_factory, safe_directory=True),
        "llama_factory_tag": _git_value(["describe", "--tags", "--always"], llama_factory, safe_directory=True),
    }

    snapshot = find_local_model_snapshot()
    if snapshot is None:
        base["cache_status"] = "model_cache_missing"
    else:
        base["cache_status"] = "available_local_cache"
        base["snapshot_revision"] = snapshot.name

    config_path = ADAPTER_PATH / "adapter_config.json"
    weights_path = ADAPTER_PATH / "adapter_model.safetensors"
    adapter["exists"] = config_path.is_file() and weights_path.is_file()
    if adapter["exists"]:
        try:
            config = load_adapter_config(config_path)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            adapter["config_errors"] = [f"adapter config unreadable: {type(exc).__name__}"]
        else:
            adapter["config_errors"] = adapter_config_errors(config)
            adapter["config"] = {
                "base_model_name_or_path": config.get("base_model_name_or_path"),
                "r": config.get("r"),
                "lora_alpha": config.get("lora_alpha"),
                "lora_dropout": config.get("lora_dropout"),
                "target_modules": sorted(config.get("target_modules", [])),
            }
            adapter["weights_sha256"] = sha256_file(weights_path)
    else:
        adapter["config_errors"] = ["fixed adapter config or weights missing"]

    try:
        payload["generation_config"] = load_generation_config()
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        payload["errors"].append(f"generation config invalid: {type(exc).__name__}: {exc}")

    payload["errors"].extend(torch_errors + import_errors + adapter["config_errors"])
    if base["cache_status"] == "model_cache_missing":
        payload["errors"].append("model_cache_missing")
        payload["status"] = "model_cache_missing"
    elif not adapter["exists"] or adapter["config_errors"]:
        payload["status"] = "adapter_invalid"
    elif payload["errors"]:
        payload["status"] = "dependency_error"
    else:
        payload["status"] = "pass"
    return payload


def _gib(value: Any) -> str:
    return "not available" if value is None else f"{int(value) / (1024 ** 3):.2f} GiB"


def write_reports(payload: dict[str, Any], json_path: Path = JSON_REPORT, md_path: Path = MARKDOWN_REPORT) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    env = payload.get("environment", {})
    torch_info = env.get("torch", {})
    adapter = payload.get("adapter", {})
    lines = [
        "# V2.0.3 环境预检",
        "",
        f"- 总状态：`{payload['status']}`",
        f"- 冻结输入：`{payload['frozen_inputs']['status']}`",
        f"- 操作系统：`{env.get('operating_system', {}).get('system', 'not checked')}`",
        f"- Python：`{env.get('python_version', 'not checked')}`",
        f"- PyTorch：`{env.get('packages', {}).get('torch', 'not checked')}`",
        f"- CUDA 可用：`{torch_info.get('cuda_available', 'not checked')}`",
        f"- CUDA runtime：`{torch_info.get('cuda_runtime', 'not checked')}`",
        f"- GPU：`{torch_info.get('gpu_name', 'not available')}`",
        f"- 可用/总显存：`{_gib(torch_info.get('gpu_memory_free_bytes'))}` / `{_gib(torch_info.get('gpu_memory_total_bytes'))}`",
        f"- Base 本地缓存：`{payload['base_model']['cache_status']}`",
        f"- Adapter：`{'valid' if adapter.get('exists') and not adapter.get('config_errors') else 'invalid'}`",
        f"- Adapter 权重 SHA-256：`{adapter.get('weights_sha256') or 'not available'}`",
        "",
        "报告只保存固定模型标识、仓库相对路径和缓存 revision，不保存用户主目录等敏感绝对路径。",
    ]
    if payload.get("errors"):
        lines.extend(["", "## 阻断项", ""] + [f"- {error}" for error in payload["errors"]])
    if payload["status"] == "model_cache_missing":
        lines.extend([
            "",
            "## 人工下载方案（本次未执行）",
            "",
            "在用户确认联网并选择缓存目录后，可人工执行：",
            "",
            "```powershell",
            "huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct",
            "```",
        ])
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-output", type=Path, default=JSON_REPORT)
    parser.add_argument("--markdown-output", type=Path, default=MARKDOWN_REPORT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = collect_preflight()
    write_reports(payload, args.json_output, args.markdown_output)
    print(f"status={payload['status']}")
    print(f"frozen_inputs={payload['frozen_inputs']['status']}")
    if payload["status"] != "frozen_input_mismatch":
        print(f"cuda_available={payload['environment']['torch']['cuda_available']}")
        print(f"base_cache={payload['base_model']['cache_status']}")
        print(f"adapter_valid={payload['adapter']['exists'] and not payload['adapter']['config_errors']}")
    for error in payload.get("errors", []):
        print(f"[FAIL] {error}", file=sys.stderr)
    return 0 if payload["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
