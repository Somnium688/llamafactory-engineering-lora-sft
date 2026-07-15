"""Collect a privacy-conscious environment snapshot for reproducibility."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect project environment information as JSON.")
    parser.add_argument("--output", type=Path, help="Optional JSON output path.")
    return parser.parse_args()


def run_command(command: list[str], *, cwd: Path = PROJECT_ROOT) -> str:
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        return "not available"
    return result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else "not available"


def package_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def collect_torch_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "version": package_version("torch"),
        "cuda_available": False,
        "cuda_runtime": "not available",
        "gpu_name": "not available through PyTorch",
    }
    try:
        import torch
    except Exception as exc:  # Import failures should be reported, not crash collection.
        info["import_status"] = f"unavailable ({type(exc).__name__})"
        return info

    info["version"] = torch.__version__
    info["cuda_available"] = bool(torch.cuda.is_available())
    info["cuda_runtime"] = torch.version.cuda or "not available"
    info["import_status"] = "ok"
    if info["cuda_available"]:
        try:
            info["gpu_name"] = torch.cuda.get_device_name(0)
        except Exception as exc:
            info["gpu_name"] = f"unavailable ({type(exc).__name__})"
    return info


def collect_environment() -> dict[str, Any]:
    llama_commit = run_command(["git", "-C", "LLaMA-Factory", "rev-parse", "HEAD"])
    if llama_commit == "not available":
        llama_commit = run_command(["git", "rev-parse", ":LLaMA-Factory"])

    return {
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "operating_system": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "python_version": platform.python_version(),
        "git_version": run_command(["git", "--version"]),
        "repository_commit": run_command(["git", "rev-parse", "HEAD"]),
        "llama_factory_commit": llama_commit,
        "torch": collect_torch_info(),
        "packages": {
            "transformers": package_version("transformers"),
            "peft": package_version("peft"),
            "datasets": package_version("datasets"),
            "tokenizers": package_version("tokenizers"),
        },
    }


def main() -> int:
    args = parse_args()
    environment = collect_environment()
    payload = json.dumps(environment, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
        print("Environment JSON written successfully.")
    else:
        sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

