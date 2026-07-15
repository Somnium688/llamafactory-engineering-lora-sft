"""Run lightweight repository structure and reproducibility checks."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OLD_USER_PATH = "C:" + "\\Users" + "\\Dream"
OLD_PROJECT_PATH = OLD_USER_PATH + "\\Desktop" + "\\llm_lora_finetune_project"


def outputs_are_ignored() -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "--quiet", "outputs/reproducibility-check.tmp"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
    )
    return result.returncode == 0


def file_does_not_contain(path: Path, forbidden_text: str) -> bool:
    return path.is_file() and forbidden_text.casefold() not in path.read_text(encoding="utf-8").casefold()


def main() -> int:
    checks: list[tuple[str, Callable[[], bool]]] = [
        (".gitmodules exists", lambda: (PROJECT_ROOT / ".gitmodules").is_file()),
        ("LLaMA-Factory directory exists", lambda: (PROJECT_ROOT / "LLaMA-Factory").is_dir()),
        (
            "training YAML exists",
            lambda: (PROJECT_ROOT / "configs/qwen25_05b_lora_sft.yaml").is_file(),
        ),
        (
            "inference YAML exists",
            lambda: (PROJECT_ROOT / "configs/qwen25_05b_lora_infer.yaml").is_file(),
        ),
        (
            "engineering_train.json exists",
            lambda: (PROJECT_ROOT / "data/engineering_train.json").is_file(),
        ),
        (
            "engineering_eval.json exists",
            lambda: (PROJECT_ROOT / "data/engineering_eval.json").is_file(),
        ),
        (
            "engineering_eval_with_keywords.json exists",
            lambda: (PROJECT_ROOT / "data/engineering_eval_with_keywords.json").is_file(),
        ),
        ("baseline evidence directory exists", lambda: (PROJECT_ROOT / "reports/baseline_v1").is_dir()),
        ("outputs are ignored by Git", outputs_are_ignored),
        (
            "convert_dataset.py has no old user path",
            lambda: file_does_not_contain(
                PROJECT_ROOT / "scripts/convert_dataset.py", OLD_USER_PATH
            ),
        ),
        (
            "README has no old project absolute path",
            lambda: file_does_not_contain(
                PROJECT_ROOT / "README.md", OLD_PROJECT_PATH
            ),
        ),
    ]

    failed = 0
    for name, check in checks:
        try:
            passed = bool(check())
        except Exception as exc:
            passed = False
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"[{'PASS' if passed else 'FAIL'}] {name}")
        failed += int(not passed)

    print(f"Summary: {len(checks) - failed}/{len(checks)} checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
