"""Run lightweight repository structure and reproducibility checks."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OLD_USER_PATH = "C:" + "\\Users" + "\\Dream"
OLD_PROJECT_PATH = OLD_USER_PATH + "\\Desktop" + "\\llm_lora_finetune_project"
V1_HASHES = {
    "data/engineering_eval.json": "271d5a403c8b4b0c2b56e56472cedade38ac1f58ff89e439d110829eae0d5795",
    "data/engineering_eval_with_keywords.json": "e47206e9050756b871ba7bcf1db7c6e3b04a709134434a1b7b5c2bddb8c9120e",
}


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


def file_has_sha256(path: Path, expected: str) -> bool:
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected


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
        *[
            (
                f"{relative_path} V1 hash unchanged",
                lambda relative_path=relative_path, expected=expected: file_has_sha256(
                    PROJECT_ROOT / relative_path, expected
                ),
            )
            for relative_path, expected in V1_HASHES.items()
        ],
        (
            "V2 rubric dataset exists",
            lambda: (PROJECT_ROOT / "data/evaluation/engineering_test_v2.json").is_file(),
        ),
        (
            "V2 Alpaca view exists",
            lambda: (PROJECT_ROOT / "data/evaluation/engineering_test_v2_alpaca.json").is_file(),
        ),
        (
            "V2 manifest exists",
            lambda: (PROJECT_ROOT / "data/evaluation/engineering_test_v2_manifest.json").is_file(),
        ),
        (
            "V2 audit report exists",
            lambda: (PROJECT_ROOT / "reports/eval_v2/dataset_audit.md").is_file(),
        ),
        (
            "V2 manual review exists",
            lambda: (PROJECT_ROOT / "docs/eval_v2_manual_review.md").is_file(),
        ),
        (
            "V2 coverage evaluation set exists",
            lambda: (PROJECT_ROOT / "data/evaluation/engineering_eval_coverage_v2.json").is_file(),
        ),
        (
            "V2 holdout evaluation set exists",
            lambda: (PROJECT_ROOT / "data/evaluation/engineering_eval_holdout_v2.json").is_file(),
        ),
        (
            "V2 dual evaluation summary exists",
            lambda: (PROJECT_ROOT / "reports/eval_v2_final/dual_eval_summary.md").is_file(),
        ),
        (
            "V2 final review exists",
            lambda: (PROJECT_ROOT / "docs/eval_v2_final_review.md").is_file(),
        ),
        (
            "V2.0.2c final review report exists",
            lambda: (PROJECT_ROOT / "docs/v2_0_2c_final_review_report.md").is_file(),
        ),
        (
            "V2.0.2d scoring calibration report exists",
            lambda: (PROJECT_ROOT / "docs/v2_0_2d_scoring_calibration_report.md").is_file(),
        ),
        (
            "V2.0.2e evaluation freeze report exists",
            lambda: (PROJECT_ROOT / "docs/v2_0_2e_eval_freeze_report.md").is_file(),
        ),
        (
            "V2.0.2d paraphrase fixture exists",
            lambda: (PROJECT_ROOT / "tests/fixtures/rubric_paraphrase_cases.json").is_file(),
        ),
        (
            "V2.0.2d single-expression review exists",
            lambda: (PROJECT_ROOT / "reports/eval_v2_final/single_expression_concepts.csv").is_file(),
        ),
        (
            "V2 coverage manifest exists",
            lambda: (PROJECT_ROOT / "data/evaluation/engineering_eval_coverage_v2_manifest.json").is_file(),
        ),
        (
            "V2 holdout manifest exists",
            lambda: (PROJECT_ROOT / "data/evaluation/engineering_eval_holdout_v2_manifest.json").is_file(),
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
