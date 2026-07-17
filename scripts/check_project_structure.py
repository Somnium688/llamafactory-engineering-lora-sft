"""Run lightweight repository structure and reproducibility checks."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PERSONAL_PATH_MARKERS = (
    "C:" + "\\Us" + "ers\\",
    "C:" + "/Us" + "ers/",
    "file:" + "///",
)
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


def inference_runs_are_ignored() -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "--quiet", "runs/v2_0_3/reproducibility-check.jsonl"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
    )
    return result.returncode == 0


def file_does_not_contain_any(path: Path, forbidden_texts: tuple[str, ...]) -> bool:
    if not path.is_file():
        return False
    text = path.read_text(encoding="utf-8").casefold()
    return all(forbidden.casefold() not in text for forbidden in forbidden_texts)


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
        (
            "V2.0.3 generation config exists",
            lambda: (PROJECT_ROOT / "configs/evaluation/generation_v2_0_3.json").is_file(),
        ),
        (
            "V2.0.3 prompt builder exists",
            lambda: (PROJECT_ROOT / "src/evaluation/prompt_builder.py").is_file(),
        ),
        (
            "V2.0.3 preflight exists",
            lambda: (PROJECT_ROOT / "scripts/preflight_v2_0_3.py").is_file(),
        ),
        (
            "V2.0.3 inference entry exists",
            lambda: (PROJECT_ROOT / "scripts/run_model_inference.py").is_file(),
        ),
        (
            "V2.0.3 fairness checker exists",
            lambda: (PROJECT_ROOT / "scripts/check_inference_fairness.py").is_file(),
        ),
        (
            "V2.0.3 smoke runner exists",
            lambda: (PROJECT_ROOT / "scripts/run_smoke_test_v2_0_3.py").is_file(),
        ),
        (
            "V2.0.3 length gate runner exists",
            lambda: (PROJECT_ROOT / "scripts/run_length_gate_v2_0_3.py").is_file(),
        ),
        (
            "V2.0.3 full inference runner exists",
            lambda: (PROJECT_ROOT / "scripts/run_full_inference_v2_0_3.py").is_file(),
        ),
        (
            "V2.0.3 blind pair builder exists",
            lambda: (PROJECT_ROOT / "scripts/build_blind_pairs.py").is_file(),
        ),
        (
            "V2.0.3 raw inference freezer exists",
            lambda: (PROJECT_ROOT / "scripts/freeze_raw_inference.py").is_file(),
        ),
        (
            "V2.0.3b-1 length diagnostics exists",
            lambda: (PROJECT_ROOT / "scripts/diagnose_length_gate.py").is_file(),
        ),
        (
            "V2.0.3b-1 diagnostics JSON exists",
            lambda: (PROJECT_ROOT / "reports/v2_0_3/length_gate_diagnostics.json").is_file(),
        ),
        (
            "V2.0.3b-1 diagnostics report exists",
            lambda: (PROJECT_ROOT / "docs/v2_0_3b_1_length_diagnostics.md").is_file(),
        ),
        (
            "V2.0.3b-2 final calibration runner exists",
            lambda: (PROJECT_ROOT / "scripts/run_final_calibration_gate_v2_0_3.py").is_file(),
        ),
        (
            "V2.0.3b-2 full repetition diagnostics exists",
            lambda: (PROJECT_ROOT / "scripts/diagnose_full_inference_repetition.py").is_file(),
        ),
        (
            "V2.0.3b-2 final report exists",
            lambda: (PROJECT_ROOT / "docs/v2_0_3b_2_final_generation_and_inference_report.md").is_file(),
        ),
        (
            "V2.0.3b-2 raw inference manifest exists",
            lambda: (PROJECT_ROOT / "reports/v2_0_3/raw_inference_manifest.json").is_file(),
        ),
        (
            "V2.0.3c rule scorer exists",
            lambda: (PROJECT_ROOT / "src/evaluation/rule_scorer.py").is_file(),
        ),
        (
            "V2.0.3c frozen output scorer exists",
            lambda: (PROJECT_ROOT / "scripts/score_frozen_outputs.py").is_file(),
        ),
        (
            "V2.0.3c paired comparison exists",
            lambda: (PROJECT_ROOT / "scripts/compare_rule_scores.py").is_file(),
        ),
        (
            "V2.0.3c blind review builder exists",
            lambda: (PROJECT_ROOT / "scripts/build_blind_review_app.py").is_file(),
        ),
        (
            "V2.0.3c human review importer exists",
            lambda: (PROJECT_ROOT / "scripts/import_human_review.py").is_file(),
        ),
        (
            "V2.0.3c rule scoring report exists",
            lambda: (PROJECT_ROOT / "docs/v2_0_3c_rule_scoring_report.md").is_file(),
        ),
        (
            "V2.0.3c human review guide exists",
            lambda: (PROJECT_ROOT / "docs/v2_0_3c_human_review_guide.md").is_file(),
        ),
        (
            "V2.0.3c blind review page exists",
            lambda: (PROJECT_ROOT / "reports/v2_0_3/human_review/blind_primary_holdout.html").is_file(),
        ),
        (
            "V2.0.3c review template exists",
            lambda: (PROJECT_ROOT / "reports/v2_0_3/human_review/review_template.csv").is_file(),
        ),
        (
            "V2.0.3 preflight JSON exists",
            lambda: (PROJECT_ROOT / "reports/v2_0_3/preflight.json").is_file(),
        ),
        (
            "V2.0.3 preflight Markdown exists",
            lambda: (PROJECT_ROOT / "reports/v2_0_3/preflight.md").is_file(),
        ),
        (
            "V2.0.3 report exists",
            lambda: (PROJECT_ROOT / "docs/v2_0_3a_inference_preflight_report.md").is_file(),
        ),
        ("baseline evidence directory exists", lambda: (PROJECT_ROOT / "reports/baseline_v1").is_dir()),
        (
            "V2.1 baseline registry exists",
            lambda: (PROJECT_ROOT / "reports/v2_1/baseline_registry.json").is_file(),
        ),
        (
            "V2.1 experiment registry exists",
            lambda: (PROJECT_ROOT / "configs/experiments/v2_1_experiments.yaml").is_file(),
        ),
        (
            "V2.1 Holdout V3 draft exists",
            lambda: (PROJECT_ROOT / "data/evaluation/engineering_eval_holdout_v3_draft.json").is_file(),
        ),
        (
            "V2.1 Holdout V3 validator exists",
            lambda: (PROJECT_ROOT / "scripts/validate_holdout_v3.py").is_file(),
        ),
        (
            "V2.1 training data spec exists",
            lambda: (PROJECT_ROOT / "docs/v2_1_training_data_spec.md").is_file(),
        ),
        (
            "V2.1 baseline and experiment plan exists",
            lambda: (PROJECT_ROOT / "docs/v2_1_0_baseline_and_experiment_plan.md").is_file(),
        ),
        ("outputs are ignored by Git", outputs_are_ignored),
        ("V2.0.3 inference runs are ignored by Git", inference_runs_are_ignored),
        (
            "convert_dataset.py has no personal absolute path",
            lambda: file_does_not_contain_any(
                PROJECT_ROOT / "scripts/convert_dataset.py", PERSONAL_PATH_MARKERS
            ),
        ),
        (
            "README has no personal absolute path",
            lambda: file_does_not_contain_any(
                PROJECT_ROOT / "README.md", PERSONAL_PATH_MARKERS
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
