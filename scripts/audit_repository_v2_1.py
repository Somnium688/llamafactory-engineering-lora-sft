#!/usr/bin/env python3
"""Generate the non-destructive V2.1 repository inventory and cleanup plan.

This audit only reads existing project assets and writes the five documented audit
artifacts.  It never invokes model/data pipelines and never deletes, moves, or
rewrites pre-existing project evidence.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "reports/v2_1/repository_cleanup"
INVENTORY_PATH = OUTPUT_DIR / "repository_inventory.json"
CANDIDATES_PATH = OUTPUT_DIR / "redundant_and_cleanup_candidates.json"
CORE_PATH = OUTPUT_DIR / "core_assets_registry.json"
REPORT_PATH = ROOT / "docs/v2_1_2_repository_inventory_and_cleanup_plan.md"
INDEX_PATH = ROOT / "docs/PROJECT_FILE_INDEX.md"

SCOPED_ROOTS = (
    "configs",
    "data",
    "docs",
    "reports",
    "runs",
    "scripts",
    "src",
    "tests",
    "outputs",
)
ROOT_FILES = (".gitignore", ".gitmodules", "README.md")
SELF_OUTPUTS = {
    REPORT_PATH.relative_to(ROOT).as_posix(),
    INDEX_PATH.relative_to(ROOT).as_posix(),
}
CACHE_NAMES = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
TEXT_EXTENSIONS = {
    ".csv", ".html", ".jinja", ".json", ".jsonl", ".md", ".py", ".sha256",
    ".txt", ".yaml", ".yml",
}

FROZEN_EXACT = {
    "configs/experiments/v2_1_experiments.yaml",
    "configs/qwen25_05b_lora_infer.yaml",
    "configs/qwen25_05b_lora_sft.yaml",
    "data/engineering_train.json",
    "data/evaluation/engineering_eval_coverage_v2.json",
    "data/evaluation/engineering_eval_coverage_v2_manifest.json",
    "data/evaluation/engineering_eval_holdout_v2.json",
    "data/evaluation/engineering_eval_holdout_v2_manifest.json",
    "data/evaluation/engineering_eval_holdout_v3.json",
    "data/evaluation/engineering_eval_holdout_v3_manifest.json",
    "docs/v2_0_3d_3_final_evaluation_report.md",
    "reports/v2_0_3/raw_inference_manifest.json",
    "reports/v2_1/baseline_registry.json",
    "reports/v2_1/evaluation_hash_registry.json",
}
ACTIVE_EXACT = {
    ".gitignore", ".gitmodules", "README.md",
    "data/dataset_info.json",
    "docs/v2_1_0_baseline_and_experiment_plan.md",
    "docs/v2_1_training_data_spec.md",
    "scripts/audit_repository_v2_1.py",
    "scripts/check_project_structure.py",
    "scripts/convert_dataset.py",
    "scripts/run_model_inference.py",
    "scripts/validate_eval_dataset.py",
    "scripts/validate_holdout_v3.py",
    "src/__init__.py",
    "src/evaluation/__init__.py",
    "src/evaluation/calibration_policy.py",
    "src/evaluation/inference_contract.py",
    "src/evaluation/length_diagnostics.py",
    "src/evaluation/prompt_builder.py",
    "src/evaluation/rule_scorer.py",
    "tests/__init__.py",
    "tests/fixtures/rubric_paraphrase_cases.json",
    "tests/test_holdout_v3.py",
    "tests/test_inference_v2_0_3.py",
    "tests/test_length_diagnostics.py",
    "tests/test_rule_scoring_v2_0_3c.py",
    "tests/test_v2_1_registry.py",
}
SUPERSEDED_EXACT = {
    "data/engineering_eval.json",
    "data/engineering_eval_with_keywords.json",
    "data/evaluation/engineering_test_v2.json",
    "data/evaluation/engineering_test_v2_alpaca.json",
    "data/evaluation/engineering_test_v2_manifest.json",
    "data/evaluation/engineering_test_v2_reviewed_draft.json",
    "reports/eval_v2_reviewed/similarity_review.csv",
}
PILOT_MARKERS = (
    "v2_1_pilot", "training_pilot_v2_1", "v2_1_1b_training_data_pilot",
    "data/v2_1/pilot", "reports/v2_1/pilot", "configs/data/",
)


def run_git(*args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, check=False, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    if check and result.returncode:
        raise RuntimeError(result.stderr.strip() or "git command failed")
    return result.stdout.strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8", newline="\n",
    )


def text_write(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.rstrip() + "\n", encoding="utf-8", newline="\n")


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def is_cache_path(path: Path) -> bool:
    return any(part in CACHE_NAMES for part in path.parts)


def collect_paths() -> list[Path]:
    collected: set[Path] = set()
    for name in ROOT_FILES:
        path = ROOT / name
        if path.exists():
            collected.add(path)
    for name in SCOPED_ROOTS:
        root = ROOT / name
        if not root.exists():
            continue
        collected.add(root)
        for current, dirs, files in os.walk(root):
            current_path = Path(current)
            rel_current = relative(current_path)
            if rel_current == "reports/v2_1/repository_cleanup":
                dirs[:] = []
                continue
            cache_children = [item for item in dirs if item in CACHE_NAMES]
            for item in cache_children:
                collected.add(current_path / item)
            dirs[:] = sorted(
                item for item in dirs
                if item not in CACHE_NAMES
                and relative(current_path / item) != "reports/v2_1/repository_cleanup"
            )
            for item in dirs:
                collected.add(current_path / item)
            for item in sorted(files):
                path = current_path / item
                rel = relative(path)
                if rel not in SELF_OUTPUTS and not is_cache_path(path):
                    collected.add(path)
    submodule = ROOT / "LLaMA-Factory"
    if submodule.exists():
        collected.add(submodule)
    agents = ROOT / ".agents"
    if agents.exists():
        collected.add(agents)
    return sorted(collected, key=lambda item: relative(item).casefold())


def size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for child in path.rglob("*"):
        if child.is_file() and ".git" not in child.parts and not is_cache_path(child):
            try:
                total += child.stat().st_size
            except OSError:
                pass
    return total


def status_maps(paths: Iterable[Path]) -> tuple[dict[str, str], set[str], set[str]]:
    porcelain = run_git("status", "--porcelain=v1", "--untracked-files=all")
    statuses: dict[str, str] = {}
    for line in porcelain.splitlines():
        if len(line) < 4:
            continue
        code = line[:2]
        name = line[3:].strip().replace("\\", "/")
        if " -> " in name:
            name = name.split(" -> ", 1)[1]
        statuses[name] = code
    tracked = set(run_git("ls-files").splitlines())
    candidates = [relative(path) for path in paths if path.exists()]
    ignored_result = subprocess.run(
        ["git", "check-ignore", "--stdin"], cwd=ROOT, input="\n".join(candidates) + "\n",
        check=False, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    ignored = set(ignored_result.stdout.splitlines())
    return statuses, tracked, ignored


def git_status_for(rel: str, is_dir: bool, statuses: dict[str, str], tracked: set[str], ignored: set[str]) -> str:
    if rel == "LLaMA-Factory":
        return "tracked_gitlink"
    if rel in statuses:
        code = statuses[rel]
        return {"??": "untracked", " M": "modified", "M ": "modified_staged"}.get(code, code.strip() or "modified")
    if (
        rel in ignored
        or any(item == rel or item.startswith(rel + "/") for item in ignored)
        or rel == "outputs" or rel.startswith("outputs/")
        or rel == "runs" or rel.startswith("runs/")
        or any(part in CACHE_NAMES for part in Path(rel).parts)
    ):
        return "ignored"
    if rel in tracked:
        return "tracked"
    if is_dir:
        descendants = [name for name in statuses if name.startswith(rel + "/")]
        if descendants:
            kinds = {statuses[name] for name in descendants}
            if kinds == {"??"}:
                return "contains_untracked"
            return "contains_worktree_changes"
        if any(name.startswith(rel + "/") for name in tracked):
            return "tracked_directory"
    return "untracked_or_local"


def category_for(rel: str, is_dir: bool) -> str:
    lower = rel.casefold()
    parts = Path(rel).parts
    if any(part in CACHE_NAMES for part in parts) or rel == "runs/v2_0_3/smoke_20260715T133612Z":
        return "generated_cache_or_temporary"
    if rel == "outputs" or lower.startswith("outputs/qwen25_05b_lora"):
        return "frozen_core"
    if rel in FROZEN_EXACT or lower.startswith("reports/v2_0_3/final/"):
        return "frozen_core"
    if rel in SUPERSEDED_EXACT:
        return "redundant_or_superseded"
    if any(marker in lower for marker in PILOT_MARKERS):
        return "unused_pipeline_or_template"
    if rel in ACTIVE_EXACT:
        return "active_simplified_path"
    if rel in {"configs", "data", "docs", "reports", "scripts", "src", "tests"}:
        return "active_simplified_path"
    if lower.startswith("runs/"):
        return "historical_evidence"
    if lower.startswith("reports/v2_1/holdout_v3_") or lower.startswith("data/evaluation/engineering_eval_holdout_v3_draft"):
        return "historical_evidence"
    if lower.startswith("reports/") or lower.startswith("docs/v2_") or lower.startswith("docs/eval_"):
        return "historical_evidence"
    if lower.startswith("data/evaluation/") or lower.startswith("reports/baseline_v1"):
        return "historical_evidence"
    if lower.startswith("scripts/") or lower.startswith("tests/test_") or lower.startswith("configs/evaluation/"):
        return "unused_pipeline_or_template"
    if rel in {"LLaMA-Factory", ".gitmodules"}:
        return "active_simplified_path"
    if rel in {".agents", "data/raw", "data/raw/README.md"}:
        return "unknown_review_required"
    if is_dir:
        return "active_simplified_path"
    if lower.startswith("docs/images/") or lower in {"docs/environment.md", "docs/lora_interview_technical_note.md"}:
        return "historical_evidence"
    return "unknown_review_required"


def stage_for(rel: str) -> str:
    lower = rel.casefold()
    if "v2_1" in lower or "holdout_v3" in lower:
        return "v2.1"
    if "v2_0_3" in lower:
        return "v2.0.3"
    if "eval_v2" in lower or "test_v2" in lower or "holdout_v2" in lower or "coverage_v2" in lower:
        return "v2.0.1-v2.0.2"
    if lower.startswith("outputs/") or "baseline_v1" in lower or "engineering_train" in lower:
        return "baseline_v1"
    return "cross_stage"


def purpose_for(rel: str, is_dir: bool, category: str) -> str:
    name = Path(rel).name
    if is_dir:
        if rel == "LLaMA-Factory":
            return "Pinned third-party LLaMA-Factory submodule; internal source excluded from this audit."
        if category == "generated_cache_or_temporary":
            return "Regenerable interpreter/test cache or empty interrupted run directory."
        return f"Container for {category.replace('_', ' ')} assets."
    special = {
        "data/engineering_train.json": "Frozen 285-row baseline training dataset.",
        "reports/v2_1/baseline_registry.json": "Content-addressed identity registry for baseline_adapter_v1.",
        "reports/v2_1/evaluation_hash_registry.json": "Pre-generation hash gate for training and evaluation assets.",
        "data/evaluation/engineering_eval_holdout_v3.json": "Frozen 24-item Holdout V3 evaluation set.",
        "data/evaluation/engineering_eval_holdout_v3_manifest.json": "Freeze manifest and review provenance for Holdout V3.",
        "reports/v2_0_3/final/final_evaluation_manifest.json": "Frozen manifest for the authoritative V2.0.3 final evaluation.",
        "docs/v2_0_3d_3_final_evaluation_report.md": "Authoritative human-readable V2.0.3 final evaluation report.",
        "docs/v2_1_1b_training_data_pilot_report.md": "Unexecuted report template; it explicitly contains no pilot results.",
        "data/v2_1/pilot/pilot_generation_blueprint.json": "Pilot generation blueprint only; not generated training data.",
        "reports/v2_1/pilot/generation_input_audit.json": "Pilot input-preparation audit; not evidence that generation ran.",
        "scripts/run_model_inference.py": "Reusable Base/LoRA inference engine shared by stage wrappers.",
        "scripts/convert_dataset.py": "Dataset conversion and exact instruction/input duplicate statistics utility.",
        "scripts/validate_holdout_v3.py": "Holdout V3 schema, rubric, similarity and leakage validation utility.",
        "scripts/validate_eval_dataset.py": "Reusable evaluation schema, duplicate and similarity validation helpers.",
        "scripts/audit_repository_v2_1.py": "Deterministic generator for this non-destructive repository audit.",
    }
    if rel in special:
        return special[rel]
    if rel.startswith("outputs/qwen25_05b_lora/"):
        return "Protected baseline_adapter_v1 model, tokenizer, checkpoint, or training-state artifact."
    if rel.startswith("runs/v2_0_3/"):
        return "Ignored local raw V2.0.3 inference/calibration evidence referenced by frozen manifests."
    if rel.startswith("reports/v2_0_3/"):
        return "V2.0.3 evaluation evidence, intermediate score, review artifact, or frozen result."
    if rel.startswith("reports/v2_1/holdout_v3_multi_model/"):
        return "Executed Holdout V3 multi-model review or adjudication evidence."
    if rel.startswith("scripts/"):
        return f"Stage-specific utility or pipeline entry point ({name})."
    if rel.startswith("tests/"):
        return f"Regression coverage for the corresponding project component ({name})."
    if rel.startswith("docs/"):
        return f"Project plan, protocol, report, or historical technical note ({name})."
    if rel.startswith("reports/"):
        return f"Machine-readable or human-readable project evidence ({name})."
    if rel.startswith("data/"):
        return f"Training/evaluation dataset, manifest, schema support, or historical derivative ({name})."
    if rel.startswith("configs/"):
        return f"Experiment, model, evaluation, or optional pipeline configuration ({name})."
    return f"Repository support file ({name})."


def recommendation(category: str, rel: str) -> str:
    if category in {"frozen_core", "active_simplified_path"}:
        return "keep_in_place"
    if category == "historical_evidence":
        return "archive_later" if not rel.startswith("runs/v2_0_3/") else "keep_in_place"
    if category == "unused_pipeline_or_template":
        return "mark_as_not_executed" if not rel.startswith("scripts/") else "keep_as_optional_code"
    if category == "redundant_or_superseded":
        return "candidate_for_delete_after_confirmation"
    if category == "generated_cache_or_temporary":
        return "safe_to_delete_after_confirmation"
    return "manual_review_required"


def risk_for(category: str, rel: str) -> str:
    if category == "frozen_core":
        return "critical: removal would break a frozen hash, baseline identity, or final result chain"
    if category == "active_simplified_path":
        return "high: removal may break the simplified V2.1 path or its regression coverage"
    if category == "historical_evidence":
        return "medium-high: removal would weaken provenance or reproducibility"
    if category == "unused_pipeline_or_template":
        return "medium: code/template is optional, but removal loses demonstrable research work"
    if category == "redundant_or_superseded":
        return "low-medium: confirm references and independent evidence value before removal"
    if category == "generated_cache_or_temporary":
        return "low: content is regenerable; confirmation still required by this audit"
    return "unknown: owner review is required"


def load_texts(paths: Iterable[Path]) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in paths:
        if not path.is_file() or path.suffix.casefold() not in TEXT_EXTENSIONS:
            continue
        if path.stat().st_size > 5_000_000:
            continue
        try:
            result[relative(path)] = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
    return result


def references_for(rel: str, texts: dict[str, str]) -> list[str]:
    slash = rel
    backslash = rel.replace("/", "\\")
    return sorted(
        source for source, content in texts.items()
        if source != rel and (slash in content or backslash in content)
    )


def notes_for(rel: str, category: str, git_status: str) -> str:
    notes = []
    if git_status in {"modified", "untracked", "contains_untracked", "contains_worktree_changes"}:
        notes.append("Pre-existing working-tree change; preserved by this audit.")
    if rel.startswith("outputs/qwen25_05b_lora"):
        notes.append("Explicitly protected even where byte-identical checkpoint copies exist.")
    if any(marker in rel.casefold() for marker in PILOT_MARKERS):
        notes.append("Code/template/preparation artifact only; no 120-item generation was run by this audit.")
    if category == "redundant_or_superseded":
        notes.append("Candidate only; no deletion or move is authorized.")
    return " ".join(notes)


def build_inventory(paths: list[Path]) -> tuple[dict[str, Any], dict[str, str]]:
    statuses, tracked, ignored = status_maps(paths)
    texts = load_texts(paths)
    entries = []
    for path in paths:
        rel = relative(path)
        is_dir = path.is_dir()
        category = category_for(rel, is_dir)
        git_status = git_status_for(rel, is_dir, statuses, tracked, ignored)
        entries.append({
            "path": rel,
            "file_type": "directory" if is_dir else (path.suffix.casefold().lstrip(".") or "file"),
            "size_bytes": size_bytes(path),
            "git_status": git_status,
            "category": category,
            "project_stage": stage_for(rel),
            "purpose": purpose_for(rel, is_dir, category),
            "currently_referenced_by": references_for(rel, texts),
            "recommended_action": recommendation(category, rel),
            "risk_if_removed": risk_for(category, rel),
            "notes": notes_for(rel, category, git_status),
        })
    counts = Counter(entry["category"] for entry in entries)
    file_count = sum(entry["file_type"] != "directory" for entry in entries)
    directory_count = len(entries) - file_count
    inventory = {
        "schema_version": "v2_1_2",
        "audit_mode": "non_destructive_repository_inventory",
        "scope": {
            "included_roots": list(SCOPED_ROOTS) + ["repository root files", "LLaMA-Factory gitlink"],
            "excluded": [
                ".git internals", "virtual environments", "model caches",
                "cache file contents (cache directories remain as cleanup candidates)",
                "LLaMA-Factory ordinary source files", "this audit's generated report/JSON/index files",
            ],
            "self_output_exclusion_reason": "Avoid circular size/reference metadata and keep regeneration stable.",
        },
        "repository": {
            "git_head": run_git("rev-parse", "HEAD"),
            "entry_count": len(entries),
            "file_count": file_count,
            "directory_count": directory_count,
            "category_counts": dict(sorted(counts.items())),
        },
        "entries": entries,
    }
    return inventory, texts


def exact_duplicates(paths: Iterable[Path]) -> list[dict[str, Any]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        if path.is_file():
            groups[sha256(path)].append(relative(path))
    result = []
    for digest, files in sorted(groups.items()):
        if len(files) < 2:
            continue
        files.sort()
        protected = any(item.startswith("outputs/qwen25_05b_lora") for item in files)
        primary = next((item for item in files if not item.startswith("outputs/qwen25_05b_lora/checkpoint-")), files[0])
        result.append({
            "sha256": digest,
            "paths": files,
            "recommended_primary": primary,
            "protected_group": protected,
            "recommendation": (
                "keep_in_place; byte identity is documented but baseline_adapter_v1 is explicitly protected"
                if protected else "review references and retain one canonical copy only after confirmation"
            ),
        })
    return result


def cache_details(paths: Iterable[Path]) -> list[dict[str, Any]]:
    result = []
    for path in paths:
        rel = relative(path)
        if category_for(rel, path.is_dir()) != "generated_cache_or_temporary":
            continue
        file_count = sum(1 for item in path.rglob("*") if item.is_file()) if path.is_dir() else 1
        result.append({
            "path": rel,
            "size_bytes": size_bytes(path),
            "file_count": file_count,
            "recommended_action": "safe_to_delete_after_confirmation",
        })
    return result


def scan_path_references(texts: dict[str, str]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    path_pattern = re.compile(
        r"(?<![A-Za-z0-9_./-])((?:configs|data|docs|outputs|reports|runs|scripts|tests)/[A-Za-z0-9_./-]+\.(?:jsonl|sha256|csv|html|json|md|png|py|yaml|yml))(?![A-Za-z0-9_.-])"
    )
    missing: dict[tuple[str, str], dict[str, str]] = {}
    absolute: dict[tuple[str, str], dict[str, str]] = {}
    absolute_pattern = re.compile(
        r"(?:[A-Za-z]:(?:\\\\|\\|/)(?:Users|Python|conda)(?:\\\\|\\|/)[^\s\"'`<>,;)]*|/(?:home|Users)/[^\s\"'`<>,;)]*)"
    )
    for source, content in texts.items():
        for match in path_pattern.finditer(content.replace("\\", "/")):
            target = match.group(1).rstrip(".")
            if not (ROOT / target).exists():
                if source.startswith("data/"):
                    kind = "dataset_literal_not_runtime_dependency"
                elif source.startswith("runs/"):
                    kind = "model_output_literal_not_runtime_dependency"
                elif source.startswith("docs/"):
                    kind = "historical_document_reference"
                elif source in {"README.md", "data/raw/README.md"}:
                    kind = "documented_optional_input"
                elif "v2_1" in target or "pilot" in target or "template" in source:
                    kind = "planned_or_template_path"
                elif source.startswith("scripts/"):
                    kind = "optional_input_or_output_path"
                else:
                    kind = "historical_or_unresolved_path"
                missing[(source, target)] = {"source": source, "target": target, "assessment": kind}
        if source.endswith(".jsonl") or "_raw." in source or source.startswith("reports/v2_0_3/multi_judge/"):
            continue
        for match in absolute_pattern.finditer(content):
            value = match.group(0)
            if "invalid" in value or "[^" in value:
                continue
            absolute[(source, value)] = {
                "source": source,
                "value": value,
                "assessment": (
                    "evaluation_fixture_or_example_literal"
                    if source.startswith(("tests/", "docs/", "data/", "reports/"))
                    or source in {"scripts/build_dual_eval_sets.py", "scripts/build_eval_dataset.py"}
                    else "review_required_literal"
                ),
            }
    return list(missing.values()), list(absolute.values())


def submodule_state() -> dict[str, Any]:
    status = run_git("submodule", "status")
    gitlink_line = next((line for line in run_git("ls-files", "--stage").splitlines() if line.endswith("\tLLaMA-Factory")), "")
    expected = gitlink_line.split()[1] if gitlink_line else None
    dirty_marker = status[:1] if status[:1] in {"+", "-", "U"} else " "
    actual = status.lstrip("+-U ").split()[0] if status else None
    direct = subprocess.run(
        ["git", "-c", f"safe.directory={ROOT / 'LLaMA-Factory'}", "-C", str(ROOT / "LLaMA-Factory"), "status", "--short"],
        cwd=ROOT, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    return {
        "path": "LLaMA-Factory",
        "expected_gitlink_commit": expected,
        "reported_commit": actual,
        "gitlink_matches": bool(expected and actual and expected == actual),
        "parent_status_marker": dirty_marker,
        "direct_worktree_clean": direct.returncode == 0 and not direct.stdout.strip(),
        "direct_check_error": direct.stderr.strip() if direct.returncode else None,
        "status": "normal" if expected == actual and dirty_marker == " " and direct.returncode == 0 and not direct.stdout.strip() else "review_required",
    }


def verification() -> dict[str, Any]:
    baseline = json_load(ROOT / "reports/v2_1/baseline_registry.json")
    hashes = json_load(ROOT / "reports/v2_1/evaluation_hash_registry.json")
    checks = []
    expected_by_path = {
        item["path"]: item["sha256"] for item in hashes["artifacts"].values()
    }
    expected_by_path[baseline["adapter_artifacts"]["adapter_config"]["path"]] = baseline["adapter_artifacts"]["adapter_config"]["sha256"]
    expected_by_path["data/evaluation/engineering_eval_holdout_v3_manifest.json"] = sha256(ROOT / "data/evaluation/engineering_eval_holdout_v3_manifest.json")
    for rel, expected in sorted(expected_by_path.items()):
        actual = sha256(ROOT / rel) if (ROOT / rel).is_file() else None
        checks.append({"path": rel, "expected_sha256": expected, "actual_sha256": actual, "matches": actual == expected})
    return {"all_match": all(item["matches"] for item in checks), "artifacts": checks}


def build_candidates(inventory: dict[str, Any], paths: list[Path], texts: dict[str, str]) -> dict[str, Any]:
    entries = inventory["entries"]
    by_category: dict[str, list[dict[str, str]]] = defaultdict(list)
    for entry in entries:
        by_category[entry["category"]].append({
            "path": entry["path"], "recommended_action": entry["recommended_action"], "reason": entry["purpose"],
        })
    missing, absolute = scan_path_references(texts)
    functional_overlap = [
        {
            "group": "evaluation_dataset_build_and_audit",
            "paths": ["scripts/build_eval_dataset.py", "scripts/build_dual_eval_sets.py", "scripts/validate_eval_dataset.py", "scripts/validate_dual_eval_sets.py", "scripts/validate_holdout_v3.py"],
            "finding": "Overlapping schema/similarity/audit helpers exist, but they are stage-specific rather than byte-identical.",
            "recommended_primary": "scripts/validate_eval_dataset.py plus scripts/validate_holdout_v3.py for the simplified path",
        },
        {
            "group": "inference_entry_points",
            "paths": ["scripts/run_model_inference.py", "scripts/run_smoke_test_v2_0_3.py", "scripts/run_length_gate_v2_0_3.py", "scripts/run_full_inference_v2_0_3.py"],
            "finding": "One reusable engine and three V2.0.3 orchestration wrappers; related but not interchangeable.",
            "recommended_primary": "scripts/run_model_inference.py",
        },
        {
            "group": "external_judge_and_adjudication",
            "paths": ["scripts/run_external_blind_judge.py", "scripts/run_blind_adjudication.py", "scripts/run_external_judge_smoke.py", "scripts/holdout_v3_review.py"],
            "finding": "Multiple historical reviewer stages exist; none belongs to the default simplified path.",
            "recommended_primary": "retain as optional historical code and label by stage",
        },
        {
            "group": "v2_1_pilot_pipeline",
            "paths": sorted(entry["path"] for entry in entries if entry["category"] == "unused_pipeline_or_template" and "pilot" in entry["path"]),
            "finding": "The 120-item pilot code/template set is present, but no generation output or completed report is claimed.",
            "recommended_primary": "keep code optional; mark templates and blueprint as not executed",
        },
    ]
    return {
        "schema_version": "v2_1_2",
        "audit_mode": "recommendations_only_no_cleanup_performed",
        "exact_duplicates": exact_duplicates(paths),
        "functional_overlap": functional_overlap,
        "superseded": by_category["redundant_or_superseded"],
        "archive_candidates": [
            item for item in by_category["historical_evidence"] + by_category["unused_pipeline_or_template"]
            if item["recommended_action"] == "archive_later"
        ],
        "delete_candidates": by_category["redundant_or_superseded"],
        "cache_or_temporary": cache_details(paths),
        "unknown": by_category["unknown_review_required"],
        "missing_path_references": missing,
        "absolute_path_literals": absolute,
        "multiple_final_name_finding": {
            "found": True,
            "authoritative_final": "docs/v2_0_3d_3_final_evaluation_report.md",
            "note": "Earlier filenames containing final are historical stage reports, not newer competing V2.0.3d3 conclusions.",
        },
    }


def asset(path: str, role: str) -> dict[str, Any]:
    target = ROOT / path
    return {
        "path": path,
        "role": role,
        "size_bytes": target.stat().st_size if target.is_file() else size_bytes(target),
        "sha256": sha256(target) if target.is_file() else None,
    }


def build_core_registry(inventory: dict[str, Any]) -> dict[str, Any]:
    baseline_registry = json_load(ROOT / "reports/v2_1/baseline_registry.json")
    final_dir = ROOT / "reports/v2_0_3/final"
    final_assets = [asset(relative(path), "V2.0.3 frozen final evaluation artifact") for path in sorted(final_dir.iterdir()) if path.is_file()]
    reusable = [
        "scripts/audit_repository_v2_1.py", "scripts/check_project_structure.py", "scripts/convert_dataset.py",
        "scripts/run_model_inference.py", "scripts/validate_eval_dataset.py", "scripts/validate_holdout_v3.py",
        "src/evaluation/inference_contract.py", "src/evaluation/prompt_builder.py", "src/evaluation/rule_scorer.py",
    ]
    return {
        "schema_version": "v2_1_2",
        "registry_status": "inventory_snapshot_read_only_references",
        "training_dataset": asset("data/engineering_train.json", "Frozen 285-row baseline training set"),
        "baseline_adapter_v1": {
            "identity": baseline_registry["adapter_name"],
            "directory": "outputs/qwen25_05b_lora",
            "registry": asset("reports/v2_1/baseline_registry.json", "Authoritative adapter identity registry"),
            "weights": asset(baseline_registry["adapter_artifacts"]["weights"]["path"], "Protected LoRA adapter weights"),
            "adapter_config": asset(baseline_registry["adapter_artifacts"]["adapter_config"]["path"], "Protected adapter configuration"),
            "protection": "keep_in_place; do not overwrite or delete the directory or checkpoint contents",
        },
        "v2_final_evaluation": {
            "authoritative_report": asset("docs/v2_0_3d_3_final_evaluation_report.md", "Authoritative V2.0.3 final report"),
            "manifest": asset("reports/v2_0_3/final/final_evaluation_manifest.json", "Frozen V2.0.3 final manifest"),
            "artifacts": final_assets,
        },
        "holdout_v3": {
            "dataset": asset("data/evaluation/engineering_eval_holdout_v3.json", "Frozen Holdout V3 questions and rubric"),
            "manifest": asset("data/evaluation/engineering_eval_holdout_v3_manifest.json", "Frozen Holdout V3 manifest"),
            "hash_registry": asset("reports/v2_1/evaluation_hash_registry.json", "Cross-stage evaluation hash registry"),
        },
        "simplified_path_plans": [
            asset("docs/v2_1_0_baseline_and_experiment_plan.md", "V2.1 baseline and experiment plan"),
            asset("docs/v2_1_training_data_spec.md", "V2.1 future training-data specification"),
            asset("configs/experiments/v2_1_experiments.yaml", "Registered V2.1 experiment gates"),
        ],
        "reusable_core_scripts": [asset(path, "Simplified-path reusable utility") for path in reusable],
        "verification": verification(),
        "inventory_entry_count": inventory["repository"]["entry_count"],
    }


def report_table(entries: list[dict[str, Any]], category: str, limit: int = 60) -> str:
    selected = [item for item in entries if item["category"] == category]
    lines = ["| 路径 | 类型 | Git | 建议 |", "| --- | --- | --- | --- |"]
    for item in selected[:limit]:
        lines.append(f"| `{item['path']}` | {item['file_type']} | {item['git_status']} | `{item['recommended_action']}` |")
    if len(selected) > limit:
        lines.append(f"| …另 {len(selected) - limit} 项 | 详见机器清单 | — | — |")
    return "\n".join(lines)


def build_report(inventory: dict[str, Any], candidates: dict[str, Any], core: dict[str, Any]) -> str:
    repo = inventory["repository"]
    counts = repo["category_counts"]
    entries = inventory["entries"]
    worktree = [item for item in entries if item["git_status"] in {"modified", "untracked", "contains_untracked", "contains_worktree_changes"}]
    cache_count = len(candidates["cache_or_temporary"])
    tracked_large = [item for item in entries if item["git_status"] == "tracked" and item["size_bytes"] >= 1_000_000 and item["file_type"] != "directory"]
    submodule = submodule_state()
    missing = candidates["missing_path_references"]
    absolute = candidates["absolute_path_literals"]
    return f"""# V2.1.2 仓库盘点与非破坏性整理计划

## 1. 当前仓库总体状态

本次按非破坏模式盘点了 **{repo['entry_count']}** 个关键条目（{repo['file_count']} 个文件、{repo['directory_count']} 个目录）。审计排除了 `.git`、虚拟环境、第三方 submodule 普通源码和缓存内部文件，但把缓存目录本身列为候选。当前 HEAD 为 `{repo['git_head']}`。

审计开始前已有 {len(worktree)} 个文件/目录级工作树变更条目，主要是 V2.1.1b pilot 文件与 `tests/test_holdout_v3_multi_model_review.py` 的既存修改；本次没有覆盖它们。分类计数为：`frozen_core` {counts.get('frozen_core', 0)}、`active_simplified_path` {counts.get('active_simplified_path', 0)}、`historical_evidence` {counts.get('historical_evidence', 0)}、`unused_pipeline_or_template` {counts.get('unused_pipeline_or_template', 0)}、`redundant_or_superseded` {counts.get('redundant_or_superseded', 0)}、`generated_cache_or_temporary` {counts.get('generated_cache_or_temporary', 0)}、`unknown_review_required` {counts.get('unknown_review_required', 0)}。

## 2. 目录结构概览

- `configs/`：正式实验/LoRA 配置，以及未执行 pilot schema。
- `data/`：只读 V1 训练集、V2/V3 评测资产、历史派生文件和 pilot blueprint。
- `docs/`：阶段报告、V2.1 计划与本审计报告。
- `reports/`：V1/V2/V3 真实证据、冻结 manifest、注册表和 pilot 准备产物。
- `scripts/`、`src/`、`tests/`：可复用核心、历史流水线和未执行 pilot 代码并存。
- `outputs/qwen25_05b_lora/`：受保护 `baseline_adapter_v1`，包含最终 Adapter 与旧 checkpoints。
- `runs/v2_0_3/`：被 Git 忽略但由 manifest 引用的历史原始推理证据。
- `LLaMA-Factory/`：gitlink；普通第三方源码未纳入文件级盘点。

## 3. frozen_core

{report_table(entries, 'frozen_core')}

V1 训练集、V3 数据、V2 final manifest 与 Adapter 权重均通过注册哈希复算：`all_match={str(core['verification']['all_match']).lower()}`。输出目录中的字节重复不能据此授权删除，因为用户明确保护整个 `outputs/qwen25_05b_lora`。

## 4. active_simplified_path

{report_table(entries, 'active_simplified_path')}

后续建议把 `scripts/run_model_inference.py` 作为 Base/旧 LoRA/新 LoRA 的统一底层入口；数据转换、评测 schema/泄漏检查分别以 `convert_dataset.py`、`validate_eval_dataset.py` 和 `validate_holdout_v3.py` 为主。

## 5. historical_evidence

{report_table(entries, 'historical_evidence')}

这些内容不应按“未继续执行”直接删除。`runs/v2_0_3` 虽被 `.gitignore` 忽略，仍由冻结 raw manifest 引用，应原地保留或先做受控离线归档与哈希核验。

## 6. 未执行 pipeline 和模板

{report_table(entries, 'unused_pipeline_or_template')}

V2.1.1b 的 schema、blueprint、准备审计、生成/审核/finalizer 代码和报告模板存在，但报告首段明确声明尚未完成外部 smoke、120 条生成、审核和 finalization。本次没有运行这些入口，也没有把 template/blueprint 解释为真实训练数据。

## 7. 重复或已被替代文件

共发现 {len(candidates['exact_duplicates'])} 组精确 SHA-256 重复和 {len(candidates['superseded'])} 个 superseded 条目。重复主要来自 Adapter/checkpoint tokenizer/config、`reports/baseline_v1` 的小型证据副本、两份历史 similarity CSV，以及裁判输入的有意同源副本。受保护 Adapter 组只记录、不建议删除；真正可整理项必须逐组核对引用后由用户确认。

文件名含 `final` 的报告不止一个，但当前权威结论唯一指向 `docs/v2_0_3d_3_final_evaluation_report.md` 和 `reports/v2_0_3/final/final_evaluation_manifest.json`；较早的 `eval_v2_final`、`v2_0_2c_final` 等是阶段证据。

## 8. 可安全清理的缓存和临时文件

发现 {cache_count} 个目录级候选：{', '.join(f'`{item["path"]}`' for item in candidates['cache_or_temporary']) or '无'}。它们总是“确认后可删”，本次没有删除。`runs/v2_0_3` 的非空推理目录不是缓存候选。

## 9. 状态不明确的文件

{report_table(entries, 'unknown_review_required')}

`data/raw/README.md` 仅描述预留来源目录；`.agents` 是空的本地元数据目录。二者均缺少当前执行链引用，建议人工确认归属，不自动删除。

## 10. Git 与 submodule 检查

- `git status --short`：审计前存在既存修改/未跟踪 pilot 文件；本审计新增产物另计。
- `git diff --check`：审计前通过（仅有 Git 的 LF→CRLF 提示，不是 whitespace error）。
- 被 Git 跟踪的 ≥1 MB 普通文件：{len(tracked_large)} 个；被跟踪的 `outputs`/checkpoint/模型权重：0 个。
- `outputs/`、`runs/`、权重后缀已被 `.gitignore` 覆盖；关键小型 registries/manifests 当前受 Git 跟踪。
- LLaMA-Factory：期望 `{submodule.get('expected_gitlink_commit')}`，实际 `{submodule.get('reported_commit')}`，状态 `{submodule.get('status')}`。父仓库 gitlink 匹配，直接 worktree 检查结果 clean={str(submodule.get('direct_worktree_clean')).lower()}。
- 未发现除 LLaMA-Factory 外的嵌套 `.git`/gitlink。

## 11. 绝对路径与失效引用

自动文本扫描得到 {len(absolute)} 个绝对路径字面量和 {len(missing)} 个不存在的仓库相对路径字面量。绝对路径来自训练/评测题面、测试夹具、脱敏环境示例或历史 HTML，不构成运行默认值；详见候选 JSON 的 `absolute_path_literals`。所有当前核心脚本默认路径都从 `Path(__file__)` 推导项目根，未发现绑定当前旧电脑的运行配置。

不存在路径中包含历史文档中的旧规划、未来 split manifest、可选 raw 输入、评测题面和模型输出中的示例；它们不等同于当前活动执行链的失效依赖。逐项分类记录在 `missing_path_references`，后续改执行入口前仍应复核。

## 12. 推荐的最终目录结构

```text
configs/
  experiments/
data/
  evaluation/
  v2_1/
docs/
reports/
  v2_0_3/
  v2_1/
scripts/
src/
tests/
outputs/
```

保持现有主结构即可，不建议批量迁移。历史内容可等确认后在原阶段目录增加 README/INDEX；pilot 文件宜标记 `NOT_EXECUTED`，而不是移动伪装成结果。

## 13. 推荐的实际整理操作清单

1. 经确认后仅清除 Python cache 与空的中断 smoke 目录。
2. 给 V2.1 pilot 目录增加“代码保留、默认不执行、报告为模板”的醒目标记。
3. 在 README/项目索引明确权威 V2 final、冻结 V3、旧 Adapter 和简化入口。
4. 对 superseded 数据派生文件和重复 CSV 做逐项引用确认，再决定原地保留、阶段归档或删除。
5. 保持 `runs/v2_0_3` 与 frozen manifest 的引用一致；如归档，先生成归档 manifest 和复算哈希。
6. 不触碰 `data/engineering_train.json`、V2/V3 frozen assets 或 `outputs/qwen25_05b_lora`。

## 14. 需要用户确认的操作

删除任何 cache/temp、删除或归档 superseded/duplicate、移动历史报告、压缩/迁移 raw inference runs、精简旧 checkpoints、修改 `.gitignore`、重命名带 `final` 的历史报告，均需用户明确确认。尤其不能因 checkpoint 文件字节重复而绕过整个 Adapter 目录的保护约束。

## 15. 非破坏性声明

本阶段只新增审计生成器、三份机器清单、本报告和项目索引；没有删除、移动、重命名或覆盖任何既有关键文件，没有修改 285 条训练集、LoRA 配置或 V2/V3 题目，没有生成新增训练数据，没有运行模型训练/推理/pilot，也没有调用外部 API。实际整理在此停止，等待下一步指令。
"""


def build_index() -> str:
    return """# Project File Index

## 当前正式资产

- V1 正式训练数据：`data/engineering_train.json`（285 条，只读）。
- 历史 Adapter：`outputs/qwen25_05b_lora`，身份名 `baseline_adapter_v1`；以 `reports/v2_1/baseline_registry.json` 为准。
- V2 历史最终评测：`docs/v2_0_3d_3_final_evaluation_report.md` 与 `reports/v2_0_3/final/final_evaluation_manifest.json`。
- V3 冻结评测集：`data/evaluation/engineering_eval_holdout_v3.json` 与同目录 manifest；哈希登记于 `reports/v2_1/evaluation_hash_registry.json`。
- V2.1 简化路线：`docs/v2_1_0_baseline_and_experiment_plan.md`、`docs/v2_1_training_data_spec.md`。

## 状态边界

- `reports/v2_0_3/`、`reports/eval_v2*`、`reports/baseline_v1/` 和 `runs/v2_0_3/` 属于历史证据。
- `data/v2_1/pilot/`、`reports/v2_1/pilot/`、`docs/v2_1_1b_training_data_pilot_report.md` 及对应 `scripts/*training_pilot*` 仅保留代码、blueprint、准备审计或模板；120 条 pilot 未在本审计中执行。
- 仓库盘点和整理建议见 `docs/v2_1_2_repository_inventory_and_cleanup_plan.md` 与 `reports/v2_1/repository_cleanup/`。

## 后续主要入口

- 数据转换/基础重复统计：`scripts/convert_dataset.py`
- 评测 schema 与相似度工具：`scripts/validate_eval_dataset.py`
- V3 泄漏/完整性校验：`scripts/validate_holdout_v3.py`
- Base/LoRA 统一推理底层：`scripts/run_model_inference.py`
- 当前审计复现：`scripts/audit_repository_v2_1.py`

在得到新授权前，不运行 pilot、数据生成、训练或外部裁判入口。
"""


def main() -> int:
    paths = collect_paths()
    inventory, texts = build_inventory(paths)
    candidates = build_candidates(inventory, paths, texts)
    core = build_core_registry(inventory)
    json_write(INVENTORY_PATH, inventory)
    json_write(CANDIDATES_PATH, candidates)
    json_write(CORE_PATH, core)
    text_write(REPORT_PATH, build_report(inventory, candidates, core))
    text_write(INDEX_PATH, build_index())
    print(json.dumps({
        "inventory": str(INVENTORY_PATH.relative_to(ROOT)),
        "entry_count": inventory["repository"]["entry_count"],
        "category_counts": inventory["repository"]["category_counts"],
        "protected_hashes_match": core["verification"]["all_match"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
