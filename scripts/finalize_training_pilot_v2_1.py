#!/usr/bin/env python3
"""Classify V2.1 pilot candidates without lowering gates or rewriting data."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_codex_review_input_v2_1 import needs_codex_review
from scripts.training_pilot_common_v2_1 import (
    PILOT_DIR,
    REPORT_DIR,
    ensure_unique_ids,
    load_json,
    load_jsonl,
    sha256_file,
    utc_now,
    validate_reviewer_score,
    verify_generation_preflight,
    write_json_atomic,
    write_jsonl_atomic,
)


CANDIDATES_PATH = PILOT_DIR / "pilot_candidates.jsonl"
STATIC_PATH = REPORT_DIR / "static_validation.json"
REVIEWER_PATH = REPORT_DIR / "reviewer_scores.jsonl"
CODEX_DECISIONS_PATH = REPORT_DIR / "codex_review_decisions.jsonl"
ACCEPTED_PATH = PILOT_DIR / "pilot_accepted.json"
REJECTED_PATH = PILOT_DIR / "pilot_rejected.jsonl"
REVIEW_REQUIRED_PATH = PILOT_DIR / "pilot_review_required.jsonl"
DECISIONS_CSV_PATH = REPORT_DIR / "pilot_decisions.csv"
MANIFEST_PATH = REPORT_DIR / "pilot_manifest.json"
REPORT_PATH = ROOT / "docs/v2_1_1b_training_data_pilot_report.md"


def validate_codex_decisions(rows: list[dict[str, Any]], expected_ids: set[str]) -> dict[str, dict[str, Any]]:
    ensure_unique_ids(rows)
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        if set(row) != {"id", "decision", "reason"}:
            raise ValueError("Codex decisions may contain only id, decision, and reason; candidate rewrites are forbidden")
        if row["id"] not in expected_ids:
            raise ValueError("Codex decision contains an unknown id")
        if row["decision"] not in {"accept", "reject", "review_required"}:
            raise ValueError("Codex decision is invalid")
        if not isinstance(row["reason"], str):
            raise ValueError("Codex decision reason must be a string")
        result[row["id"]] = row
    return result


def classify_candidate(
    static: dict[str, Any], reviewer: dict[str, Any], codex: dict[str, Any] | None
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if static.get("hard_failures"):
        return "rejected", ["static_hard_failure", *static["hard_failures"]]
    reject_fields = [
        field for field in ("technical_status", "output_correctness", "rubric_quality", "evidence_boundary_quality")
        if reviewer.get(field) == "reject"
    ]
    if reject_fields:
        return "rejected", ["reviewer_reject:" + field for field in reject_fields]
    triggers = needs_codex_review(static, reviewer)
    if triggers:
        reasons.extend(triggers)
        if codex is None:
            return "review_required", [*reasons, "codex_decision_missing"]
        if codex["decision"] == "reject":
            return "rejected", [*reasons, "codex_reject"]
        if codex["decision"] == "review_required":
            return "review_required", [*reasons, "codex_review_required"]
        return "accepted", [*reasons, "codex_accept"]
    required_pass = ("technical_status", "output_correctness", "rubric_quality", "evidence_boundary_quality")
    if not all(reviewer.get(field) == "pass" for field in required_pass):
        return "review_required", ["reviewer_not_all_required_pass"]
    return "accepted", ["all_static_and_model_gates_pass"]


def _rates(candidates: list[dict[str, Any]], decisions: dict[str, str], field: str) -> dict[str, dict[str, Any]]:
    totals: Counter[str] = Counter(str(row.get(field)) for row in candidates)
    accepted: Counter[str] = Counter(str(row.get(field)) for row in candidates if decisions[row["id"]] == "accepted")
    return {
        key: {"accepted": accepted[key], "total": total, "pass_rate": accepted[key] / total if total else 0.0}
        for key, total in sorted(totals.items())
    }


def _write_csv_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=["id", "domain", "primary_category", "decision", "reasons"])
    writer.writeheader()
    writer.writerows(rows)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        handle.write(buffer.getvalue())
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def render_report(manifest: dict[str, Any]) -> str:
    counts = manifest["decision_counts"]
    domain_lines = "\n".join(
        f"| {key} | {value['accepted']} | {value['total']} | {value['pass_rate']:.2%} |"
        for key, value in manifest["domain_pass_rates"].items()
    )
    category_lines = "\n".join(
        f"| {key} | {value['accepted']} | {value['total']} | {value['pass_rate']:.2%} |"
        for key, value in manifest["category_pass_rates"].items()
    )
    return f"""# V2.1.1b 训练数据试制报告

## 1. 目标与边界

本轮对 120 条候选执行模型生成、独立模型审核、静态检查与边界复核；这不是人工审核、人工认证或安全认证。120 条只是候选，不是最终训练集。

## 2. V3与哈希门禁

V3 状态为 `frozen_before_v2_1_training_data_generation`；注册表哈希已复算。E1/E2 training gate 保持关闭。

## 3. 试制配额

领域、主类别、难度、input、拒答、结构化、多因素和 family 配额见 manifest；全局配额错误为 {len(manifest['global_gate_errors'])} 项。

## 4. 生成方式

生成采用 OpenAI-compatible JSON mode、temperature=0.4、单次一条、最多重试 3 次、逐条 flush/fsync 与断点续跑。API Key 未写入仓库产物。

## 5. Schema与Provenance

候选使用 `engineering_train_v2_1_pilot` schema；实质技术内容不由本地自动补写，固定元数据单独注入。provenance 失败率为 {manifest['quality_rates']['provenance_failure_rate']:.2%}。

## 6. Smoke Test

正式生成前必须完成六个单领域的 6/6 生成、静态自检和独立审核 smoke gate。

## 7. 静态质量检查

静态检查覆盖 schema、配额、family、rubric、格式、重复、相似度、模板、危险命令、来源与敏感信息。

## 8. 技术模型审核

审核模型与生成模型 ID 不同，temperature=0，且未看到生成 raw rationale、V2/V3 reference、自动近邻正文或其他候选审核结果。它仍是模型审核，不是人工审核。

## 9. Codex边界复核

仅触发 revise/uncertain/low confidence、medium leakage、template risk 或静态/模型冲突的候选进入 Codex 边界复核。触发 {manifest['codex_triggered_count']} 条，已有决定 {manifest['codex_decision_count']} 条，完成状态为 `{manifest['codex_review_complete']}`。复核只给出 accept/reject/review_required，不改写候选。

## 10. Accepted/Rejected/Review Required

- accepted：{counts['accepted']}
- rejected：{counts['rejected']}
- review_required：{counts['review_required']}
- 总通过率：{manifest['overall_pass_rate']:.2%}

## 11. 各领域通过率

| 领域 | accepted | 总数 | 通过率 |
| --- | ---: | ---: | ---: |
{domain_lines}

## 12. 各类别通过率

| 类别 | accepted | 总数 | 通过率 |
| --- | ---: | ---: | ---: |
{category_lines}

## 13. 泄漏与重复

泄漏拒绝率为 {manifest['quality_rates']['leakage_rejection_rate']:.2%}；重复拒绝率为 {manifest['quality_rates']['duplicate_rejection_rate']:.2%}。高泄漏、exact 或 normalized 重复不得进入 accepted。

## 14. 模板化问题

模板风险率为 {manifest['quality_rates']['template_risk_rate']:.2%}。模板风险样本不会因数量目标而放宽门槛。

## 15. 技术问题

技术错误率为 {manifest['quality_rates']['technical_error_rate']:.2%}；格式失败率为 {manifest['quality_rates']['format_failure_rate']:.2%}。

## 16. 是否适合扩展

生成策略状态：`{manifest['generation_strategy_status']}`。这只判断数据生成策略，不代表模型训练效果。

## 17. 正式数据规模建议

只有状态为 `stable_for_scaled_generation` 才建议按同一门禁扩展至 400～500 条；其他状态须先定向修订或重新试制，不得降低门槛凑数。

## 18. 下一步计划

accepted 数据尚未与 `data/engineering_train.json` 合并，尚未划分最终 train/validation，尚未训练 E1/E2。后续应先处理 review_required、复核系统性失败 family，再决定是否扩展。不能根据 accepted 数量推断微调效果。
"""


def finalize(
    candidates: list[dict[str, Any]],
    static_audit: dict[str, Any],
    reviewer_scores: list[dict[str, Any]],
    codex_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    preflight = verify_generation_preflight()
    ensure_unique_ids(candidates)
    ensure_unique_ids(reviewer_scores)
    if len(candidates) != 120 or len(reviewer_scores) != 120:
        raise ValueError("finalization requires exactly 120 candidates and 120 reviewer scores")
    if static_audit.get("global_gate_errors"):
        raise ValueError("global static gates failed; final classification is blocked")
    static_by_id = {row["id"]: row for row in static_audit.get("items", [])}
    reviewer_by_id = {row["id"]: row for row in reviewer_scores}
    expected_ids = {row["id"] for row in candidates}
    if set(static_by_id) != expected_ids or set(reviewer_by_id) != expected_ids:
        raise ValueError("candidate, static, and reviewer ID sets must match")
    for sample_id, score in reviewer_by_id.items():
        validate_reviewer_score(score, sample_id)
    triggered_ids = {
        sample_id for sample_id in expected_ids
        if needs_codex_review(static_by_id[sample_id], reviewer_by_id[sample_id])
    }
    codex = validate_codex_decisions(codex_rows, triggered_ids)

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    review_required: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    decision_map: dict[str, str] = {}
    reasons_map: dict[str, list[str]] = {}
    for candidate in candidates:
        sample_id = candidate["id"]
        decision, reasons = classify_candidate(static_by_id[sample_id], reviewer_by_id[sample_id], codex.get(sample_id))
        decision_map[sample_id] = decision
        reasons_map[sample_id] = reasons
        if decision == "accepted":
            accepted.append(candidate)
        else:
            record = {"id": sample_id, "decision": decision, "reasons": reasons, "candidate": candidate}
            (rejected if decision == "rejected" else review_required).append(record)
        csv_rows.append({
            "id": sample_id,
            "domain": candidate["domain"],
            "primary_category": candidate["primary_category"],
            "decision": decision,
            "reasons": " | ".join(reasons),
        })
    counts = Counter(decision_map.values())
    accepted_count = counts["accepted"]
    strategy = (
        "stable_for_scaled_generation" if accepted_count >= 90 else
        "needs_targeted_revision" if accepted_count >= 70 else
        "failed_pilot_quality_gate"
    )
    total = len(candidates)
    technical_errors = sum(
        any(score[field] in {"revise", "reject", "uncertain"} for field in (
            "technical_status", "output_correctness", "rubric_quality", "evidence_boundary_quality"
        )) for score in reviewer_scores
    )
    leakage_rejections = sum(
        decision_map[sample_id] == "rejected" and any("leakage" in reason or "similarity:v" in reason for reason in reasons)
        for sample_id, reasons in reasons_map.items()
    )
    duplicate_rejections = sum(
        decision_map[sample_id] == "rejected" and any("duplicate" in reason for reason in reasons)
        for sample_id, reasons in reasons_map.items()
    )
    static_by_id_values = static_by_id
    manifest = {
        "schema_version": "v2_1_1b_pilot_manifest",
        "status": "pilot_quality_review_complete_not_training_ready",
        "completed_at": utc_now(),
        "candidate_count": total,
        "decision_counts": {key: counts[key] for key in ("accepted", "rejected", "review_required")},
        "overall_pass_rate": accepted_count / total,
        "generation_strategy_status": strategy,
        "domain_pass_rates": _rates(candidates, decision_map, "domain"),
        "category_pass_rates": _rates(candidates, decision_map, "primary_category"),
        "quality_rates": {
            "technical_error_rate": technical_errors / total,
            "leakage_rejection_rate": leakage_rejections / total,
            "duplicate_rejection_rate": duplicate_rejections / total,
            "template_risk_rate": sum(item["template_risk"] in {"medium", "high"} for item in static_by_id_values.values()) / total,
            "format_failure_rate": sum(any(reason.startswith("format:") for reason in item["hard_failures"]) for item in static_by_id_values.values()) / total,
            "provenance_failure_rate": sum("provenance_incomplete" in item["hard_failures"] for item in static_by_id_values.values()) / total,
        },
        "global_gate_errors": static_audit.get("global_gate_errors", []),
        "E1_training_gate": preflight["E1_training_gate"],
        "E2_training_gate": preflight["E2_training_gate"],
        "training_ready": False,
        "merged_with_v1": False,
        "final_train_validation_split_created": False,
        "E1_E2_training_started": False,
        "codex_triggered_count": len(triggered_ids),
        "codex_decision_count": len(codex),
        "codex_review_complete": set(codex) == triggered_ids,
        "review_method": (
            "independent_model_review_with_completed_triggered_codex_model_boundary_review"
            if set(codex) == triggered_ids
            else "independent_model_review_with_pending_triggered_codex_model_boundary_review"
        ),
        "manual_review_performed": False,
    }
    return accepted, rejected, review_required, manifest, csv_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=CANDIDATES_PATH)
    parser.add_argument("--static", type=Path, default=STATIC_PATH)
    parser.add_argument("--reviewer", type=Path, default=REVIEWER_PATH)
    parser.add_argument("--codex-decisions", type=Path, default=CODEX_DECISIONS_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    codex_rows = load_jsonl(args.codex_decisions) if args.codex_decisions.exists() else []
    accepted, rejected, review_required, manifest, csv_rows = finalize(
        load_jsonl(args.candidates), load_json(args.static), load_jsonl(args.reviewer), codex_rows
    )
    write_json_atomic(ACCEPTED_PATH, accepted)
    write_jsonl_atomic(REJECTED_PATH, rejected)
    write_jsonl_atomic(REVIEW_REQUIRED_PATH, review_required)
    _write_csv_atomic(DECISIONS_CSV_PATH, csv_rows)
    manifest["artifact_hashes"] = {
        "pilot_accepted.json": sha256_file(ACCEPTED_PATH),
        "pilot_rejected.jsonl": sha256_file(REJECTED_PATH),
        "pilot_review_required.jsonl": sha256_file(REVIEW_REQUIRED_PATH),
        "pilot_decisions.csv": sha256_file(DECISIONS_CSV_PATH),
    }
    write_json_atomic(MANIFEST_PATH, manifest)
    REPORT_PATH.write_text(render_report(manifest), encoding="utf-8", newline="\n")
    print(
        f"finalization_status=complete accepted={len(accepted)} rejected={len(rejected)} "
        f"review_required={len(review_required)} strategy={manifest['generation_strategy_status']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
