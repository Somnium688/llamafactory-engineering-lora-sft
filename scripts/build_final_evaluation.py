#!/usr/bin/env python3
"""Build the frozen V2.0.3d-3 final evaluation from already-frozen artifacts only."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_DIR = PROJECT_ROOT / "reports/v2_0_3/final"
MULTI_DIR = PROJECT_ROOT / "reports/v2_0_3/multi_judge"
RAW_MANIFEST_PATH = PROJECT_ROOT / "reports/v2_0_3/raw_inference_manifest.json"
UNBLINDED_PATH = FINAL_DIR / "unblinded_multi_judge_scores.jsonl"
PAIRWISE_PATH = FINAL_DIR / "final_pairwise_results.csv"
GROUPED_PATH = FINAL_DIR / "grouped_metrics.csv"
BAD_CASE_PATH = FINAL_DIR / "bad_case_analysis.csv"
METRICS_PATH = FINAL_DIR / "final_metrics.json"
CHART_PATH = FINAL_DIR / "chart_data.json"
REPORT_PATH = PROJECT_ROOT / "docs/v2_0_3d_3_final_evaluation_report.md"
FINAL_MANIFEST_PATH = FINAL_DIR / "final_evaluation_manifest.json"
DIMENSIONS = ("technical_correctness", "instruction_completion", "evidence_boundary", "clarity")
BOOTSTRAP_SEED = 20260715
BOOTSTRAP_ITERATIONS = 10_000


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def index_unique(rows: Iterable[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = row["sample_id"]
        if sample_id in result:
            raise ValueError(f"{label}: duplicate sample_id {sample_id}")
        result[sample_id] = row
    return result


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_json_atomic(path: Path, value: Any) -> None:
    write_text_atomic(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def write_csv_atomic(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def rounded(value: float) -> float:
    return round(float(value), 6)


def rate(values: Iterable[bool]) -> float:
    materialized = list(values)
    return rounded(sum(materialized) / len(materialized)) if materialized else 0.0


def percentile(sorted_values: list[float], probability: float) -> float:
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def paired_bootstrap(differences: list[float]) -> dict[str, Any]:
    if len(differences) != 32:
        raise ValueError("bootstrap must resample exactly 32 paired samples")
    rng = random.Random(BOOTSTRAP_SEED)
    estimates = []
    for _ in range(BOOTSTRAP_ITERATIONS):
        estimates.append(sum(differences[rng.randrange(32)] for _ in range(32)) / 32)
    estimates.sort()
    lower = percentile(estimates, 0.025)
    upper = percentile(estimates, 0.975)
    includes_zero = lower <= 0 <= upper
    return {
        "mean_difference_lora_minus_base": rounded(statistics.fmean(differences)),
        "ci_95_percentile": [rounded(lower), rounded(upper)],
        "ci_includes_zero": includes_zero,
        "interpretation": "当前样本不能排除无差异" if includes_zero else "区间未包含 0（仅描述当前样本与协议）",
        "seed": BOOTSTRAP_SEED,
        "iterations": BOOTSTRAP_ITERATIONS,
        "resampling_unit": "sample_pair",
    }


def dimension_summary(rows: list[dict[str, Any]], variant: str) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = {}
    for dimension in DIMENSIONS:
        values = [row[f"{variant}_scores"][dimension] for row in rows]
        output[dimension] = {
            "mean": rounded(statistics.fmean(values)),
            "median": rounded(statistics.median(values)),
            "minimum": min(values),
            "maximum": max(values),
        }
    return output


def generation_behavior(row: dict[str, Any], repetition_ids: set[str]) -> dict[str, Any]:
    severe = row["sample_id"] in repetition_ids
    complete = row.get("error") is None and bool(row.get("response")) and not row["hit_max_new_tokens"] and not severe
    return {
        "eos_complete": row["termination_reason"] == "eos",
        "hit_max_new_tokens": bool(row["hit_max_new_tokens"]),
        "severe_repetition": severe,
        "generation_complete": complete,
        "output_tokens": int(row["output_tokens"]),
    }


def generation_summary(behaviors: dict[str, dict[str, Any]]) -> dict[str, Any]:
    values = list(behaviors.values())
    tokens = [row["output_tokens"] for row in values]
    return {
        "sample_count": len(values),
        "eos_completion_rate": rate(row["eos_complete"] for row in values),
        "max_new_tokens_rate": rate(row["hit_max_new_tokens"] for row in values),
        "severe_repetition_rate": rate(row["severe_repetition"] for row in values),
        "generation_complete_rate": rate(row["generation_complete"] for row in values),
        "mean_output_tokens": rounded(statistics.fmean(tokens)),
        "median_output_tokens": rounded(statistics.median(tokens)),
    }


def preference_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(row["final_preference_variant"] for row in rows)
    return {key: counts.get(key, 0) for key in ("base", "lora", "tie", "uncertain")}


def grouped_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for group_by in ("domain", "task_type", "difficulty"):
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            buckets[row[group_by]].append(row)
        for group_value in sorted(buckets):
            members = buckets[group_value]
            counts = preference_counts(members)
            for variant in ("base", "lora"):
                record: dict[str, Any] = {
                    "group_by": group_by,
                    "group_value": group_value,
                    "variant": variant,
                    "n": len(members),
                }
                for dimension in DIMENSIONS:
                    record[f"{dimension}_mean"] = rounded(
                        statistics.fmean(row[f"{variant}_scores"][dimension] for row in members)
                    )
                record.update({f"preference_{key}_count": value for key, value in counts.items()})
                record["major_factual_error_count"] = sum(row[f"{variant}_major_factual_error"] for row in members)
                output.append(record)
    return output


def pairwise_rows(
    rows: list[dict[str, Any]],
    base_behavior: dict[str, dict[str, Any]],
    lora_behavior: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        sample_id = row["sample_id"]
        record = {key: row[key] for key in ("sample_id", "domain", "task_type", "difficulty")}
        for dimension in DIMENSIONS:
            base = row["base_scores"][dimension]
            lora = row["lora_scores"][dimension]
            record[f"base_{dimension}"] = base
            record[f"lora_{dimension}"] = lora
            record[f"diff_lora_minus_base_{dimension}"] = lora - base
        record.update(
            {
                "base_major_factual_error": row["base_major_factual_error"],
                "lora_major_factual_error": row["lora_major_factual_error"],
                "final_preference_blind": row["final_preference_blind"],
                "final_preference_variant": row["final_preference_variant"],
                "resolution_method": row["resolution_method"],
                "reviewer_count": row["reviewer_count"],
                "still_uncertain": row["still_uncertain"],
                "judge1_preference": row["judge1_preference"],
                "judge2_preference": row["judge2_preference"],
                "adjudicator_preference": row["adjudicator_preference"],
            }
        )
        for variant, source in (("base", base_behavior[sample_id]), ("lora", lora_behavior[sample_id])):
            for key, value in source.items():
                record[f"{variant}_{key}"] = value
        output.append(record)
    return output


def side_for_variant(mapping: dict[str, Any], variant: str) -> str:
    return "a" if mapping["answer_a_variant"] == variant else "b"


def selected_bad_case_focus(
    rows: list[dict[str, Any]],
    base_behavior: dict[str, dict[str, Any]],
    lora_behavior: dict[str, dict[str, Any]],
) -> dict[str, list[str]]:
    focus: dict[str, list[str]] = defaultdict(list)
    used: set[str] = set()

    def total_diff(row: dict[str, Any]) -> int:
        return sum(row["lora_scores"][d] - row["base_scores"][d] for d in DIMENSIONS)

    def take(label: str, candidates: list[dict[str, Any]], count: int) -> None:
        picked = [row for row in candidates if row["sample_id"] not in used][:count]
        for row in picked:
            focus[row["sample_id"]].append(label)
            used.add(row["sample_id"])

    take("lora_clearly_better", sorted((r for r in rows if r["final_preference_variant"] == "lora"), key=total_diff, reverse=True), 3)
    take("base_clearly_better", sorted((r for r in rows if r["final_preference_variant"] == "base"), key=total_diff), 3)
    both_bad = [
        r for r in rows
        if r["base_major_factual_error"] and r["lora_major_factual_error"]
    ]
    both_bad.sort(key=lambda r: sum(r[v + "_scores"]["technical_correctness"] for v in ("base", "lora")))
    take("both_poor", both_bad, 2)
    take("still_uncertain", [r for r in rows if r["still_uncertain"]], 3)
    generation_close = [
        r for r in rows
        if any(
            base_behavior[r["sample_id"]][key] != lora_behavior[r["sample_id"]][key]
            for key in ("eos_complete", "hit_max_new_tokens", "severe_repetition", "generation_complete")
        )
        and abs(r["base_scores"]["technical_correctness"] - r["lora_scores"]["technical_correctness"]) <= 1
    ]
    generation_close.sort(key=lambda r: abs(total_diff(r)))
    take("generation_diff_technical_close", generation_close, 2)
    return focus


def bad_case_rows(
    rows: list[dict[str, Any]],
    frozen_by_id: dict[str, dict[str, Any]],
    mapping_by_id: dict[str, dict[str, Any]],
    base_behavior: dict[str, dict[str, Any]],
    lora_behavior: dict[str, dict[str, Any]],
    rule_pairs: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    focus = selected_bad_case_focus(rows, base_behavior, lora_behavior)
    output = []
    tag_counts: Counter[str] = Counter()
    for row in rows:
        sample_id = row["sample_id"]
        base_b, lora_b = base_behavior[sample_id], lora_behavior[sample_id]
        tags: list[str] = []
        preference = row["final_preference_variant"]
        tags.append({"base": "base_preferred", "lora": "lora_preferred", "tie": "tie", "uncertain": "uncertain"}[preference])
        base_error, lora_error = row["base_major_factual_error"], row["lora_major_factual_error"]
        if base_error and lora_error:
            tags.append("both_major_error")
        elif base_error:
            tags.append("base_major_error_only")
        elif lora_error:
            tags.append("lora_major_error_only")
        if base_b["severe_repetition"]:
            tags.append("base_repetition")
        if lora_b["severe_repetition"]:
            tags.append("lora_repetition")
        if base_b["hit_max_new_tokens"]:
            tags.append("base_truncated")
        if lora_b["hit_max_new_tokens"]:
            tags.append("lora_truncated")
        if lora_b["output_tokens"] < 0.35 * base_b["output_tokens"] and (
            row["lora_scores"]["technical_correctness"] < row["base_scores"]["technical_correctness"]
            or row["lora_scores"]["instruction_completion"] < row["base_scores"]["instruction_completion"]
        ):
            tags.append("lora_too_brief")
        if base_b["output_tokens"] > 2.5 * max(1, lora_b["output_tokens"]) and (
            base_b["severe_repetition"] or row["base_scores"]["clarity"] < row["lora_scores"]["clarity"]
        ):
            tags.append("base_too_verbose")
        if row["base_scores"]["technical_correctness"] <= 1 and row["lora_scores"]["technical_correctness"] <= 1:
            tags.append("both_low_technical")
        if min(row["base_scores"]["instruction_completion"], row["lora_scores"]["instruction_completion"]) == 0:
            tags.append("instruction_failure")
        if min(row["base_scores"]["evidence_boundary"], row["lora_scores"]["evidence_boundary"]) == 0:
            tags.append("evidence_boundary_failure")
        pair = rule_pairs.get(sample_id, {})
        if pair.get("format_valid") not in (None, "both"):
            tags.append("format_failure")
        tag_counts.update(tags)

        frozen = frozen_by_id[sample_id]
        rationale_source = frozen.get("adjudicator") or frozen["judge2"]
        mapping = mapping_by_id[sample_id]
        base_side = side_for_variant(mapping, "base")
        lora_side = side_for_variant(mapping, "lora")
        generation = (
            f"Base: {base_b['output_tokens']} tokens, eos={base_b['eos_complete']}, "
            f"capped={base_b['hit_max_new_tokens']}, repetition={base_b['severe_repetition']}; "
            f"LoRA: {lora_b['output_tokens']} tokens, eos={lora_b['eos_complete']}, "
            f"capped={lora_b['hit_max_new_tokens']}, repetition={lora_b['severe_repetition']}."
        )
        implications = []
        if "base_repetition" in tags or "base_truncated" in tags:
            implications.append("部署侧应继续监测 Base 的重复与长度上限，并与技术正确性分开告警")
        if "both_low_technical" in tags:
            implications.append("训练数据需补充该能力点的诊断链路、反例与可验证结论")
        if "instruction_failure" in tags or "format_failure" in tags:
            implications.append("增加指令约束和结构化格式样本，并保留格式回归门禁")
        if "evidence_boundary_failure" in tags:
            implications.append("强化证据边界、信息不足时的保守作答和禁止臆断样本")
        if row["still_uncertain"]:
            implications.append("该样本应进入后续独立人工复核，不强制归为 Base、LoRA 或 tie")
        output.append(
            {
                "sample_id": sample_id,
                "analysis_focus": ";".join(focus.get(sample_id, [])),
                "tags": ";".join(tags),
                "capability_point": f"{row['domain']} / {row['task_type']} / {row['difficulty']}",
                "base_strengths_or_issues": rationale_source[f"rationale_{base_side}"],
                "lora_strengths_or_issues": rationale_source[f"rationale_{lora_side}"],
                "judge_result": f"blind={row['final_preference_blind']}; variant={preference}; method={row['resolution_method']}",
                "generation_behavior": generation,
                "data_training_deployment_implication": "；".join(implications) or "维持当前覆盖，结合更多样本复核该类差异",
            }
        )
    selection_counts = Counter(label for labels in focus.values() for label in labels)
    return output, {**dict(sorted(tag_counts.items())), **{f"selected_{k}": v for k, v in sorted(selection_counts.items())}}


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def build_report(metrics: dict[str, Any], groups: list[dict[str, Any]], bad_cases: list[dict[str, Any]]) -> str:
    counts = metrics["preference_counts"]
    all_rates = metrics["preference_proportions_all_32"]
    resolved_rates = metrics["preference_proportions_resolved_29"]
    dims = metrics["dimension_metrics"]
    errors = metrics["major_error_rates"]
    boot = metrics["bootstrap_results"]
    gen = metrics["generation_metrics"]

    dimension_table = markdown_table(
        ["维度", "Base 均值", "Base 中位数", "LoRA 均值", "LoRA 中位数", "范围"],
        [[d, dims["base"][d]["mean"], dims["base"][d]["median"], dims["lora"][d]["mean"], dims["lora"][d]["median"], "0–" + ("2" if d in {"evidence_boundary", "clarity"} else "3")] for d in DIMENSIONS],
    )
    bootstrap_table = markdown_table(
        ["指标（LoRA−Base）", "均值差", "95% percentile CI", "解释"],
        [[name, value["mean_difference_lora_minus_base"], value["ci_95_percentile"], value["interpretation"]] for name, value in boot.items()],
    )
    generation_table = markdown_table(
        ["Variant", "EOS", "触顶", "严重重复", "generation_complete", "平均 tokens", "中位 tokens"],
        [[v, pct(gen[v]["eos_completion_rate"]), pct(gen[v]["max_new_tokens_rate"]), pct(gen[v]["severe_repetition_rate"]), pct(gen[v]["generation_complete_rate"]), gen[v]["mean_output_tokens"], gen[v]["median_output_tokens"]] for v in ("base", "lora")],
    )

    def group_table(group_by: str) -> str:
        selected = [row for row in groups if row["group_by"] == group_by]
        return markdown_table(
            ["分组", "Variant", "n", "技术", "指令", "证据", "清晰", "B/L/T/U", "重大错误"],
            [[r["group_value"], r["variant"], r["n"], r["technical_correctness_mean"], r["instruction_completion_mean"], r["evidence_boundary_mean"], r["clarity_mean"], f"{r['preference_base_count']}/{r['preference_lora_count']}/{r['preference_tie_count']}/{r['preference_uncertain_count']}", r["major_factual_error_count"]] for r in selected],
        )

    domain_base = {r["group_value"]: r for r in groups if r["group_by"] == "domain" and r["variant"] == "base"}
    domain_lora = {r["group_value"]: r for r in groups if r["group_by"] == "domain" and r["variant"] == "lora"}
    trends = sorted(
        ((name, rounded(domain_lora[name]["technical_correctness_mean"] - domain_base[name]["technical_correctness_mean"])) for name in domain_base),
        key=lambda item: item[1], reverse=True,
    )
    trend_text = "；".join(f"{name} 技术正确性均值差 {diff:+.3f}" for name, diff in trends)
    selected_bad = [row for row in bad_cases if row["analysis_focus"]]
    bad_table = markdown_table(
        ["sample_id", "重点类型", "标签", "裁判结果", "生成行为"],
        [[row["sample_id"], row["analysis_focus"], row["tags"], row["judge_result"], row["generation_behavior"]] for row in selected_bad],
    )

    return f"""# V2.0.3d-3 Base/LoRA 最终评测报告

## 1. 实验目标

在不重新推理、不修改冻结输出且不再次调用裁判 API 的前提下，对 32 条 Primary Holdout 的冻结多模型盲评结果统一解盲，描述 Base 与 LoRA 在当前样本和当前裁判协议下的偏好、四维评分、重大事实错误与生成行为。

## 2. 冻结输入与公平性

解盲前已验证：multi-judge 状态为 `blind_multi_judge_results_frozen_before_unblinding`，样本 32、分歧 26、still_uncertain 3、API 错误 0；`final_blind_scores` 与 `blind_mapping` 的 SHA-256 分别匹配各自冻结 manifest。32 个 ID 无遗漏、无重复、逐一映射，且不含 4 条 generation calibration exposed 样本。Coverage 与 Holdout 不合并为总分。

## 3. 评测方法

四维冻结分数来自最终盲评聚合：无复裁样本取两裁判均值，有复裁样本取三裁判中位数。偏好严格使用冻结 `final_preference`，不以维度分覆盖。配对 bootstrap 以 32 个 sample pair 为重采样单位，10,000 次，seed={BOOTSTRAP_SEED}，报告 LoRA−Base 均值差和 95% percentile CI。偏好不是连续伪分数，未做偏好 bootstrap。

## 4. 模型裁判与一致性

前两裁判 preference 完全一致率为 46.875%，Cohen’s kappa={metrics['judge_reliability']['cohen_kappa']:.3f}；26/32 进入第三裁判，仍有 3 条 `still_uncertain`。未进行人工复核。第二和第三裁判来自同一 API 提供商的不同模型 ID，可能共享训练偏差、技术盲点和表达偏好；因此裁判一致性较弱，结论强度必须受限。

## 5. Primary Holdout 偏好结果

全部 32 条：Base {counts['base']}（{pct(all_rates['base'])}）、LoRA {counts['lora']}（{pct(all_rates['lora'])}）、tie {counts['tie']}（{pct(all_rates['tie'])}）、uncertain {counts['uncertain']}（{pct(all_rates['uncertain'])}），分母为 32。

仅 29 条已解决样本：Base {pct(resolved_rates['base'])}、LoRA {pct(resolved_rates['lora'])}、tie {pct(resolved_rates['tie'])}，分母为 29；3 条 uncertain 被排除且未计入 tie。

## 6. 各维度评分

{dimension_table}

四维均分别报告；未构造一个可掩盖重大事实错误的唯一综合总分。

## 7. 重大事实错误

Base：{errors['base']['count']}/32（{pct(errors['base']['rate'])}）；LoRA：{errors['lora']['count']}/32（{pct(errors['lora']['rate'])}）。该指标独立于表达长度与生成完整性。

## 8. 配对 Bootstrap

{bootstrap_table}

这里不使用“统计显著”措辞；CI 是否包含 0 只用于限定当前样本中的不确定性。

## 9. 分领域结果

{group_table('domain')}

六领域描述性趋势：{trend_text}。各领域 n 仅 5–6，不作普遍性结论。

## 10. 分任务结果

{group_table('task_type')}

各任务组 n 仅 4–8，只作描述。

## 11. 分难度结果

{group_table('difficulty')}

难度分组仍为小样本，不外推。

## 12. 生成行为

{generation_table}

生成完整性不等于技术正确性。Base 回答较长不自动代表更好，LoRA 回答较短也不自动代表更好；重复、截断和事实错误是不同维度。

## 13. 自动规则评分为何不作为核心结论

V2.0.3c 的精确表达匹配在 Primary Holdout 上几乎没有区分度，且规则命中不等于完整技术正确性。它适合作为格式、重复、截断和冻结表达覆盖的诊断，不代表真实准确率，因此本报告以冻结盲评维度和偏好为核心，同时保留规则结果作为辅助行为证据。

## 14. Bad Case

`bad_case_analysis.csv` 覆盖 32 条并允许多标签；其中选出 {len(selected_bad)} 条重点案例，满足 LoRA 较好、Base 较好、双方较差、still_uncertain 与“生成行为差异明显但技术接近”等分析角色（若类别客观不足则以实际数量为准）。

{bad_table}

每条的能力点、Base/LoRA 问题、裁判结果、生成行为和数据/训练/部署启示见 CSV。文本依据冻结裁判 rationale 和冻结生成元数据，不修改原回答。

## 15. 当前可以支持的结论

### 明确支持

- 在当前 32 条 Primary Holdout 与当前模型裁判协议下，可以明确报告实际测得的偏好计数、四维得分、重大错误率和生成行为差异。
- 当前样本中 LoRA 获得更多已解决偏好，并呈现更少严重重复、无触顶和更高 generation_complete；范围仅限当前数据与协议。

### 谨慎支持

- 技术正确性、证据边界与重大事实错误率的配对 CI 未包含 0，且偏好计数方向相同，共同提示 LoRA 在当前样本中的有利趋势；但这仍受 32 条样本和裁判偏差限制。
- 指令完成度与清晰度的 CI 包含 0，当前样本不能排除无差异；同时前两裁判一致性较弱，因此不把趋势升级为广泛能力结论。

## 16. 当前不能支持的结论

- 不能声称 LoRA 全面提升所有能力或结果可推广到所有工程任务。
- 不能声称人工复核已经完成。
- 不能把自动规则分解释为真实准确率。
- 不能把模型裁判结果称为客观证明，也不能声称多个裁判高度一致。

## 17. 项目局限

- 样本仅 32 条，领域和任务子组更小。
- preference 一致率 46.875%、kappa 约 0.234，26/32 需要第三裁判，3 条仍不确定。
- 未进行人工复核；第二与第三裁判虽模型 ID 不同，但来自同一 API 提供商。
- 模型裁判可能共享训练偏差、技术盲点、提示敏感性和表达偏好。
- Bootstrap 描述的是当前 32 对样本，不消除样本选择和裁判偏差。

## 18. 下一步优化建议

优先对 3 条 uncertain 和双方重大错误样本做独立人工复核；扩充各领域独立 Holdout，预注册复核协议；围绕证据边界、指令完成与事实错误补充高质量反例；部署侧分别监控重复、触顶、长度与技术质量，避免用单一生成完整率代替效果判断。
"""


def main() -> None:
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(UNBLINDED_PATH)
    if len(rows) != 32 or len({row["sample_id"] for row in rows}) != 32:
        raise ValueError("unblinded results must contain 32 unique rows")
    unblinded_by_id = index_unique(rows, "unblinded")

    raw_manifest = load_json(RAW_MANIFEST_PATH)
    run_dir = PROJECT_ROOT / raw_manifest["run_directory"]
    base_all = load_jsonl(run_dir / "base_holdout.jsonl")
    lora_all = load_jsonl(run_dir / "lora_holdout.jsonl")
    # Read and validate all four frozen raw files, without altering any of them.
    raw_files = {
        "base_coverage.jsonl": load_jsonl(run_dir / "base_coverage.jsonl"),
        "base_holdout.jsonl": base_all,
        "lora_coverage.jsonl": load_jsonl(run_dir / "lora_coverage.jsonl"),
        "lora_holdout.jsonl": lora_all,
    }
    for name, raw_rows in raw_files.items():
        frozen = raw_manifest["raw_result_files"][name]
        if len(raw_rows) != frozen["count"] or sha256_file(run_dir / name) != frozen["sha256"]:
            raise ValueError(f"frozen raw artifact mismatch: {name}")
    base_by_id = index_unique(base_all, "base_holdout")
    lora_by_id = index_unique(lora_all, "lora_holdout")

    repetition = raw_manifest["full_inference_repetition_diagnostics"]["summary"]
    base_rep = set(repetition["base_holdout"]["obvious_repetition_sample_ids"])
    lora_rep = set(repetition["lora_holdout"]["obvious_repetition_sample_ids"])
    base_behavior = {sample_id: generation_behavior(base_by_id[sample_id], base_rep) for sample_id in unblinded_by_id}
    lora_behavior = {sample_id: generation_behavior(lora_by_id[sample_id], lora_rep) for sample_id in unblinded_by_id}

    pair_rows = pairwise_rows(rows, base_behavior, lora_behavior)
    write_csv_atomic(PAIRWISE_PATH, list(pair_rows[0]), pair_rows)
    groups = grouped_rows(rows)
    write_csv_atomic(GROUPED_PATH, list(groups[0]), groups)

    final_frozen = load_jsonl(MULTI_DIR / "final_blind_scores.jsonl")
    judge2 = load_jsonl(MULTI_DIR / "judge2_scores.jsonl")
    adjudicator = load_jsonl(MULTI_DIR / "adjudicator_scores.jsonl")
    disagreement = load_jsonl(MULTI_DIR / "disagreement_cases.jsonl")
    judge1 = load_json(PROJECT_ROOT / "reports/v2_0_3/human_review/model_assisted_blind_review.json")
    if [len(judge1), len(judge2), len(adjudicator), len(disagreement), len(final_frozen)] != [32, 32, 26, 26, 32]:
        raise ValueError("frozen judge artifact counts changed")
    mapping_rows = load_json(run_dir / "blind_mapping.json")
    mapping_by_id = index_unique(mapping_rows, "blind_mapping")
    frozen_by_id = index_unique(final_frozen, "final_blind_scores")
    rule_pairs = index_unique(load_jsonl(PROJECT_ROOT / "reports/v2_0_3/scoring/paired_rule_scores.jsonl"), "rule pairs")
    bad_cases, bad_counts = bad_case_rows(
        rows, frozen_by_id, mapping_by_id, base_behavior, lora_behavior, rule_pairs
    )
    write_csv_atomic(BAD_CASE_PATH, list(bad_cases[0]), bad_cases)

    counts = preference_counts(rows)
    resolved_count = len(rows) - counts["uncertain"]
    all_rates = {key: rounded(value / len(rows)) for key, value in counts.items()}
    resolved_rates = {key: rounded(counts[key] / resolved_count) for key in ("base", "lora", "tie")}
    bootstrap: dict[str, Any] = {}
    for dimension in DIMENSIONS:
        bootstrap[dimension] = paired_bootstrap(
            [row["lora_scores"][dimension] - row["base_scores"][dimension] for row in rows]
        )
    bootstrap["major_factual_error_rate"] = paired_bootstrap(
        [float(row["lora_major_factual_error"]) - float(row["base_major_factual_error"]) for row in rows]
    )
    comparison = load_json(MULTI_DIR / "judge_comparison.json")
    multi_manifest = load_json(MULTI_DIR / "multi_judge_manifest.json")
    judge_reliability = {
        "preference_exact_agreement_rate": comparison["preference_exact_agreement_rate"],
        "cohen_kappa": comparison["cohen_kappa"],
        "adjudicated_count": multi_manifest["disagreement_sample_count"],
        "still_uncertain_count": multi_manifest["still_uncertain_count"],
        "manual_review_performed": False,
        "judge2_model_id": multi_manifest["judge_model_id"],
        "adjudicator_model_id": multi_manifest["adjudicator_model_id"],
        "same_api_provider_for_judge2_and_adjudicator": True,
    }
    metrics = {
        "schema_version": "v2_0_3d_3",
        "sample_count": 32,
        "resolved_count": resolved_count,
        "uncertain_count": counts["uncertain"],
        "preference_counts": counts,
        "preference_proportions_all_32": all_rates,
        "preference_proportions_resolved_29": resolved_rates,
        "dimension_metrics": {"base": dimension_summary(rows, "base"), "lora": dimension_summary(rows, "lora")},
        "major_error_rates": {
            variant: {
                "count": sum(row[f"{variant}_major_factual_error"] for row in rows),
                "rate": rate(row[f"{variant}_major_factual_error"] for row in rows),
            }
            for variant in ("base", "lora")
        },
        "bootstrap_results": bootstrap,
        "generation_metrics": {
            "base": generation_summary(base_behavior),
            "lora": generation_summary(lora_behavior),
            "definition": "generation_complete means non-error, non-empty, not capped, and no severe repetition; it does not mean technically correct",
        },
        "judge_reliability": judge_reliability,
        "bad_case_counts": bad_counts,
        "evaluation_limitations": [
            "Only 32 Primary Holdout pairs; subgroups are smaller and descriptive.",
            "Preference agreement was 46.875% and Cohen's kappa was about 0.234.",
            "26/32 required adjudication and 3 remain still_uncertain.",
            "No manual review was performed.",
            "Judge 2 and the adjudicator used different model IDs from the same API provider.",
            "Model judges may share training biases, technical blind spots, prompt sensitivity, and style preferences.",
            "Coverage and Holdout remain separate scopes; no combined overall score is reported.",
        ],
    }
    write_json_atomic(METRICS_PATH, metrics)

    domain_chart = []
    for group in groups:
        if group["group_by"] == "domain":
            domain_chart.append({
                "domain": group["group_value"],
                "variant": group["variant"],
                "n": group["n"],
                "technical_correctness_mean": group["technical_correctness_mean"],
            })
    chart = {
        "preference_counts": counts,
        "dimension_means": {variant: {d: metrics["dimension_metrics"][variant][d]["mean"] for d in DIMENSIONS} for variant in ("base", "lora")},
        "major_factual_error_rates": {variant: metrics["major_error_rates"][variant]["rate"] for variant in ("base", "lora")},
        "generation_rates": {variant: {key: metrics["generation_metrics"][variant][key] for key in ("generation_complete_rate", "severe_repetition_rate", "max_new_tokens_rate")} for variant in ("base", "lora")},
        "domain_technical_correctness": domain_chart,
        "bad_case_tag_counts": {key: value for key, value in bad_counts.items() if not key.startswith("selected_")},
    }
    write_json_atomic(CHART_PATH, chart)
    write_text_atomic(REPORT_PATH, build_report(metrics, groups, bad_cases))

    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = "unavailable"
    final_manifest = {
        "schema_version": "v2_0_3d_3",
        "artifact_sha256": {
            "unblinded_multi_judge_scores": sha256_file(UNBLINDED_PATH),
            "final_metrics": sha256_file(METRICS_PATH),
            "final_pairwise_results": sha256_file(PAIRWISE_PATH),
            "grouped_metrics": sha256_file(GROUPED_PATH),
            "bad_case_analysis": sha256_file(BAD_CASE_PATH),
            "final_report": sha256_file(REPORT_PATH),
            "chart_data": sha256_file(CHART_PATH),
            "blind_mapping": sha256_file(run_dir / "blind_mapping.json"),
            "multi_judge_manifest": sha256_file(MULTI_DIR / "multi_judge_manifest.json"),
            "raw_inference_manifest": sha256_file(RAW_MANIFEST_PATH),
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "status": "final_evaluation_frozen",
    }
    write_json_atomic(FINAL_MANIFEST_PATH, final_manifest)
    print(f"wrote final evaluation artifacts for {len(rows)} Primary Holdout pairs")


if __name__ == "__main__":
    main()
