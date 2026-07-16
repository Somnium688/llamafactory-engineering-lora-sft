#!/usr/bin/env python3
"""Pair Base/LoRA rule scores, summarize separate scopes, and bootstrap pairs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.inference_contract import GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS


DEFAULT_SCORE_DIR = PROJECT_ROOT / "reports/v2_0_3/scoring"
DEFAULT_REPORT = PROJECT_ROOT / "docs/v2_0_3c_rule_scoring_report.md"
BOOTSTRAP_SEED = 20260715
BOOTSTRAP_ITERATIONS = 10_000


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _rate(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def _round(value: float | None) -> float | None:
    return round(value, 6) if value is not None else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    coverage = [float(row["rubric_score"]["required_coverage"]) for row in rows]
    abstentions = [
        bool(row["abstention_score"]["abstention_strict_pass"])
        for row in rows
        if row["abstention_score"]["should_abstain"]
    ]
    tokens = [int(row["generation_behavior"]["output_tokens"]) for row in rows]
    return {
        "count": len(rows),
        "mean_required_coverage": _round(statistics.fmean(coverage)),
        "median_required_coverage": _round(statistics.median(coverage)),
        "all_required_matched_rate": _round(_rate([row["rubric_score"]["all_required_matched"] for row in rows])),
        "technical_strict_pass_rate": _round(_rate([row["rubric_score"]["technical_strict_pass"] for row in rows])),
        "format_valid_rate": _round(_rate([row["format_score"]["format_valid"] for row in rows])),
        "abstention_count": len(abstentions),
        "abstention_strict_pass_rate": _round(_rate(abstentions)),
        "forbidden_hit_rate": _round(_rate([row["rubric_score"]["forbidden_hit"] for row in rows])),
        "eos_completion_rate": _round(_rate([row["generation_behavior"]["eos_completed"] for row in rows])),
        "max_token_rate": _round(_rate([row["generation_behavior"]["hit_max_new_tokens"] for row in rows])),
        "severe_repetition_rate": _round(_rate([row["generation_behavior"]["severe_repetition"] for row in rows])),
        "generation_complete_rate": _round(_rate([row["generation_behavior"]["generation_complete"] for row in rows])),
        "mean_output_tokens": _round(statistics.fmean(tokens)),
        "median_output_tokens": _round(statistics.median(tokens)),
    }


def _category(base: bool, lora: bool) -> str:
    if base and lora:
        return "both"
    if base:
        return "base_only"
    if lora:
        return "lora_only"
    return "neither"


def pair_rows(base: list[dict[str, Any]], lora: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if [row["sample_id"] for row in base] != [row["sample_id"] for row in lora]:
        raise ValueError("Base/LoRA sample pairing is incomplete or out of order")
    pairs: list[dict[str, Any]] = []
    for left, right in zip(base, lora):
        bc = float(left["rubric_score"]["required_coverage"])
        lc = float(right["rubric_score"]["required_coverage"])
        comparison = "lora_win" if lc > bc else "base_win" if bc > lc else "tie"
        pairs.append({
            "sample_id": left["sample_id"],
            "dataset_track": left["dataset_track"],
            "domain": left["domain"],
            "task_type": left["task_type"],
            "difficulty": left["difficulty"],
            "required_coverage_base": bc,
            "required_coverage_lora": lc,
            "required_coverage_diff_lora_minus_base": lc - bc,
            "required_matched_diff_lora_minus_base": right["rubric_score"]["required_matched"] - left["rubric_score"]["required_matched"],
            "required_coverage_outcome": comparison,
            "technical_strict_pass": _category(left["rubric_score"]["technical_strict_pass"], right["rubric_score"]["technical_strict_pass"]),
            "format_valid": _category(left["format_score"]["format_valid"], right["format_score"]["format_valid"]),
            "forbidden_hit": _category(left["rubric_score"]["forbidden_hit"], right["rubric_score"]["forbidden_hit"]),
            "generation_complete": _category(left["generation_behavior"]["generation_complete"], right["generation_behavior"]["generation_complete"]),
            "severe_repetition": _category(left["generation_behavior"]["severe_repetition"], right["generation_behavior"]["severe_repetition"]),
            "hit_max_new_tokens": _category(left["generation_behavior"]["hit_max_new_tokens"], right["generation_behavior"]["hit_max_new_tokens"]),
            "base": left,
            "lora": right,
        })
    return pairs


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - position) + ordered[high] * (position - low)


def bootstrap_pair_difference(
    pairs: list[dict[str, Any]], extractor: Callable[[dict[str, Any]], float], rng: random.Random
) -> dict[str, Any]:
    differences = [extractor(pair) for pair in pairs]
    draws: list[float] = []
    for _ in range(BOOTSTRAP_ITERATIONS):
        draws.append(statistics.fmean(differences[rng.randrange(len(differences))] for _ in differences))
    estimate = statistics.fmean(differences)
    lower = _percentile(draws, 0.025)
    upper = _percentile(draws, 0.975)
    return {
        "mean_difference_lora_minus_base": _round(estimate),
        "ci_95_percentile": [_round(lower), _round(upper)],
        "ci_includes_zero": lower <= 0 <= upper,
        "interpretation": "当前样本不能排除无差异" if lower <= 0 <= upper else "区间未包含 0（仅描述当前规则指标）",
        "seed": BOOTSTRAP_SEED,
        "iterations": BOOTSTRAP_ITERATIONS,
        "resampling_unit": "sample_pair",
    }


def _scope_rows(rows: list[dict[str, Any]], scope: str) -> list[dict[str, Any]]:
    if scope == "coverage_60":
        return rows
    excluded = set(GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS)
    return [row for row in rows if row["sample_id"] not in excluded] if scope == "primary_holdout_32" else rows


def _grouped(rows: list[dict[str, Any]], dimension: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[dimension])].append(row)
    return {key: summarize(value) for key, value in sorted(grouped.items())}


def _bad_case_tags(pair: dict[str, Any]) -> list[str]:
    tags: list[str] = []
    outcome = pair["required_coverage_outcome"]
    if outcome == "lora_win": tags.append("lora_rule_improved")
    if outcome == "base_win": tags.append("base_rule_better")
    if pair["required_coverage_base"] < 0.5 and pair["required_coverage_lora"] < 0.5: tags.append("both_low")
    if outcome == "tie" and pair["generation_complete"] in {"base_only", "lora_only"}: tags.append("rule_tie_generation_diff")
    if pair["forbidden_hit"] != "neither": tags.append("forbidden_claim")
    if pair["format_valid"] != "both": tags.append("format_failure")
    for side in ("base", "lora"):
        abstain = pair[side]["abstention_score"]
        if abstain["should_abstain"] and not abstain["abstention_strict_pass"]:
            tags.append("abstention_failure"); break
    if pair["severe_repetition"] != "neither": tags.append("severe_repetition")
    if pair["hit_max_new_tokens"] != "neither": tags.append("max_token_truncation")
    return tags


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.1f}%"


def _scope_table(scope: dict[str, Any]) -> str:
    lines = [
        "| Variant | 技术覆盖率 | 严格通过率 | 格式率 | Forbidden | 重复 | 触顶 | 生成完整 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in ("base", "lora"):
        value = scope[variant]["overall"]
        lines.append(
            f"| {variant} | {value['mean_required_coverage']:.3f} | {_pct(value['technical_strict_pass_rate'])} | "
            f"{_pct(value['format_valid_rate'])} | {_pct(value['forbidden_hit_rate'])} | "
            f"{_pct(value['severe_repetition_rate'])} | {_pct(value['max_token_rate'])} | {_pct(value['generation_complete_rate'])} |"
        )
    return "\n".join(lines)


def _scope_detail_table(scope: dict[str, Any]) -> str:
    lines = [
        "| Variant | 覆盖率中位数 | 全 required 命中 | 拒答严格通过（n） | EOS 完成 | 平均 tokens | 中位 tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in ("base", "lora"):
        value = scope[variant]["overall"]
        lines.append(
            f"| {variant} | {value['median_required_coverage']:.3f} | {_pct(value['all_required_matched_rate'])} | "
            f"{_pct(value['abstention_strict_pass_rate'])} ({value['abstention_count']}) | "
            f"{_pct(value['eos_completion_rate'])} | {value['mean_output_tokens']:.1f} | {value['median_output_tokens']:.1f} |"
        )
    return "\n".join(lines)


def _group_markdown(summary: dict[str, Any], dimension: str) -> str:
    lines = ["| 范围 | 分组 | Variant | n | 平均覆盖率 | 严格通过率 |", "| --- | --- | --- | ---: | ---: | ---: |"]
    for scope_name, scope in summary["scopes"].items():
        for variant in ("base", "lora"):
            for group, value in scope[variant]["by_" + dimension].items():
                lines.append(f"| {scope_name} | {group} | {variant} | {value['count']} | {value['mean_required_coverage']:.3f} | {_pct(value['technical_strict_pass_rate'])} |")
    return "\n".join(lines)


def build_report(summary: dict[str, Any]) -> str:
    scopes = summary["scopes"]
    boot = summary["bootstrap"]
    wins = summary["paired_outcomes"]
    return f"""# V2.0.3c 自动规则评分报告

## 1. 输入与冻结验证

四份冻结原始输出 SHA-256、60/36/60/36 数量、样本顺序、Prompt SHA、错误/空响应、生成配置、两份冻结 Manifest、盲化文件及 Primary 32 / Secondary 36 政策均验证通过后才执行评分。原始回答未清洗、截断、修补或改写。

## 2. 评分方法

使用 NFKC、casefold、标点/空白归一化后的冻结表达精确匹配，并保留局部否定窗口。每个 required concept 最多命中一次；optional 不进入分母；forbidden 命中保留 required 结果但令严格技术通过失败。格式、拒答、技术覆盖与生成行为分开记录；未使用编辑距离、语义模型或 LLM-as-a-Judge。

## 3. Coverage结果

{_scope_table(scopes['coverage_60'])}

{_scope_detail_table(scopes['coverage_60'])}

配对规则 LoRA win/tie/loss：{wins['coverage_60']['lora_win']}/{wins['coverage_60']['tie']}/{wins['coverage_60']['base_win']}。

## 4. Primary Holdout 32结果

{_scope_table(scopes['primary_holdout_32'])}

{_scope_detail_table(scopes['primary_holdout_32'])}

配对规则 LoRA win/tie/loss：{wins['primary_holdout_32']['lora_win']}/{wins['primary_holdout_32']['tie']}/{wins['primary_holdout_32']['base_win']}。本范围排除四条 generation calibration exposed 样本。

## 5. Secondary Holdout 36结果

{_scope_table(scopes['secondary_holdout_36'])}

{_scope_detail_table(scopes['secondary_holdout_36'])}

配对规则 LoRA win/tie/loss：{wins['secondary_holdout_36']['lora_win']}/{wins['secondary_holdout_36']['tie']}/{wins['secondary_holdout_36']['base_win']}。该范围是补充结果。

## 6. 分领域结果

{_group_markdown(summary, 'domain')}

## 7. 分任务结果

{_group_markdown(summary, 'task_type')}

## 8. 分难度结果

{_group_markdown(summary, 'difficulty')}

## 9. 格式遵循

格式有效率已在三个范围表中独立报告，未计入 required coverage。

## 10. 拒答表现

拒答严格通过率及拒答样本数保存在 `rule_score_comparison.json` 的各范围统计中；只对 `should_abstain=true` 样本计算，依据冻结 required concepts 与 forbidden claims，不增加隐藏规则。

## 11. Forbidden Claims

Forbidden 命中率已独立报告；命中不会删除回答或抹去 required 命中，只会使 technical strict pass 失败。

## 12. 生成完整性

`generation_complete` 仅表示无错误、非空、未触顶且无严重重复，不代表技术正确。

## 13. 重复与长度触顶

严重重复、max token 比例和输出 token 均来自冻结后只读诊断；重复文本不会让同一 required concept 重复计分。

## 14. 配对Bootstrap

固定 seed={BOOTSTRAP_SEED}，以 sample pair 为重采样单位，共 {BOOTSTRAP_ITERATIONS} 次，以下为 LoRA-Base 均值差及 95% percentile CI：

| 范围 | 指标 | 均值差 | 95% CI | 解释 |
| --- | --- | ---: | --- | --- |
""" + "\n".join(
        f"| {scope} | {metric} | {value['mean_difference_lora_minus_base']:.4f} | [{value['ci_95_percentile'][0]:.4f}, {value['ci_95_percentile'][1]:.4f}] | {value['interpretation']} |"
        for scope, metrics in boot.items() for metric, value in metrics.items()
    ) + """

## 15. 自动评分局限

- 规则匹配不等于完整技术正确性。
- 冻结 Rubric 中单表达评分点可能产生假阴性。
- 重复文本可能命中技术词，但同一 concept 不会重复加分。
- 自动规则结果必须由盲化人工审核补充。
- Coverage、Primary Holdout 32 和 Secondary Holdout 36 未合并为单一总分；小样本分组只作描述。
- 当前不是最终项目结论，也不能仅凭自动规则宣称 LoRA 已提升。

## 16. 待人工审核内容

Primary Holdout 32 的静态盲审页面与空白模板已准备；本报告没有读取 mapping 后按模型身份影响评分，也没有代填任何人工评分。
"""


def compare(score_dir: Path = DEFAULT_SCORE_DIR, report_path: Path = DEFAULT_REPORT) -> dict[str, Any]:
    scores = {f"{variant}_{track}": load_jsonl(score_dir / f"{variant}_{track}_scores.jsonl") for variant in ("base", "lora") for track in ("coverage", "holdout")}
    coverage_pairs = pair_rows(scores["base_coverage"], scores["lora_coverage"])
    holdout_pairs = pair_rows(scores["base_holdout"], scores["lora_holdout"])
    excluded = set(GENERATION_CALIBRATION_EXPOSED_SAMPLE_IDS)
    pair_scopes = {
        "coverage_60": coverage_pairs,
        "primary_holdout_32": [pair for pair in holdout_pairs if pair["sample_id"] not in excluded],
        "secondary_holdout_36": holdout_pairs,
    }
    row_scopes = {
        "coverage_60": {variant: scores[f"{variant}_coverage"] for variant in ("base", "lora")},
        "primary_holdout_32": {variant: _scope_rows(scores[f"{variant}_holdout"], "primary_holdout_32") for variant in ("base", "lora")},
        "secondary_holdout_36": {variant: scores[f"{variant}_holdout"] for variant in ("base", "lora")},
    }
    if [len(pair_scopes[key]) for key in ("coverage_60", "primary_holdout_32", "secondary_holdout_36")] != [60, 32, 36]:
        raise ValueError("scope counts are not Coverage=60, Primary=32, Secondary=36")
    scopes: dict[str, Any] = {}
    for scope_name, variants in row_scopes.items():
        scopes[scope_name] = {}
        for variant, rows in variants.items():
            scopes[scope_name][variant] = {
                "overall": summarize(rows),
                "by_domain": _grouped(rows, "domain"),
                "by_task_type": _grouped(rows, "task_type"),
                "by_difficulty": _grouped(rows, "difficulty"),
            }
    rng = random.Random(BOOTSTRAP_SEED)
    extractors = {
        "required_coverage_mean_difference": lambda pair: pair["required_coverage_diff_lora_minus_base"],
        "technical_strict_pass_rate_difference": lambda pair: float(pair["lora"]["rubric_score"]["technical_strict_pass"]) - float(pair["base"]["rubric_score"]["technical_strict_pass"]),
        "generation_complete_rate_difference": lambda pair: float(pair["lora"]["generation_behavior"]["generation_complete"]) - float(pair["base"]["generation_behavior"]["generation_complete"]),
    }
    bootstrap = {scope: {metric: bootstrap_pair_difference(pairs, extractor, rng) for metric, extractor in extractors.items()} for scope, pairs in pair_scopes.items()}
    outcomes = {scope: dict(Counter(pair["required_coverage_outcome"] for pair in pairs)) for scope, pairs in pair_scopes.items()}
    for value in outcomes.values():
        for key in ("lora_win", "base_win", "tie"): value.setdefault(key, 0)
    paired_categories = {
        scope: {
            metric: dict(Counter(pair[metric] for pair in pairs))
            for metric in ("technical_strict_pass", "format_valid", "forbidden_hit", "generation_complete", "severe_repetition", "hit_max_new_tokens")
        }
        for scope, pairs in pair_scopes.items()
    }
    summary = {
        "schema_version": "v2_0_3c",
        "separate_scopes_no_combined_score": True,
        "scopes": scopes,
        "paired_outcomes": outcomes,
        "paired_categories": paired_categories,
        "bootstrap": bootstrap,
    }
    (score_dir / "rule_score_comparison.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (score_dir / "paired_rule_scores.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for pairs in (coverage_pairs, holdout_pairs):
            for pair in pairs:
                public = {key: value for key, value in pair.items() if key not in {"base", "lora"}}
                handle.write(json.dumps(public, ensure_ascii=False, sort_keys=True) + "\n")
    with (score_dir / "bad_case_candidates.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "dataset_track", "domain", "task_type", "difficulty", "tags"])
        writer.writeheader()
        for pair in coverage_pairs + holdout_pairs:
            tags = _bad_case_tags(pair)
            if tags:
                writer.writerow({key: pair[key] for key in ("sample_id", "dataset_track", "domain", "task_type", "difficulty")} | {"tags": ";".join(tags)})
    report_path.write_text(build_report(summary), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-dir", type=Path, default=DEFAULT_SCORE_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = compare(args.score_dir, args.report)
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, ValueError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 2
    print("comparison_status=pass scopes=coverage_60/primary_holdout_32/secondary_holdout_36")
    print(json.dumps(result["paired_outcomes"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
