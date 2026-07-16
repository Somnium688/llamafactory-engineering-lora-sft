#!/usr/bin/env python3
"""Verify immutable gates and create the leakage-safe 120-item pilot blueprint."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.training_pilot_common_v2_1 import (
    AUDIT_PATH,
    BLUEPRINT_PATH,
    CATEGORY_QUOTAS,
    DIFFICULTY_QUOTAS,
    DOMAIN_QUOTAS,
    REGISTRY_PATH,
    ROOT,
    SCHEMA_PATH,
    SINGLE_DOMAINS,
    ensure_unique_ids,
    load_json,
    load_json_array,
    relative,
    sha256_file,
    utc_now,
    verify_generation_preflight,
    write_json_atomic,
)


TASK_TYPES = {
    "multi_factor_evidence_boundary": "context_troubleshooting",
    "log_config_state_analysis": "log_analysis",
    "minimal_validation_experiment": "controlled_experiment",
    "insufficient_information": "insufficient_information",
    "structured_output": "structured_output",
    "concept_command_config": "command_config_explanation",
    "concise_complete_answer": "concept_explanation",
}
CAPABILITIES = {
    "multi_factor_evidence_boundary": "区分直接证据、候选原因、冲突信号、未知项与结论边界",
    "log_config_state_analysis": "从日志、配置、状态或实验字段定位组件边界，并保留非决定性干扰信号",
    "minimal_validation_experiment": "设计固定条件、单变量、明确观测量和停止条件的最小验证",
    "insufficient_information": "指出关键缺证、解释其作用并给出补证前的安全动作",
    "structured_output": "在内容正确的同时严格满足可机器解析的目标格式",
    "concept_command_config": "解释概念、命令或配置的适用边界及安全验证方法",
    "concise_complete_answer": "以最短完整表达覆盖关键条件、验证动作和结论边界",
}
GENERAL_BOUNDARIES = [
    "不得编造固定阈值、寄存器、API、标准参数、版本行为或隐藏事实",
    "涉及命令和文件操作时仅给出有范围检查、可逆或只读的安全动作",
    "答案须按自然组织方式区分已知事实、合理假设、最小验证和结论边界，避免固定四段模板",
    "不得引用、复述、改写或猜测任何 V2/V3 评测样本、reference、rubric 或裁判材料",
]


def _remaining_categories() -> list[str]:
    reserved = Counter({
        "log_config_state_analysis": len(SINGLE_DOMAINS),
        "insufficient_information": len(SINGLE_DOMAINS),
        "minimal_validation_experiment": len(SINGLE_DOMAINS),
        "structured_output": len(SINGLE_DOMAINS),
    })
    remaining: list[str] = []
    for category, quota in CATEGORY_QUOTAS.items():
        remaining.extend([category] * (quota - reserved[category]))
    # Interleave large classes so adjacent records do not form category blocks.
    buckets: dict[str, int] = dict(Counter(remaining))
    ordered: list[str] = []
    while sum(buckets.values()):
        for category in CATEGORY_QUOTAS:
            if buckets.get(category, 0):
                ordered.append(category)
                buckets[category] -= 1
    return ordered


def build_blueprint() -> list[dict[str, Any]]:
    reserved_order = (
        "log_config_state_analysis",
        "insufficient_information",
        "minimal_validation_experiment",
        "structured_output",
    )
    remaining = iter(_remaining_categories())
    raw: list[tuple[str, int, str]] = []
    for domain, quota in DOMAIN_QUOTAS.items():
        for domain_index in range(1, quota + 1):
            category = reserved_order[domain_index - 1] if domain in SINGLE_DOMAINS and domain_index <= 4 else next(remaining)
            raw.append((domain, domain_index, category))

    difficulty_values = ["easy"] * 24 + ["medium"] * 72 + ["hard"] * 24
    # Deterministic spread: medium is common, with easy/hard distributed across domains.
    difficulty_values = [difficulty_values[(index * 49) % 120] for index in range(120)]
    if Counter(difficulty_values) != Counter(DIFFICULTY_QUOTAS):
        raise AssertionError("difficulty permutation is not bijective")

    family_counts: defaultdict[str, int] = defaultdict(int)
    blueprint: list[dict[str, Any]] = []
    extra_multi_factor_designs = 18
    for global_index, ((domain, domain_index, category), difficulty) in enumerate(zip(raw, difficulty_values), 1):
        family_number = (domain_index + 1) // 2
        family_id = f"{domain}_synthetic_family_{family_number:03d}"
        family_counts[family_id] += 1
        output_type = "json" if category == "structured_output" and domain_index % 2 else (
            "fixed_fields" if category == "structured_output" else "free_text"
        )
        capabilities = [CAPABILITIES[category]]
        add_multi_factor = category == "multi_factor_evidence_boundary" or extra_multi_factor_designs > 0
        if category != "multi_factor_evidence_boundary" and extra_multi_factor_designs > 0:
            extra_multi_factor_designs -= 1
        if add_multi_factor:
            capabilities.append("设计至少两个可由输入证据区分的共同影响因素，禁止把所有因素都断言为根因")
        blueprint.append({
            "candidate_id": f"v21_{domain}_{domain_index:04d}",
            "domain": domain,
            "primary_category": category,
            "task_type": TASK_TYPES[category],
            "difficulty": difficulty,
            "scenario_family_id": family_id,
            "abstract_capabilities": capabilities,
            "output_format_requirements": {
                "type": output_type,
                "must_be_valid_target_format": category == "structured_output",
                "prefer_concise_complete_answer": True,
            },
            "general_technical_boundaries": GENERAL_BOUNDARIES,
        })
    ensure_unique_ids(blueprint, "candidate_id")
    if max(family_counts.values()) > 3 or len(family_counts) < 60:
        raise AssertionError("scenario family construction violates pilot limits")
    return blueprint


def validate_blueprint_quotas(blueprint: list[dict[str, Any]]) -> None:
    checks = {
        "domain": (Counter(row["domain"] for row in blueprint), Counter(DOMAIN_QUOTAS)),
        "category": (Counter(row["primary_category"] for row in blueprint), Counter(CATEGORY_QUOTAS)),
        "difficulty": (Counter(row["difficulty"] for row in blueprint), Counter(DIFFICULTY_QUOTAS)),
    }
    for label, (actual, expected) in checks.items():
        if actual != expected:
            raise ValueError(f"blueprint {label} quota mismatch: {dict(actual)}")
    families = Counter(row["scenario_family_id"] for row in blueprint)
    if len(families) < 60 or max(families.values()) > 3:
        raise ValueError("blueprint family distribution is invalid")
    for domain in SINGLE_DOMAINS:
        categories = {row["primary_category"] for row in blueprint if row["domain"] == domain}
        required = {
            "log_config_state_analysis", "insufficient_information",
            "minimal_validation_experiment", "structured_output",
        }
        if not required <= categories:
            raise ValueError(f"{domain}: missing mandatory single-domain coverage")


def scan_blueprint_isolation(blueprint: list[dict[str, Any]], root: Path = ROOT) -> dict[str, Any]:
    serialized = json.dumps(blueprint, ensure_ascii=False, separators=(",", ":"))
    serialized_folded = serialized.casefold()
    registry = load_json(root / REGISTRY_PATH.relative_to(ROOT))
    forbidden_hashes = [item["sha256"] for item in registry["artifacts"].values()]
    hash_hits = [value for value in forbidden_hashes if value.casefold() in serialized_folded]
    sample_id_hits: list[str] = []
    long_fragment_hits: list[str] = []
    evaluation_paths = [
        root / "data/evaluation/engineering_eval_coverage_v2.json",
        root / "data/evaluation/engineering_eval_holdout_v2.json",
        root / "data/evaluation/engineering_eval_holdout_v3.json",
    ]
    for path in evaluation_paths:
        for row in load_json_array(path):
            sample_id = str(row.get("id", ""))
            if sample_id and sample_id.casefold() in serialized_folded:
                sample_id_hits.append(sample_id)
            for field in ("instruction", "input", "reference_answer"):
                text = str(row.get(field, "")).strip()
                for start in range(0, max(0, len(text) - 79), 40):
                    fragment = text[start:start + 80]
                    if len(fragment) == 80 and fragment.casefold() in serialized_folded:
                        long_fragment_hits.append(f"{sample_id}:{field}:{start}")
    status = "pass" if not (hash_hits or sample_id_hits or long_fragment_hits) else "fail"
    return {
        "status": status,
        "scanned_at": utc_now(),
        "blueprint_path": relative(BLUEPRINT_PATH),
        "blueprint_sha256": None,
        "candidate_count": len(blueprint),
        "evaluation_sources_used_as_generation_input": False,
        "evaluation_files_opened_only_for_local_isolation_scan": [relative(path) for path in evaluation_paths],
        "sample_id_hit_count": len(sample_id_hits),
        "long_text_fragment_hit_count": len(long_fragment_hits),
        "registered_hash_literal_hit_count": len(hash_hits),
        "forbidden_content_present": status != "pass",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="replace only generated blueprint/audit artifacts")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not SCHEMA_PATH.is_file():
        raise ValueError(f"candidate schema is missing: {SCHEMA_PATH}")
    if not args.force and (BLUEPRINT_PATH.exists() or AUDIT_PATH.exists()):
        raise ValueError("prepare outputs already exist; pass --force to regenerate deterministic artifacts")
    preflight = verify_generation_preflight()
    blueprint = build_blueprint()
    validate_blueprint_quotas(blueprint)
    audit = scan_blueprint_isolation(blueprint)
    if audit["status"] != "pass":
        raise ValueError("blueprint isolation scan failed")
    write_json_atomic(BLUEPRINT_PATH, blueprint)
    audit["blueprint_sha256"] = sha256_file(BLUEPRINT_PATH)
    audit["schema_path"] = relative(SCHEMA_PATH)
    audit["schema_sha256"] = sha256_file(SCHEMA_PATH)
    audit["preflight"] = preflight
    write_json_atomic(AUDIT_PATH, audit)
    print(f"prepare_status=pass candidates={len(blueprint)} families={len(set(x['scenario_family_id'] for x in blueprint))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
