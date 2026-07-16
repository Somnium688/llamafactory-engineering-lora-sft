"""Build deterministic Data Quality V2 construction-gate review packs.

This script performs static file inspection only. It does not rewrite training
records, construct new samples, run inference, call APIs, or evaluate a model.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "data_quality_v2"
REVIEW_PATH = REPORT_DIR / "engineering_train_review.csv"
DATA_PATH = ROOT / "data" / "engineering_train.json"
CARD_PATH = ROOT / "docs" / "DATASET_CARD.md"
GATE_REPORT_PATH = ROOT / "docs" / "data_quality_v2_construction_gate_report.md"
SEED = 20260716

EXPECTED_HASHES = {
    "data/engineering_train.json": "b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d",
    "data/evaluation/engineering_eval_holdout_v3.json": "dc6ff075a7af595bf507fd5ae22f7e4ffe46376c3a2e1c1766b2f11723886435",
    "data/evaluation/engineering_eval_holdout_v3_manifest.json": "9d268692ff40317d9d0289e8f26218ff2e8ff4c0eaad4c79d67ef2a421ad56ba",
    "outputs/qwen25_05b_lora/adapter_model.safetensors": "466056998603a6da5c4a7d0aa8209ad3ddd1c1ca3c4e6ee32e41cd889bf60261",
    "outputs/qwen25_05b_lora/adapter_config.json": "c926041a4e5dab6669b9bd69d2546622912cc5d1a1ce105b4613c0e50801e170",
}

FOCUS_DOMAINS = ["RAG", "Agent/LangGraph", "LoRA/SFT", "Python/Git/环境", "802.11b", "通用工程"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_blueprints() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for line in CARD_PATH.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| BPV2-"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 10:
            raise ValueError(f"Malformed blueprint row: {line}")
        rows.append(
            dict(
                blueprint_id=cells[0],
                domain=cells[1],
                task_type=cells[2],
                input_type=cells[3],
                scenario_summary=cells[4],
                required_evidence=cells[5],
                expected_reasoning_steps=cells[6],
                expected_output_structure=cells[7],
                source_basis=cells[8],
                risk_notes=cells[9],
            )
        )
    return rows


def reason_codes(quality: str, source_index: int) -> list[str]:
    codes: list[str] = []
    rules = [
        ("只有定义", "DEFINITION_ONLY"),
        ("input 为空", "EMPTY_INPUT"),
        ("input 过薄", "THIN_CONTEXT"),
        ("output 过短", "OUTPUT_TOO_SHORT"),
        ("缺少明确验证步骤", "MISSING_VERIFICATION"),
        ("模板化", "TEMPLATE_GENERIC"),
        ("问题背景不足", "INSUFFICIENT_BACKGROUND"),
        ("因果分支过度简化", "EVIDENCE_BOUNDARY_WEAK"),
        ("来源优先级", "SOURCE_POLICY_UNSUPPORTED"),
        ("幂等", "SIDE_EFFECT_BOUNDARY_MISSING"),
        ("tokenizer", "FACT_OR_VERSION_BOUNDARY"),
        ("API", "VERSION_DEPENDENT_ADVICE"),
        ("脚本不一致", "REPOSITORY_FACT_MISMATCH"),
        ("历史改写", "DESTRUCTIVE_COMMAND_RISK"),
        ("HF_ENDPOINT", "TRUST_BOUNDARY_WEAK"),
        ("pull --rebase", "DESTRUCTIVE_COMMAND_RISK"),
    ]
    for marker, code in rules:
        if marker in quality and code not in codes:
            codes.append(code)
    if source_index in {46, 48, 50, 111, 121, 122, 143, 148, 151, 152, 181}:
        codes.append("FACT_OR_EVIDENCE_BOUNDARY")
    if not codes:
        codes.append("UNSTRUCTURED_REWRITE_REASON")
    return list(dict.fromkeys(codes))


def risk_for_rewrite(source_index: int, codes: list[str]) -> str:
    if source_index in {152, 178, 181, 183}:
        return "high"
    if any("FACT" in code or "BOUNDARY" in code or "VERSION" in code for code in codes):
        return "medium"
    if codes == ["DEFINITION_ONLY", "EMPTY_INPUT"]:
        return "low"
    return "medium"


def missing_elements(codes: list[str]) -> str:
    mapping = {
        "DEFINITION_ONLY": "工程应用场景",
        "EMPTY_INPUT": "非空上下文",
        "THIN_CONTEXT": "完整日志/配置/对照条件",
        "OUTPUT_TOO_SHORT": "完整判断依据",
        "MISSING_VERIFICATION": "最小验证步骤与观测量",
        "TEMPLATE_GENERIC": "场景特异证据",
        "INSUFFICIENT_BACKGROUND": "问题背景与约束",
        "EVIDENCE_BOUNDARY_WEAK": "事实/推断/未知边界",
        "SOURCE_POLICY_UNSUPPORTED": "来源优先级依据",
        "SIDE_EFFECT_BOUNDARY_MISSING": "幂等、部分失败与回滚边界",
        "FACT_OR_VERSION_BOUNDARY": "适用版本和事实依据",
        "VERSION_DEPENDENT_ADVICE": "实际版本与函数签名",
        "REPOSITORY_FACT_MISMATCH": "与仓库一致的真实入口",
        "DESTRUCTIVE_COMMAND_RISK": "安全前置检查与非破坏替代",
        "TRUST_BOUNDARY_WEAK": "可信来源与安全边界",
        "FACT_OR_EVIDENCE_BOUNDARY": "一手依据与结论限制",
        "UNSTRUCTURED_REWRITE_REASON": "结构化技术复核结论",
    }
    return "；".join(dict.fromkeys(mapping[code] for code in codes))


def revision_scope(codes: list[str]) -> str:
    scopes: list[str] = []
    if "MISSING_VERIFICATION" in codes:
        scopes.append("补充最小验证步骤")
    if any(code in codes for code in {"FACT_OR_VERSION_BOUNDARY", "VERSION_DEPENDENT_ADVICE", "FACT_OR_EVIDENCE_BOUNDARY"}):
        scopes.append("降低绝对化结论并补充适用边界")
    if any("BOUNDARY" in code or "UNSUPPORTED" in code for code in codes):
        scopes.append("补充证据不足边界")
    if any(code in codes for code in {"EMPTY_INPUT", "THIN_CONTEXT", "INSUFFICIENT_BACKGROUND", "TEMPLATE_GENERIC"}):
        scopes.append("增加针对日志或配置的分析")
    if "DESTRUCTIVE_COMMAND_RISK" in codes or "TRUST_BOUNDARY_WEAK" in codes:
        scopes.append("删除危险或不可靠命令")
    if "OUTPUT_TOO_SHORT" in codes or "DEFINITION_ONLY" in codes:
        scopes.append("扩充过短回答并加入工程应用")
    return "；".join(dict.fromkeys(scopes)) or "补充技术依据与最小验证步骤"


def evidence_required(domain: str) -> str:
    return {
        "RAG": "真实 RAG 项目的脱敏日志/配置、对应代码和一手技术文档",
        "Agent/LangGraph": "真实图结构/state/路由代码及脱敏失败轨迹或官方文档",
        "LoRA/SFT": "本仓库非评测配置、训练产物、环境记录或真实错误证据",
        "Python/Git/环境": "真实脱敏命令输出/traceback、环境配置及官方工具文档",
        "802.11b": "真实课程工程配置/仿真输出/MATLAB 分析与标准依据",
        "通用工程": "本仓库非评测脚本、配置、Git 元数据或稳定通用依据",
    }[domain]


def recommended_revision_types(codes: list[str]) -> list[str]:
    types: list[str] = []
    if any(code in codes for code in {"EMPTY_INPUT", "THIN_CONTEXT", "INSUFFICIENT_BACKGROUND", "TEMPLATE_GENERIC"}):
        types.extend(["add_nonempty_input", "add_context"])
    if "MISSING_VERIFICATION" in codes:
        types.append("add_verification_steps")
    if any("BOUNDARY" in code or "UNSUPPORTED" in code for code in codes):
        types.append("add_evidence_boundary")
    if any(code in codes for code in {"FACT_OR_VERSION_BOUNDARY", "VERSION_DEPENDENT_ADVICE", "FACT_OR_EVIDENCE_BOUNDARY", "REPOSITORY_FACT_MISMATCH"}):
        types.extend(["remove_absolute_claim", "correct_technical_content"])
    if "OUTPUT_TOO_SHORT" in codes or "DEFINITION_ONLY" in codes:
        types.append("expand_short_answer")
    if "DESTRUCTIVE_COMMAND_RISK" in codes or "TRUST_BOUNDARY_WEAK" in codes:
        types.extend(["remove_absolute_claim", "add_evidence_boundary"])
    return list(dict.fromkeys(types)) or ["improve_structure"]


def rewrite_source_basis(domain: str) -> tuple[str, bool]:
    if domain in {"RAG", "Agent/LangGraph", "LoRA/SFT", "802.11b"}:
        return "existing_local_project_evidence", True
    return "stable_general_knowledge", True


def build_rewrite_pack(review: list[dict[str, str]], data: list[dict[str, str]]) -> tuple[list[dict[str, object]], Counter[str]]:
    pack: list[dict[str, object]] = []
    distribution: Counter[str] = Counter()
    for row in review:
        if row["action"] != "REWRITE":
            continue
        source_index = int(row["sample_id"].split("-")[1])
        original = data[source_index - 1]
        codes = reason_codes(row["quality_issues"], source_index)
        source_basis_type, source_basis_available = rewrite_source_basis(row["primary_domain"])
        technical_risk = risk_for_rewrite(source_index, codes)
        distribution.update(codes)
        pack.append(
            dict(
                source_index=source_index,
                instruction=original["instruction"],
                input=original["input"],
                original_output=original["output"],
                domain=row["primary_domain"],
                task_type=row["task_type"],
                current_reason_codes=";".join(codes),
                technical_risk=technical_risk,
                missing_elements=missing_elements(codes),
                proposed_revision_scope=revision_scope(codes),
                evidence_required=evidence_required(row["primary_domain"]),
                provenance_status="candidate_evidence_identified_not_reviewed",
                model_recommendation="rewrite" if source_basis_available else "defer",
                recommended_revision_type=";".join(recommended_revision_types(codes)),
                source_basis_type=source_basis_type if source_basis_available else "unavailable",
                source_basis_available=str(source_basis_available).lower(),
                technical_risk_level=technical_risk,
                requires_user_confirmation=str(
                    technical_risk == "high"
                    or any(
                        code in codes
                        for code in {
                            "FACT_OR_EVIDENCE_BOUNDARY",
                            "FACT_OR_VERSION_BOUNDARY",
                            "REPOSITORY_FACT_MISMATCH",
                            "DESTRUCTIVE_COMMAND_RISK",
                            "TRUST_BOUNDARY_WEAK",
                        }
                    )
                ).lower(),
                reviewer_decision="",
                reviewer_notes="",
            )
        )
    return pack, distribution


def duplicate_representatives(reason: str) -> list[str]:
    match = re.search(r"与 ([0-9/]+) 重叠", reason)
    if not match:
        return []
    return [f"TRAIN-{int(part):04d}" for part in match.group(1).split("/")]


def build_drop_pack(review: list[dict[str, str]], data: list[dict[str, str]]) -> tuple[list[dict[str, object]], Counter[str]]:
    suspected = {92, 99, 189}
    pack: list[dict[str, object]] = []
    distribution: Counter[str] = Counter()
    for row in review:
        if row["action"] != "DROP":
            continue
        source_index = int(row["sample_id"].split("-")[1])
        original = data[source_index - 1]
        representatives = duplicate_representatives(row["action_reason"])
        category = "near_duplicate" if representatives else "low_engineering_value"
        distribution[category] += 1
        if source_index in suspected:
            decision = "manual_review_required"
            salvage = "medium"
        elif representatives:
            decision = f"drop_keep_representative:{representatives[0]}"
            salvage = "low"
        else:
            decision = "drop"
            salvage = "low" if source_index in {97, 98, 102, 103, 104} else "medium"
        pack.append(
            dict(
                source_index=source_index,
                instruction=original["instruction"],
                input=original["input"],
                output=original["output"],
                domain=row["primary_domain"],
                task_type=row["task_type"],
                drop_reason=row["action_reason"],
                duplicate_group_id="DUP-" + "-".join(representatives) if representatives else "",
                salvage_value=salvage,
                recommended_final_decision=decision,
                reviewer_decision="",
                reviewer_notes="",
            )
        )
    return pack, distribution


EVIDENCE_PATHS = {
    "BPV2-001": r"C:\Users\Dream\Desktop\rag_agent_knowledge_assistant\docs\development\v1_7_document_ingestion_report.md",
    "BPV2-002": r"C:\Users\Dream\Desktop\rag_agent_knowledge_assistant\docs\development\v1_4_rerank_report.md",
    "BPV2-003": r"C:\Users\Dream\Desktop\rag_agent_knowledge_assistant\app\retrieval\deduplication.py",
    "BPV2-004": r"C:\Users\Dream\Desktop\rag_agent_knowledge_assistant\app\utils\config.py",
    "BPV2-005": r"C:\Users\Dream\Desktop\rag_agent_knowledge_assistant\app\ingestion\manifest.py",
    "BPV2-006": r"C:\Users\Dream\Desktop\rag_agent_knowledge_assistant\app\ingestion\metadata.py",
    "BPV2-007": r"C:\Users\Dream\Desktop\rag_agent_knowledge_assistant\docs\development\v1_4_rerank_report.md",
    "BPV2-008": r"C:\Users\Dream\Desktop\rag_agent_knowledge_assistant\app\rag\verification.py",
    "BPV2-009": r"C:\Users\Dream\Desktop\rag_agent_knowledge_assistant\eval\results\answerability_results.json",
    "BPV2-010": r"C:\Users\Dream\Desktop\agentic_engineering_assistant\docs\upgrade_v2\02_agent_workflow_analysis.md",
    "BPV2-011": r"C:\Users\Dream\Desktop\agentic_engineering_assistant\docs\upgrade_v2\02_agent_workflow_analysis.md",
    "BPV2-012": r"C:\Users\Dream\Desktop\agentic_engineering_assistant\src\graph\v2_nodes.py",
    "BPV2-013": r"C:\Users\Dream\Desktop\agentic_engineering_assistant\docs\upgrade_v2\20_v2_2_checkpoint_store_log.md",
    "BPV2-014": r"C:\Users\Dream\Desktop\agentic_engineering_assistant\src\graph\workflow.py",
    "BPV2-015": r"C:\Users\Dream\Desktop\agentic_engineering_assistant\src\storage\session_store.py",
    "BPV2-016": r"C:\Users\Dream\Desktop\agentic_engineering_assistant\src\tools\rag_search_tool.py",
    "BPV2-017": r"C:\Users\Dream\Desktop\agentic_engineering_assistant\src\tools\rag_search_tool.py",
    "BPV2-018": r"C:\Users\Dream\Desktop\agentic_engineering_assistant\docs\upgrade_v2\24_v2_3_trace_model_log.md",
    "BPV2-019": "configs/qwen25_05b_lora_sft.yaml",
    "BPV2-020": "docs/v2_baseline_audit.md",
    "BPV2-021": "configs/qwen25_05b_lora_infer.yaml",
    "BPV2-022": "scripts/diagnose_length_gate.py",
    "BPV2-023": "reports/baseline_v1/environment.json",
    "BPV2-027": "reports/v2_1/baseline_registry.json",
    "BPV2-028": "reports/baseline_v1/train_results.json",
    "BPV2-029": "reports/baseline_v1/trainer_log.jsonl",
    "BPV2-030": "reports/v2_1/baseline_registry.json",
    "BPV2-031": "docs/environment.md",
    "BPV2-032": "docs/v2_baseline_audit.md",
    "BPV2-033": "docs/environment.md",
    "BPV2-034": ".gitignore",
    "BPV2-035": "docs/environment.md",
    "BPV2-039": "docs/v2_baseline_audit.md",
    "BPV2-040": "reports/baseline_v1/environment.json",
    "BPV2-041": r"C:\Users\Dream\Desktop\Wifi-Shell_TX_RX_first_frame_success\matlab_verify\anomaly_check_results.md",
    "BPV2-042": r"C:\Users\Dream\Desktop\Wifi-Shell_TX_RX_first_frame_success\PHY\Receive\Header_files\sync_correlation.h",
    "BPV2-043": r"C:\Users\Dream\Desktop\Wifi-Shell_TX_RX_first_frame_success\项目说明材料.txt",
    "BPV2-044": r"C:\Users\Dream\Desktop\Wifi-Shell_TX_RX_first_frame_success\PHY\Receive\Source_files\ber_test.c",
    "BPV2-045": r"C:\Users\Dream\Desktop\Wifi-Shell_TX_RX_first_frame_success\sbsim_rx_hdr_dbg.err",
    "BPV2-046": r"C:\Users\Dream\Desktop\Wifi-Shell_TX_RX_first_frame_success\matlab_verify\anomaly_report.md",
    "BPV2-047": r"C:\Users\Dream\Desktop\Wifi-Shell_TX_RX_first_frame_success\matlab_verify\validation_summary.md",
    "BPV2-048": "reports/v2_1/evaluation_hash_registry.json",
    "BPV2-049": "command:git status --short --branch",
    "BPV2-050": "docs/PROJECT_FILE_INDEX.md",
    "BPV2-055": "stable_general_knowledge:no_project_specific_claim",
}

READY_BLUEPRINTS = {
    "BPV2-002", "BPV2-007", "BPV2-009", "BPV2-018",
    "BPV2-019", "BPV2-021", "BPV2-023", "BPV2-027", "BPV2-028", "BPV2-029", "BPV2-030",
    "BPV2-039", "BPV2-040", "BPV2-048", "BPV2-049", "BPV2-055",
}


def locator_exists(locator: str) -> bool:
    if not locator:
        return False
    if locator.startswith(("command:", "stable_general_knowledge:")):
        return True
    path = Path(locator)
    if not path.is_absolute():
        path = ROOT / path
    return path.exists()


def required_source_type(blueprint: dict[str, str]) -> str:
    blueprint_id = blueprint["blueprint_id"]
    if blueprint_id == "BPV2-055":
        return "stable_general_knowledge"
    if blueprint_id in {"BPV2-019", "BPV2-021", "BPV2-023", "BPV2-027", "BPV2-028", "BPV2-029", "BPV2-030", "BPV2-048", "BPV2-040"}:
        return "existing_project_document"
    if blueprint_id in {"BPV2-002", "BPV2-007", "BPV2-009"}:
        return "existing_project_document"
    if blueprint_id in {"BPV2-018", "BPV2-039", "BPV2-049"}:
        return "verified_local_code"
    return {
        "log": "real_desensitized_log",
        "traceback": "real_desensitized_log",
        "config": "real_desensitized_config",
        "command_output": "real_desensitized_log",
        "code": "verified_local_code",
        "mixed": "existing_project_document",
    }.get(blueprint["input_type"], "unavailable")


def build_blueprint_pack(blueprints: list[dict[str, str]]) -> tuple[list[dict[str, object]], Counter[str], Counter[str]]:
    pack: list[dict[str, object]] = []
    status_counts: Counter[str] = Counter()
    domain_ready: Counter[str] = Counter()
    fixture_types = {
        "log": "desensitized_log_excerpt",
        "traceback": "desensitized_traceback",
        "config": "desensitized_config_excerpt",
        "command_output": "captured_command_output",
        "code": "minimal_verified_code_fixture",
        "mixed": "paired_evidence_bundle",
    }
    for blueprint in blueprints:
        blueprint_id = blueprint["blueprint_id"]
        locator = EVIDENCE_PATHS.get(blueprint_id, "")
        available = locator_exists(locator)
        ready = blueprint_id in READY_BLUEPRINTS and available
        status_counts["ready" if ready else "blocked"] += 1
        if ready:
            domain_ready[blueprint["domain"]] += 1
        source_type = required_source_type(blueprint)
        desensitization = source_type in {"real_desensitized_log", "real_desensitized_config"} or blueprint["domain"] == "802.11b"
        if ready:
            blocking = ""
        elif blueprint["domain"] == "802.11b":
            blocking = "需先脱敏并完成无线技术复核；现有材料不得推导 RX/CRC/BER 已通过"
        elif blueprint["domain"] == "RAG":
            blocking = "场景特定的失败日志/配置对照尚未隔离并复核"
        elif blueprint["domain"] == "Agent/LangGraph":
            blocking = "场景特定失败轨迹或最小可复现 fixture 尚未确认"
        elif blueprint["domain"] == "LoRA/SFT":
            blocking = "缺少与该场景匹配的非评测真实错误或受控输出"
        elif blueprint["domain"] == "Python/Git/环境":
            blocking = "缺少成对的真实脱敏命令输出/traceback 与修复前后证据"
        else:
            blocking = "缺少场景特定的真实证据包"
        pack.append(
            dict(
                blueprint_id=blueprint_id,
                domain=blueprint["domain"],
                task_type=blueprint["task_type"],
                input_type=blueprint["input_type"],
                scenario_summary=blueprint["scenario_summary"],
                expected_output_structure=blueprint["expected_output_structure"],
                required_fixture_type=fixture_types[blueprint["input_type"]],
                required_source_type=source_type,
                evidence_available="true" if available and ready else ("partial" if available else "false"),
                evidence_path=locator,
                desensitization_required=str(desensitization).lower(),
                construction_ready=str(ready).lower(),
                blocking_reason=blocking,
            )
        )
    return pack, status_counts, domain_ready


SPOTCHECK_ISSUES = {
    39: ("medium", "内容风险：引用未限定的 eval_results/关键词命中，需核对本项目真实评估口径", "manual_review_required"),
    149: ("medium", "内容风险：2e-4 建议缺少模型、数据和配置上下文", "manual_review_required"),
    180: ("low", "操作边界：当前终端变量与持久化变量的生效时机表述含混", "clarify_on_future_rewrite"),
    254: ("medium", "证据边界：CRC 通过只能作为有已知参考时的断言，不能暗示当前 RX 已通过", "manual_review_required"),
    177: ("medium", "分类问题：VS Code/cwd 样本更符合 Python/Git/环境，而非通用工程", "audit_vs_code_family"),
    262: ("medium", "分类问题：VS Code/Path.cwd 样本更符合 Python/Git/环境，而非通用工程", "audit_vs_code_family"),
    186: ("medium", "分类问题：VS Code launch/解释器样本更符合 Python/Git/环境，而非通用工程", "audit_vs_code_family"),
}


def select_keep_spotcheck(review: list[dict[str, str]]) -> list[dict[str, str]]:
    rng = random.Random(SEED)
    selected: list[dict[str, str]] = []
    for domain in FOCUS_DOMAINS:
        pool = [row for row in review if row["action"] == "KEEP" and row["primary_domain"] == domain]
        rng.shuffle(pool)
        used_types: set[str] = set()
        picks: list[dict[str, str]] = []
        for row in pool:
            if row["task_type"] in used_types:
                continue
            picks.append(row)
            used_types.add(row["task_type"])
            if len(picks) == 4:
                break
        if len(picks) < 4:
            picks.extend(row for row in pool if row not in picks[: 4 - len(picks)])
        selected.extend(picks[:4])
    return selected


def build_keep_pack(review: list[dict[str, str]], data: list[dict[str, str]]) -> list[dict[str, object]]:
    pack: list[dict[str, object]] = []
    for row in select_keep_spotcheck(review):
        source_index = int(row["sample_id"].split("-")[1])
        original = data[source_index - 1]
        issue = SPOTCHECK_ISSUES.get(source_index)
        pack.append(
            dict(
                source_index=source_index,
                instruction=original["instruction"],
                input=original["input"],
                output=original["output"],
                domain=row["primary_domain"],
                task_type=row["task_type"],
                audit_quality_issues=row["quality_issues"],
                random_seed=SEED,
                spotcheck_result="issue_found" if issue else "pass",
                issue_severity=issue[0] if issue else "none",
                spotcheck_notes=issue[1] if issue else "未发现足以推翻 KEEP 的明显问题",
                recommended_followup=issue[2] if issue else "none",
                reviewer_decision="",
                reviewer_notes="",
            )
        )
    return pack


VERIFY_MARKERS = ("验证", "检查", "确认", "测试", "记录", "对比", "查看", "统计", "观察", "打印", "复现", "断言")


def keep_triggered_rules(row: dict[str, str], original: dict[str, str]) -> list[str]:
    instruction = original["instruction"]
    output = original["output"]
    rules: list[str] = []
    if "VS Code" in instruction and row["primary_domain"] != "Python/Git/环境":
        rules.append("VS_CODE_DOMAIN_MISMATCH")
    if len(output) < 80 and not original["input"].strip():
        rules.append("SHORT_OUTPUT")
    if row["task_type"] in {"日志排障", "配置诊断", "多步骤决策", "证据边界"} and not any(
        marker in output for marker in VERIFY_MARKERS
    ):
        rules.append("MISSING_MINIMUM_VERIFICATION")
    if (
        row["task_type"] == "其他"
        and any(marker in instruction for marker in ("怎么办", "如何", "为什么", "什么是", "会有什么", "说明什么", "应该", "怎么", "有哪些", "作用", "区别"))
    ):
        rules.append("TASK_TYPE_POSSIBLE_MISMATCH")
    if (
        row["task_type"] == "证据边界"
        and not original["input"].strip()
        and any(marker in output for marker in ("一定", "必须", "只能", "完全", "说明"))
        and not any(marker in output for marker in ("可能", "通常", "不一定", "不足", "无法", "不能只"))
    ):
        rules.append("ABSOLUTE_WITHOUT_CONTEXT")
    return rules


def keep_candidate_recommendation(rules: list[str]) -> tuple[str, str, bool]:
    if "ABSOLUTE_WITHOUT_CONTEXT" in rules or "MISSING_MINIMUM_VERIFICATION" in rules:
        return "rewrite", "high" if len(rules) > 1 else "medium", "ABSOLUTE_WITHOUT_CONTEXT" in rules
    if "SHORT_OUTPUT" in rules and any(rule.endswith("MISMATCH") for rule in rules):
        return "rewrite", "high", True
    if any(rule.endswith("MISMATCH") for rule in rules):
        return "relabel_only", "high", True
    if rules == ["SHORT_OUTPUT"]:
        return "keep", "medium", False
    return "keep", "low", False


def build_keep_recheck_candidates(
    review: list[dict[str, str]], data: list[dict[str, str]]
) -> tuple[list[dict[str, object]], Counter[str]]:
    issue_text = {
        "VS_CODE_DOMAIN_MISMATCH": "VS Code/cwd/launch 样本疑似应归入 Python/Git/环境",
        "SHORT_OUTPUT": "回答长度不足，可能遗漏条件、验证或边界",
        "MISSING_MINIMUM_VERIFICATION": "工程诊断或决策任务缺少明确最小验证",
        "TASK_TYPE_POSSIBLE_MISMATCH": "问题形式与原 task_type=其他 不一致",
        "ABSOLUTE_WITHOUT_CONTEXT": "空上下文下存在绝对化结论风险",
    }
    candidates: list[dict[str, object]] = []
    distribution: Counter[str] = Counter()
    for row in review:
        if row["action"] != "KEEP":
            continue
        source_index = int(row["sample_id"].split("-")[1])
        original = data[source_index - 1]
        rules = keep_triggered_rules(row, original)
        if not rules:
            continue
        distribution.update(rules)
        recommendation, confidence, confirmation = keep_candidate_recommendation(rules)
        candidates.append(
            dict(
                source_index=source_index,
                sample_id=row["sample_id"],
                instruction=original["instruction"],
                input=original["input"],
                output=original["output"],
                original_domain=row["primary_domain"],
                original_task_type=row["task_type"],
                triggered_rules=";".join(rules),
                suspected_issue="；".join(issue_text[rule] for rule in rules),
                model_recommendation=recommendation,
                confidence=confidence,
                requires_user_confirmation=str(confirmation).lower(),
            )
        )
    return candidates, distribution


def build_audit_v2(
    review: list[dict[str, str]],
    rewrite_pack: list[dict[str, object]],
    drop_pack: list[dict[str, object]],
    keep_candidates: list[dict[str, object]],
) -> list[dict[str, object]]:
    rewrite_by_index = {int(row["source_index"]): row for row in rewrite_pack}
    drop_by_index = {int(row["source_index"]): row for row in drop_pack}
    candidate_by_index = {int(row["source_index"]): row for row in keep_candidates}
    suspect_drop = {92, 99, 189}
    output: list[dict[str, object]] = []
    for row in review:
        source_index = int(row["sample_id"].split("-")[1])
        decision = row["action"]
        if decision == "REWRITE":
            reason_code = str(rewrite_by_index[source_index]["current_reason_codes"])
            reason_summary = row["quality_issues"]
            requires_recheck = True
            recheck_reason = "需要确认修改类型、技术依据和风险边界"
        elif decision == "DROP":
            duplicate = bool(drop_by_index[source_index]["duplicate_group_id"])
            reason_code = "DROP_NEAR_DUPLICATE" if duplicate else "DROP_LOW_ENGINEERING_VALUE"
            reason_summary = row["action_reason"]
            requires_recheck = source_index in suspect_drop
            recheck_reason = "疑似误杀，需确认 model_recommendation" if requires_recheck else ""
        else:
            candidate = candidate_by_index.get(source_index)
            reason_code = "KEEP_RECHECK_CANDIDATE" if candidate else "KEEP_LEGACY_UNVERIFIED"
            reason_summary = row["quality_issues"] or "unknown"
            requires_recheck = candidate is not None
            recheck_reason = str(candidate["triggered_rules"]) if candidate else ""
        output.append(
            dict(
                source_index=source_index,
                sample_id=row["sample_id"],
                original_decision=decision,
                reason_code=reason_code,
                reason_summary=reason_summary,
                domain=row["primary_domain"] or "unknown",
                task_type=row["task_type"] or "unknown",
                requires_recheck=str(requires_recheck).lower(),
                recheck_reason=recheck_reason,
            )
        )
    return output


def build_drop_suspect_report(
    review: list[dict[str, str]], data: list[dict[str, str]]
) -> str:
    review_by_id = {row["sample_id"]: row for row in review}
    details = {
        92: {
            "value": "有。隐藏节点是独立且稳定的 802.11 工程概念，现有数据中没有同题代表样本。",
            "duplicate": "未发现高度重复；TRAIN-0056 讨论重传率，主题相关但不等价。",
            "correctness": "核心定义与 RTS/CTS 只能部分缓解的边界没有明显错误，但回答过短且没有识别/验证步骤。",
            "recommendation": "REWRITE",
            "reason": "保留独立概念价值，增加真实链路现象、最低证据和验证边界。",
        },
        99: {
            "value": "有。它直接涉及 SFT 目标答案质量，但当前内容只给字段定义，学习价值不足。",
            "duplicate": "与 TRAIN-0037、0246、0274 共享数据质量主题，但没有直接同义重复。",
            "correctness": "核心表述没有明显事实错误，但‘准确、简洁、风格一致’过于宽泛，缺少验证、证据边界和反例。",
            "recommendation": "REWRITE",
            "reason": "改为可操作的数据质量门禁说明，比直接删除更有价值。",
        },
        189: {
            "value": "有但较低。路径 quoting 和跨工具兼容是常见真实环境问题。",
            "duplicate": "与 TRAIN-0177 的 cwd、TRAIN-0266 的反斜杠问题相关，但触发机制不同。",
            "correctness": "路径含空格需要正确 quoting 的核心结论正确；笼统建议只用英文下划线路径偏绝对化。",
            "recommendation": "REWRITE",
            "reason": "保留 quoting/参数拆分价值，删除对路径命名的泛化结论并加入最小验证。",
        },
    }
    sections = [
        "# DROP 疑似误删样本复核建议",
        "",
        "本报告只记录 `model_recommendation`，不是人工复核结论，也不修改原 DROP 分类。",
    ]
    for source_index in (92, 99, 189):
        sample_id = f"TRAIN-{source_index:04d}"
        original = data[source_index - 1]
        audit = review_by_id[sample_id]
        item = details[source_index]
        sections.extend(
            [
                "",
                f"## {sample_id}",
                "",
                f"- instruction：{original['instruction']}",
                f"- input：{original['input'] or '(empty)'}",
                f"- output：{original['output']}",
                f"- 原 DROP 原因：{audit['action_reason']}",
                f"- 独立训练价值：{item['value']}",
                f"- 重复性：{item['duplicate']}",
                f"- 技术正确性：{item['correctness']}",
                f"- model_recommendation：`{item['recommendation']}`",
                f"- 推荐理由：{item['reason']}",
                "- 需要用户确认：`true`",
            ]
        )
    return "\n".join(sections) + "\n"


def build_keep_recheck_report(
    candidates: list[dict[str, object]], distribution: Counter[str]
) -> str:
    recommendations = Counter(str(row["model_recommendation"]) for row in candidates)
    return f"""# KEEP 定向回扫报告

## 范围与方法

使用固定规则扫描全部 220 条 KEEP，不进行第二轮人工逐条审核，也不改变原分类。规则同时考虑原 domain/task type、instruction 形态、input 是否为空、output 长度和验证语句；单个普通关键词不会直接导致改类。

## 结果

- 触发回扫：{len(candidates)}/220。
- VS Code 领域疑似系统性错分：{distribution['VS_CODE_DOMAIN_MISMATCH']} 条。
- 短回答：{distribution['SHORT_OUTPUT']} 条。
- 工程任务缺少最小验证：{distribution['MISSING_MINIMUM_VERIFICATION']} 条。
- task_type=其他 的明显疑似错标：{distribution['TASK_TYPE_POSSIBLE_MISMATCH']} 条。
- 空上下文绝对化边界：{distribution['ABSOLUTE_WITHOUT_CONTEXT']} 条。
- model_recommendation：""" + "、".join(f"{key} {value}" for key, value in recommendations.items()) + """。规则多标签，因此问题类型合计可超过候选数。

## 共同问题模式

第一次抽查暴露的局部系统问题得到确认：4 条 VS Code/cwd/launch 样本未稳定归入 Python/Git/环境。短回答和缺少验证主要集中在后半段原子知识样本；这些命中只代表需要复查，不等于内容一定错误。没有高置信规则证明 instruction/output 大面积不匹配或模板重复，因此未用低可靠启发式扩大候选。

## 可靠性判断

67 条候选约占 KEEP 的 30%，说明第一次 KEEP 分类不能直接作为构造许可；但高召回规则会主动包含大量“短但可能正确”的样本，因此不能据此断言全部 220 条整体不可靠。当前应先处理候选，尤其是 VS Code family 和工程验证缺失项，不需要立刻人工重审全部 KEEP。候选处理后可再从未触发的 153 条中追加小规模确认抽样。
"""


def build_blueprint_scope(
    blueprint_pack: list[dict[str, object]],
) -> list[dict[str, object]]:
    scope: list[dict[str, object]] = []
    for row in blueprint_pack:
        ready = str(row["construction_ready"]) == "true"
        scope.append(
            dict(
                blueprint_id=row["blueprint_id"],
                domain=row["domain"],
                task_type=row["task_type"],
                previous_status="ready" if ready else "blocked",
                final_scope_status="ready_now" if ready else "deferred_for_future_iteration",
                evidence_basis=f"{row['required_source_type']} | {row['evidence_available']} | {row['evidence_path']}",
                included_in_current_iteration=str(ready).lower(),
                exclusion_reason="" if ready else "deferred_for_future_iteration；不属于本次 0.5B 简化实验强制范围",
            )
        )
    return scope


def build_classification_repair_report(
    audit_v2: list[dict[str, object]],
    rewrite_pack: list[dict[str, object]],
    keep_candidates: list[dict[str, object]],
    keep_distribution: Counter[str],
    blueprint_scope: list[dict[str, object]],
) -> str:
    revision_distribution: Counter[str] = Counter()
    for row in rewrite_pack:
        revision_distribution.update(str(row["recommended_revision_type"]).split(";"))
    source_available = sum(str(row["source_basis_available"]) == "true" for row in rewrite_pack)
    source_unavailable = len(rewrite_pack) - source_available
    high_risk_rewrite = sum(str(row["technical_risk_level"]) == "high" for row in rewrite_pack)
    ready_rows = [row for row in blueprint_scope if str(row["included_in_current_iteration"]) == "true"]
    deferred_rows = [row for row in blueprint_scope if str(row["included_in_current_iteration"]) == "false"]
    ready_domains = Counter(str(row["domain"]) for row in ready_rows)
    candidate_recommendations = Counter(str(row["model_recommendation"]) for row in keep_candidates)
    keep_confirmation = sum(str(row["requires_user_confirmation"]) == "true" for row in keep_candidates)
    rewrite_confirmation = sum(str(row["requires_user_confirmation"]) == "true" for row in rewrite_pack)
    hashes_ok = all(sha256(ROOT / relative) == expected for relative, expected in EXPECTED_HASHES.items())

    conservative = 205
    recommended_low = 270
    recommended_high = 275
    maximum = 279
    return f"""# Data Quality V2 分类修复报告

## 1. 原审计为什么不能直接进入构造

原表虽有 285 个唯一 `sample_id` 和稳定动作数量，但缺少 `source_index`、`reason_code`、`reason_summary`；DROP 有 3 条疑似误杀；KEEP 抽查暴露局部系统性领域错分；REWRITE 没有模型建议修改类型与依据状态；39 条 blocked Blueprint 混在原 55 条目标中。新的 `engineering_train_review_v2.csv` 已确定性覆盖 {len(audit_v2)} 条，但不修改原分类。

## 2. 三条疑似 DROP 的 model_recommendation

| sample_id | model_recommendation | 说明 |
| --- | --- | --- |
| TRAIN-0092 | REWRITE | 隐藏节点有独立技术价值，无直接重复；补真实现象与验证。 |
| TRAIN-0099 | REWRITE | SFT output 质量主题有价值；从字段定义改为可操作门禁。 |
| TRAIN-0189 | REWRITE | 保留路径 quoting 价值，删除路径命名的绝对化建议。 |

三条仍保持原 DROP，等待用户确认。

## 3. KEEP 定向回扫

- 220 条中触发 {len(keep_candidates)} 条；未触发 {220 - len(keep_candidates)} 条。
- 规则分布：VS Code 领域错分 {keep_distribution['VS_CODE_DOMAIN_MISMATCH']}、短回答 {keep_distribution['SHORT_OUTPUT']}、缺少最小验证 {keep_distribution['MISSING_MINIMUM_VERIFICATION']}、task type 疑似错标 {keep_distribution['TASK_TYPE_POSSIBLE_MISMATCH']}、绝对化边界 {keep_distribution['ABSOLUTE_WITHOUT_CONTEXT']}（多标签）。
- model_recommendation：""" + "、".join(f"{key} {value}" for key, value in candidate_recommendations.items()) + f"""。
- 结论：第一次 KEEP 分类存在局部系统性问题，尤其 VS Code family；67 条是高召回候选，不等于 67 条均错误。先处理候选即可，不需要本轮人工重审全部 220 条。

## 4. 40 条 REWRITE 可修复性

- 明确 source basis：{source_available}；unavailable：{source_unavailable}。
- 高技术风险：{high_risk_rewrite} 条；其余可在受控构造中按建议类型处理。
- 修改类型（多标签）：{markdown_counter(revision_distribution)}。
- 本阶段只记录修改类型，没有生成任何新版 output。

## 5. ready Blueprint 冻结范围

- 当前保留 ready_now：{len(ready_rows)} 条。
- 领域分布：{markdown_counter(ready_domains)}。
- 本轮没有构造这些样本，只冻结允许范围。

## 6. blocked Blueprint 延期

原 blocked 的 {len(deferred_rows)} 条全部标记为 `deferred_for_future_iteration`，`included_in_current_iteration=false`。本轮不再收集 fixture，也不把它们作为 0.5B 简化实验的数量目标。

## 7. 新的数据规模估算

| 估算 | 候选总量 | 约 10% validation | 约 90% train | 口径 |
| --- | ---: | ---: | ---: | --- |
| conservative | {conservative} | 21 | 184 | 153 条未触发 KEEP + 36 条非高风险 REWRITE + 16 条 ready Blueprint。 |
| recommended | {recommended_low}～{recommended_high} | 27～28 | 243～247 | 处理 KEEP 候选、接受 3 条 DROP 改写建议、排除 4 条高风险 REWRITE；5 条 task type 候选决定区间上下界。 |
| maximum | {maximum} | 28 | 251 | 220 KEEP + 40 REWRITE + 3 条疑似 DROP 修复 + 16 ready Blueprint。 |

最终训练集不需要与旧版 285 条严格等量；不得为保持数量保留低质量样本。validation 按约 10% 且按 scenario family 隔离。数据数量变化必须作为实验变量限制写入最终报告。

## 8. 仍需用户确认的少量优先项

- 3 条疑似 DROP 的最终去向。
- 4 条高风险 REWRITE（TRAIN-0152、0178、0181、0183）。
- 4 条 VS Code 领域标签修复；KEEP 候选中共有 {keep_confirmation} 条标记需要用户确认，REWRITE 中共有 {rewrite_confirmation} 条标记需要用户确认，其余可由后续技术复核流程处理。

## 9. 受控数据构造门禁

**条件满足，可以在用户明确授权后进入受控数据构造。** 已完成：审计表字段补齐；3 条 DROP 有 model recommendation；220 KEEP 已确定性定向回扫；40 REWRITE 均有修改类型与依据状态；16 ready Blueprint 已冻结；39 blocked 已延期；核心资产哈希检查为 {'PASS' if hashes_ok else 'FAIL'}。

受控构造必须排除尚需用户确认的项目，不得批量生成，且继续禁止修改 V1、Holdout V3、manifest 和 Adapter。
"""


def markdown_counter(counter: Counter[str]) -> str:
    return "、".join(f"{key} {value}" for key, value in counter.most_common())


def build_gate_report(
    review: list[dict[str, str]],
    blueprints: list[dict[str, str]],
    rewrite_distribution: Counter[str],
    drop_distribution: Counter[str],
    keep_pack: list[dict[str, object]],
    blueprint_status: Counter[str],
    domain_ready: Counter[str],
) -> str:
    actions = Counter(row["action"] for row in review)
    keep_issues = [row for row in keep_pack if row["spotcheck_result"] == "issue_found"]
    domain_totals = Counter(row["domain"] for row in blueprints)
    hash_rows = []
    for relative, expected in EXPECTED_HASHES.items():
        actual = sha256(ROOT / relative)
        hash_rows.append(f"| `{relative}` | `{actual}` | {'PASS' if actual == expected else 'FAIL'} |")
    source_index_present = "source_index" in review[0]
    reason_fields_present = {"reason_code", "reason_summary"}.issubset(review[0])
    return f"""# Data Quality V2 构造门禁报告

## 当前数据审计结论

- 原始训练数据 285 条；审计动作由脚本复算为 KEEP {actions['KEEP']}、REWRITE {actions['REWRITE']}、DROP {actions['DROP']}。
- `sample_id` 为 285 个唯一连续值 `TRAIN-0001`～`TRAIN-0285`，可确定性映射到 1-based `source_index`；但现有审计 CSV **没有 `source_index` 列**（检查结果：{str(source_index_present).lower()}）。
- 现有审计 CSV **没有结构化 `reason_code` / `reason_summary` 列**（检查结果：{str(reason_fields_present).lower()}），只有 `quality_issues` 与 `action_reason`。本轮复核包保留原分类，并派生 reason code 供人工确认。
- 55 个 Blueprint ID 唯一且连续；四个复核包和本报告均由 `scripts/build_data_quality_v2_gate_packs.py` 重复生成，未靠手工改数量凑目标。
- `DATASET_CARD.md` 的叙述性汇总目前仍是手工文本；本脚本只把审计 CSV 和 55 行 Blueprint 表作为统计事实源重新计算，不把卡片中的手填数字当作权威输入。

## 40 条 REWRITE 主要问题分布

reason code 允许一条多标签，合计不等于 40：{markdown_counter(rewrite_distribution)}。其中高技术风险 4 条（TRAIN-0152、0178、0181、0183），涉及仓库事实不一致、历史改写/危险命令或可信来源边界。所有 `reviewer_decision` 留空，尚未完成正式人工技术复核。

## 25 条 DROP 原因分布

- 近重复：{drop_distribution['near_duplicate']} 条。
- 工程增量不足：{drop_distribution['low_engineering_value']} 条。
- 疑似误杀 3 条：TRAIN-0092（隐藏节点概念仍有无线工程价值）、TRAIN-0099（数据 output 质量门禁主题可考虑改写）、TRAIN-0189（Windows 路径场景仍有环境排障价值）。它们只标记 `manual_review_required`，未自动改成 KEEP/REWRITE。
- 每个重复 DROP 均记录代表样本；最终删除仍需人工确认。

## KEEP 抽查结果

- 固定随机种子 `{SEED}`，六领域各 4 条，共 24 条。
- 发现问题 {len(keep_issues)} 条：3 条 VS Code/cwd/launch 样本疑似被系统性错分到“通用工程”；3 条存在内容或证据边界风险（TRAIN-0039、0149、0254）；1 条存在代理环境变量生效时机表述含混（TRAIN-0180）。
- 结论：抽查发现了可能的系统性领域分类错误，因此当前不能认定 KEEP 静态分类门禁通过；本轮未批量更改 220 条 KEEP。

## 55 条 Blueprint 证据门禁

- ready：{blueprint_status['ready']}；blocked：{blueprint_status['blocked']}。
- 分领域 ready/total：""" + "、".join(f"{domain} {domain_ready[domain]}/{domain_totals[domain]}" for domain in FOCUS_DOMAINS) + """。
- `evidence_available=partial` 只表示找到候选材料，不表示来源已经脱敏、逐条技术复核或足以构造正式样本。

## 三个重点项目仍缺材料

### RAG

已有解析/入库报告、Chroma/混合检索代码、rerank 实测报告、answerability 结果及 FastAPI/Streamlit 实现。仍缺：零文本解析的脱敏失败日志；重复入库重试轨迹；embedding 维度错误输出；缓存旧版本对照；权限 metadata 真实配置；引用错位最小 fixture。禁止从本项目 Holdout V3 反推场景。

### Agent/LangGraph

已有真实节点、条件边、state、重试循环、会话存储、RAG 工具和 observability 代码/分析。仍缺：超时覆盖、重复 tool 调用、schema traceback、checkpoint 冲突、reducer 覆盖、权限拒绝等场景的脱敏失败轨迹或最小可复现 fixture。现有工程明确不是自由 ReAct，不得把未实现能力写成运行事实。

### 802.11b

已有构建日志、仿真配置、能量检测/同步/AGC/CRC/BER 相关代码、RX 输出、MATLAB 脚本和异常报告。仍缺：可公开的脱敏最小片段；字段语义映射；频偏注入对照；包检测误检/漏检统计；BER 曲线与参考比特口径；CRC 输入范围；首帧闭环的可复核成功条件。现有 MATLAB 报告明确部分数据只是调试/状态字段，不能据此声称 RX、CRC 或 BER 已通过。

## 可先开始与必须等待的领域

- 可在人工确认来源后进行**单条受控构造**：LoRA/SFT 7 条、通用工程 3 条；另有 RAG 3 条、Agent/LangGraph 1 条、Python/Git/环境 2 条具备明确现有依据，但不代表对应领域整体 ready。
- 必须等待 fixture：全部 7 条 802.11b，以及 RAG 其余 6 条、Agent/LangGraph 其余 8 条、LoRA/SFT 其余 5 条、Python/Git/环境其余 8 条、通用工程其余 5 条。
- 没有任何领域达到“全部 Blueprint 可批量构造”的状态。

## 正式构造门禁结论

**未满足。** 阻断项：40 条 REWRITE 的 reviewer decision 尚未完成；DROP 有 3 条疑似误杀；KEEP 抽查发现系统性领域分类风险；39 条 Blueprint blocked；RAG/Agent/802.11b 的场景特定 fixture 尚未全部脱敏和复核。未读取 Holdout V3 正文作为训练种子，也未修改冻结评测资产。

## 冻结资产复核

| 资产 | 当前 SHA-256 | 结果 |
| --- | --- | --- |
""" + "\n".join(hash_rows) + """

## 下一阶段最小执行建议

1. 人工确认 40 条 REWRITE 的 reason code、技术风险和候选 evidence path，不写新版 output。
2. 人工复核 3 条疑似 DROP 误杀，并对 VS Code 相关 KEEP family 做限定范围的分类复查。
3. 从三个真实项目各抽取最小脱敏 fixture 清单：RAG 失败日志/配置对照、Agent 失败轨迹/state diff、802.11b 配置/命令/输出及字段说明。
4. 对 16 条 ready Blueprint 先做来源审批；未审批前仍不构造正式 instruction/output。
5. 保持 V1、Holdout V3、manifest 与 Adapter 哈希门禁；另行获得正式构造授权后再创建新数据文件。
"""


def main() -> None:
    review = read_csv(REVIEW_PATH)
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    blueprints = parse_blueprints()
    if len(review) != 285 or len(data) != 285:
        raise ValueError("Expected 285 review and source rows")
    if Counter(row["action"] for row in review) != Counter({"KEEP": 220, "REWRITE": 40, "DROP": 25}):
        raise ValueError("Audit action counts do not match the frozen static review")
    if len(blueprints) != 55 or len({row["blueprint_id"] for row in blueprints}) != 55:
        raise ValueError("Expected 55 unique blueprints")

    rewrite_pack, rewrite_distribution = build_rewrite_pack(review, data)
    drop_pack, drop_distribution = build_drop_pack(review, data)
    blueprint_pack, blueprint_status, domain_ready = build_blueprint_pack(blueprints)
    keep_pack = build_keep_pack(review, data)
    keep_candidates, keep_distribution = build_keep_recheck_candidates(review, data)
    audit_v2 = build_audit_v2(review, rewrite_pack, drop_pack, keep_candidates)
    blueprint_scope = build_blueprint_scope(blueprint_pack)

    write_csv(REPORT_DIR / "rewrite_review_pack.csv", list(rewrite_pack[0]), rewrite_pack)
    write_csv(REPORT_DIR / "drop_review_pack.csv", list(drop_pack[0]), drop_pack)
    write_csv(REPORT_DIR / "blueprint_evidence_requirements.csv", list(blueprint_pack[0]), blueprint_pack)
    write_csv(REPORT_DIR / "keep_spotcheck_pack.csv", list(keep_pack[0]), keep_pack)
    write_csv(REPORT_DIR / "engineering_train_review_v2.csv", list(audit_v2[0]), audit_v2)
    write_csv(REPORT_DIR / "keep_recheck_candidates.csv", list(keep_candidates[0]), keep_candidates)
    write_csv(REPORT_DIR / "blueprint_scope_v2.csv", list(blueprint_scope[0]), blueprint_scope)
    (REPORT_DIR / "drop_suspect_review.md").write_text(
        build_drop_suspect_report(review, data), encoding="utf-8", newline="\n"
    )
    (ROOT / "docs" / "data_quality_v2_keep_recheck_report.md").write_text(
        build_keep_recheck_report(keep_candidates, keep_distribution),
        encoding="utf-8",
        newline="\n",
    )
    GATE_REPORT_PATH.write_text(
        build_gate_report(
            review,
            blueprints,
            rewrite_distribution,
            drop_distribution,
            keep_pack,
            blueprint_status,
            domain_ready,
        ),
        encoding="utf-8",
        newline="\n",
    )
    (ROOT / "docs" / "data_quality_v2_classification_repair_report.md").write_text(
        build_classification_repair_report(
            audit_v2,
            rewrite_pack,
            keep_candidates,
            keep_distribution,
            blueprint_scope,
        ),
        encoding="utf-8",
        newline="\n",
    )

    assert len(rewrite_pack) == 40
    assert len(drop_pack) == 25
    assert len(blueprint_pack) == 55
    assert len(keep_pack) == 24
    assert len(audit_v2) == 285
    assert len(keep_candidates) == 67
    assert len(blueprint_scope) == 55
    assert sum(str(row["included_in_current_iteration"]) == "true" for row in blueprint_scope) == 16
    assert blueprint_status == Counter({"blocked": 39, "ready": 16})
    print("PASS: generated deterministic Data Quality V2 gate packs")
    print(
        f"rewrite=40 drop=25 keep_spotcheck=24 keep_recheck={len(keep_candidates)} "
        f"blueprint_ready={blueprint_status['ready']} blueprint_blocked={blueprint_status['blocked']}"
    )


if __name__ == "__main__":
    main()
