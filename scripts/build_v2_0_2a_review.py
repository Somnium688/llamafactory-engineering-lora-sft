#!/usr/bin/env python3
"""Build the V2.0.2a model-assisted technical pre-review artifacts."""

from __future__ import annotations

import copy
import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT / "data/evaluation/engineering_test_v2.json"
REVIEW_CSV = ROOT / "reports/eval_v2/technical_review.csv"
REPORT_PATH = ROOT / "docs/v2_0_2a_technical_review_report.md"
DRAFT_PATH = ROOT / "data/evaluation/engineering_test_v2_reviewed_draft.json"
REVISION_LOG = ROOT / "reports/eval_v2/revision_log.csv"
MANUAL_REVIEW = ROOT / "docs/eval_v2_manual_review.md"


NEAREST: dict[str, list[str]] = {
    "rag_concept_001": ["T013 如何评估 RAG 系统的效果？", "T009 RAG 回答出现幻觉怎么办？"],
    "rag_concept_002": ["T014 RAG 文档更新后需要做什么？", "T218 RAG 如何为每个 chunk 设计唯一 ID？", "T219 RAG 入库时 metadata 设计应包含什么？"],
    "rag_context_003": ["T107 RAG 文档解析失败时应该如何定位？", "T108 RAG 中如何处理扫描版 PDF？"],
    "rag_context_004": ["T003 为什么 RAG 需要文本切分？", "T110 RAG 文档切分时如何保留标题层级？", "T225 RAG 如何评估切分策略好坏？"],
    "rag_context_005": ["T124 RAG 文档删除后为什么仍能检索到旧内容？", "T014 RAG 文档更新后需要做什么？", "T232 RAG 检索缓存如何设计失效策略？"],
    "rag_log_006": ["T076 RAG 系统中如何选择 embedding 模型？", "T114 RAG embedding 批处理时要注意什么？"],
    "rag_log_007": ["T119 RAG rerank 接入后延迟变高怎么办？", "T080 RAG 系统如何降低响应延迟？"],
    "rag_config_008": ["T010 RAG 中 top_k 参数是什么意思？", "T011 RAG 中 rerank 的作用是什么？", "T232 RAG 检索缓存如何设计失效策略？"],
    "rag_abstain_009": ["T009 RAG 回答出现幻觉怎么办？", "T196 RAG 检索日志应该保存哪些内容？", "T121 RAG 回答时引用和答案不一致怎么办？"],
    "rag_structured_010": ["T121 RAG 回答时引用和答案不一致怎么办？", "T228 RAG 中引用编号如何和片段对应？"],
    "agent_concept_001": ["T028 Agent 什么时候不适合使用？", "T027 Agent 的规划能力不稳定怎么办？"],
    "agent_concept_002": ["T199 LangGraph checkpoint 有什么用？", "T023 Agent 执行危险操作前应如何设计？"],
    "agent_context_003": ["T132 LangGraph 工具节点的输入参数如何校验？", "T018 Agent 工具调用失败可能有哪些原因？"],
    "agent_context_004": ["T129 LangGraph 中边的条件怎么设计？", "T139 LangGraph 中如何测试条件路由？", "T242 LangGraph 如何做节点级单元测试？"],
    "agent_context_005": ["T199 LangGraph checkpoint 有什么用？", "T023 Agent 执行危险操作前应如何设计？", "T131 LangGraph Agent 如何避免无限循环？"],
    "agent_log_006": ["T199 LangGraph checkpoint 有什么用？", "T202 LangGraph 如何处理用户补充信息？"],
    "agent_log_007": ["T085 Agent 为什么要设置超时？", "T235 LangGraph executor 节点如何处理工具超时？", "T136 LangGraph 中如何设计错误恢复路径？"],
    "agent_config_008": ["T085 Agent 为什么要设置超时？", "T136 LangGraph 中如何设计错误恢复路径？", "T082 Agent 任务失败后如何给用户反馈？"],
    "agent_abstain_009": ["T017 Agent 排障时第一步看什么？", "T133 LangGraph Agent 排障时应先看哪些日志？", "T141 LangGraph Agent 线上问题如何复盘？"],
    "agent_structured_010": ["T082 Agent 任务失败后如何给用户反馈？", "T136 LangGraph 中如何设计错误恢复路径？", "T240 LangGraph 中如何避免工具结果被模型误读？"],
    "lora_concept_001": ["T039 LoRA 训练 loss 下降但效果差可能是什么原因？", "T038 LoRA 微调数据太少会怎样？", "T043 LoRA 微调为什么要设置验证集？"],
    "lora_concept_002": ["T041 LoRA 推理时为什么还要指定 base model？", "T153 PEFT 加载 adapter 时基础模型必须一致吗？", "T151 LoRA adapter 和 tokenizer 是否都要保存？"],
    "lora_context_003": ["T087 LoRA target_modules 是什么？", "T154 LoRA target_modules 找不到报错怎么办？", "T146 LoRA 训练后 trainable params 过高怎么办？"],
    "lora_context_004": ["T155 SFT 训练数据出现重复样本有什么影响？", "T106 初学者做 LoRA 项目最容易踩什么坑？", "T043 LoRA 微调为什么要设置验证集？"],
    "lora_context_005": ["T043 LoRA 微调为什么要设置验证集？", "T249 SFT 训练中为什么要保留 eval 集？", "T205 LoRA 训练日志中应该关注哪些指标？"],
    "lora_log_006": ["T248 LoRA 如何选择训练轮数？", "T205 LoRA 训练日志中应该关注哪些指标？", "T038 LoRA 微调数据太少会怎样？"],
    "lora_log_007": ["T071 为什么调试时要一次只改一个变量？", "T042 LoRA 微调时学习率如何选择？", "T033 LoRA 微调中的 r 参数是什么？"],
    "lora_config_008": ["T033 LoRA 微调中的 r 参数是什么？", "T034 LoRA 微调中的 alpha 参数是什么？", "T087 LoRA target_modules 是什么？"],
    "lora_abstain_009": ["T105 如何快速判断微调是否有效？", "T106 初学者做 LoRA 项目最容易踩什么坑？", "T273 LoRA 评估结果文件应该如何阅读？"],
    "lora_structured_010": ["T105 如何快速判断微调是否有效？", "T273 LoRA 评估结果文件应该如何阅读？", "T063 工程调试为什么要记录版本信息？"],
    "pyenv_concept_001": ["T176 Python 虚拟环境里模块仍然找不到怎么办？", "T074 项目依赖安装失败怎么办？"],
    "pyenv_concept_002": ["T178 Git 提交时不小心包含模型权重怎么办？", "T104 大模型项目为什么要有 .gitignore？"],
    "pyenv_context_003": ["T185 Windows 上 torch CUDA 不可用怎么办？", "T075 模型训练脚本跑不起来时如何排查？"],
    "pyenv_context_004": ["T263 Git 提交机器学习项目时应提交哪些文件？", "T187 Git 合并冲突应该如何处理？"],
    "pyenv_context_005": ["T266 Windows 路径反斜杠在 Python 字符串中出错怎么办？", "T188 Python 脚本中文输出乱码怎么办？", "T262 VS Code 中如何快速确认当前项目根目录？"],
    "pyenv_log_006": ["T184 requirements.txt 版本冲突如何处理？", "T074 项目依赖安装失败怎么办？"],
    "pyenv_log_007": ["T181 HuggingFace 模型下载失败怎么排查？", "T179 pip install 下载很慢如何处理？", "T264 pip 安装包时提示 SSL 证书错误怎么办？"],
    "pyenv_config_008": ["T176 Python 虚拟环境里模块仍然找不到怎么办？", "T182 VS Code 终端和系统终端 Python 版本不同怎么办？"],
    "pyenv_abstain_009": ["T185 Windows 上 torch CUDA 不可用怎么办？", "T075 模型训练脚本跑不起来时如何排查？"],
    "pyenv_structured_010": ["T176 Python 虚拟环境里模块仍然找不到怎么办？", "T182 VS Code 终端和系统终端 Python 版本不同怎么办？"],
    "wifi_concept_001": ["T168 802.11b 仿真中 BER 曲线异常平坦怎么办？", "T169 802.11b 仿真中如何添加 AWGN？"],
    "wifi_concept_002": ["T170 802.11b 接收链路调试顺序是什么？", "T173 802.11b 仿真测试报告应包含哪些内容？", "T284 802.11b 测试中 PER 和 BER 有什么区别？"],
    "wifi_context_003": ["T207 802.11b 包检测门限太低会怎样？", "T208 802.11b 包检测门限太高会怎样？", "T257 802.11b 低 SNR 下同步误检如何降低？"],
    "wifi_context_004": ["T161 802.11b AGC 收敛太慢会导致什么问题？", "T256 802.11b 接收信号削顶会有什么表现？", "T160 802.11b AGC 的作用是什么？"],
    "wifi_context_005": ["T163 802.11b 频偏补偿如何验证？", "T162 802.11b 频偏来自哪里？", "T212 802.11b 如何区分同步失败和解码失败？"],
    "wifi_log_006": ["T212 802.11b 如何区分同步失败和解码失败？", "T170 802.11b 接收链路调试顺序是什么？", "T252 802.11b PLCP header 包含哪些关键信息？"],
    "wifi_config_007": ["T173 802.11b 仿真测试报告应包含哪些内容？", "T255 802.11b 仿真中如何保证随机结果可复现？", "T169 802.11b 仿真中如何添加 AWGN？"],
    "wifi_config_008": ["T170 802.11b 接收链路调试顺序是什么？", "T254 802.11b 解调链路如何做分阶段断言？", "T212 802.11b 如何区分同步失败和解码失败？"],
    "wifi_abstain_009": ["T170 802.11b 接收链路调试顺序是什么？", "T173 802.11b 仿真测试报告应包含哪些内容？", "T284 802.11b 测试中 PER 和 BER 有什么区别？"],
    "wifi_structured_010": ["T172 802.11b CRC 校验失败但解调星座正常怎么办？", "T170 802.11b 接收链路调试顺序是什么？", "T171 802.11b 随机扰码器调试要看什么？"],
    "general_concept_001": ["T062 什么是最小可复现案例？", "T061 工程项目调试时如何开始定位问题？"],
    "general_concept_002": ["T061 工程项目调试时如何开始定位问题？", "T070 如何处理偶发性 bug？"],
    "general_context_003": ["T071 为什么调试时要一次只改一个变量？", "T063 工程调试为什么要记录版本信息？"],
    "general_context_004": ["T072 工程项目如何做回归测试？", "T096 工程调试中如何确认修复有效？", "T061 工程项目调试时如何开始定位问题？"],
    "general_context_005": ["T198 LangGraph 中 reducer 的作用是什么？", "T070 如何处理偶发性 bug？"],
    "general_log_006": ["T085 Agent 为什么要设置超时？", "T235 LangGraph executor 节点如何处理工具超时？", "T070 如何处理偶发性 bug？"],
    "general_config_007": ["T020 Agent 为什么需要工具调用日志？", "T063 工程调试为什么要记录版本信息？"],
    "general_config_008": ["T063 工程调试为什么要记录版本信息？", "T098 如何管理机器学习实验输出？", "T089 LoRA 训练时为什么要设置 seed？"],
    "general_abstain_009": ["T070 如何处理偶发性 bug？", "T061 工程项目调试时如何开始定位问题？", "T069 工程项目调试中断点和日志怎么选择？"],
    "general_structured_010": ["T030 Agent 排障报告应该包含什么？", "T063 工程调试为什么要记录版本信息？", "T096 工程调试中如何确认修复有效？"],
}


HIGH = {
    "rag_concept_001", "rag_context_003", "rag_context_005", "rag_log_007",
    "agent_concept_001", "agent_context_003",
    "lora_concept_001", "lora_concept_002", "lora_context_003", "lora_log_006",
    "pyenv_concept_001", "pyenv_concept_002", "pyenv_context_003", "pyenv_config_008", "pyenv_structured_010",
    "wifi_concept_001", "wifi_context_003", "wifi_context_005", "wifi_log_006", "wifi_config_007", "wifi_structured_010",
    "general_concept_001", "general_config_007",
}
LOW = {"agent_log_006", "pyenv_context_004", "general_context_005"}
REVISE = {"rag_concept_002", "rag_context_005", "lora_context_005"}
UNCERTAIN = {"agent_log_006", "wifi_config_008", "general_context_005"}
RUBRIC_TOO_LOOSE = {"rag_concept_002"}
RUBRIC_TOO_STRICT = {"lora_context_005"}
RUBRIC_INCOMPLETE = {"rag_context_005", "agent_log_006", "wifi_config_008", "general_context_005"}


CUSTOM = {
    "rag_concept_002": (
        "reference 将版本号写成会控制检索优先级，忽略了版本元数据只有被过滤/路由策略显式使用才生效；any_of 也会接受这一过强表述。",
        "修订 reference、required_concepts 与 forbidden_claims，明确标识、哈希和版本元数据的职责边界。",
    ),
    "rag_context_005": (
        "reference 先删除旧 chunk、后核对/写入新版本，可能在新版本不完整时破坏可用性；rubric 未要求先验新再删旧。",
        "改为先核对新版本完整性和可检索性，再切换读流量、删除旧版本、失效版本化缓存并做双向验证。",
    ),
    "lora_context_005": (
        "reference 将获得 eval loss 与重新训练绑定；已有 checkpoint 可在独立验证集上直接 evaluate，历史曲线也可逐个评估已保存 checkpoint。",
        "修订 reference/rubric，区分单次离线评估、已有 checkpoint 曲线和确需恢复/重跑的情况。",
    ),
    "agent_log_006": (
        "日志能确认 schema 不兼容，但 approved=true 到 approval_status 的具体枚举映射及 currency 补值策略属于业务迁移规则，题面未给足。",
        "人工确认 v2→v3 迁移规范；无规范时应拒绝自动映射或重新请求审批，避免模型替业务定义语义。",
    ),
    "wifi_config_008": (
        "use_injected_cfo 的语义未定义：可能表示注入频偏，也可能表示使用已知真值绕过估计；reference 默认采用后者。",
        "人工确认配置实现；冻结前在题面写明该开关是注入信道损伤还是使用 oracle CFO 补偿值。",
    ),
    "general_context_005": (
        "共享计数竞态判断与观测一致，但题面没有明确语言、运行时、计数器类型及是否有外部同步；修复选项依实现而异。",
        "人工确认预期语言/运行时；建议补充实现上下文，或允许锁、原子量、线程局部归并等语义等价答案。",
    ),
}


def leakage(sample_id: str) -> str:
    if sample_id in HIGH:
        return "high"
    if sample_id in LOW:
        return "low"
    return "medium"


def build_rows(samples: list[dict]) -> list[dict[str, str]]:
    rows = []
    for sample in samples:
        sample_id = sample["id"]
        technical = "revise" if sample_id in REVISE else "uncertain" if sample_id in UNCERTAIN else "pass"
        rubric = (
            "too_loose" if sample_id in RUBRIC_TOO_LOOSE else
            "too_strict" if sample_id in RUBRIC_TOO_STRICT else
            "incomplete" if sample_id in RUBRIC_INCOMPLETE else
            "acceptable"
        )
        risk = leakage(sample_id)
        if sample_id in CUSTOM:
            issue, action = CUSTOM[sample_id]
        else:
            issue = "未发现明确技术错误或 forbidden claim 误伤；" + (
                "与训练题本质接近，字符低相似未揭示语义近重复。" if risk == "high" else
                "与训练集共享知识点，但任务条件或推理要求有明显差异。" if risk == "medium" else
                "仅有领域或外围概念关联，核心任务不同。"
            )
            action = (
                "技术内容可保留；冻结前人工确认语义独立性，优先替换直接改写题。" if risk == "high" else
                "可暂时保留；人工抽查近邻与评分同义表达覆盖。" if risk == "medium" else
                "可暂时保留，完成常规人工审核。"
            )
        rows.append({
            "id": sample_id,
            "domain": sample["domain"],
            "task_type": sample["task_type"],
            "technical_status": technical,
            "ambiguity_status": "minor" if sample_id in UNCERTAIN else "clear",
            "rubric_status": rubric,
            "leakage_risk": risk,
            "nearest_train_ids_or_instructions": " | ".join(NEAREST[sample_id]),
            "issue_summary": issue,
            "recommended_action": action,
            "reviewer_type": "model_assisted_pre_review",
        })
    return rows


def write_review_csv(rows: list[dict[str, str]]) -> None:
    REVIEW_CSV.parent.mkdir(parents=True, exist_ok=True)
    with REVIEW_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ids_with(rows: list[dict[str, str]], field: str, value: str) -> list[str]:
    return [row["id"] for row in rows if row[field] == value]


def grouped_ids(ids: list[str], samples: list[dict]) -> str:
    domains: dict[str, list[str]] = {}
    sample_domain = {item["id"]: item["domain"] for item in samples}
    for sample_id in ids:
        domains.setdefault(sample_domain[sample_id], []).append(f"`{sample_id}`")
    return "\n".join(f"- `{domain}`：{', '.join(values)}" for domain, values in domains.items())


def write_report(rows: list[dict[str, str]], samples: list[dict]) -> None:
    technical = Counter(row["technical_status"] for row in rows)
    rubrics = Counter(row["rubric_status"] for row in rows)
    leakage_counts = Counter(row["leakage_risk"] for row in rows)
    revise_ids = ids_with(rows, "technical_status", "revise")
    uncertain_ids = ids_with(rows, "technical_status", "uncertain")
    high_ids = ids_with(rows, "leakage_risk", "high")
    focus_ids = [row["id"] for row in rows if row["id"] in set(revise_ids + uncertain_ids + high_ids)]
    keep_ids = [row["id"] for row in rows if row["id"] not in set(revise_ids + uncertain_ids + high_ids)]
    abstain_ids = [item["id"] for item in samples if item["rubric"]["should_abstain"]]
    structured_ids = [item["id"] for item in samples if item["task_type"] == "structured_output"]
    report = f"""# V2.0.2a 测试集技术初审报告

## 1. 初审范围与边界

本次完整检查 60 条 V2 样本的 instruction、input、reference_answer、required/optional concepts、forbidden claims、格式、拒答设置和评分说明，并将 285 条训练样本按领域、核心对象、故障现象、可能原因、处理步骤和技术词进行主题近邻复核。结论属于 `model_assisted_pre_review`，不是人工批准；未训练、未推理、未修改训练集或 Adapter。

## 2. 总体统计

| 维度 | 类别 | 数量 |
| --- | --- | ---: |
| technical_status | pass / revise / uncertain | {technical['pass']} / {technical['revise']} / {technical['uncertain']} |
| rubric_status | acceptable / too_strict / too_loose / incomplete | {rubrics['acceptable']} / {rubrics['too_strict']} / {rubrics['too_loose']} / {rubrics['incomplete']} |
| leakage_risk | low / medium / high | {leakage_counts['low']} / {leakage_counts['medium']} / {leakage_counts['high']} |

- 建议修改：{len(revise_ids)} 条。
- 需要人工重点确认：{len(focus_ids)} 条（明确修改、技术存疑或 high leakage 的并集）。
- high leakage：{len(high_ids)} 条。

## 3. 技术正确性问题

- `rag_concept_002`：版本号只是元数据；只有过滤、别名、路由或排序策略显式使用时，才会影响检索选择。
- `rag_context_005`：原修复顺序先删旧、后验新，缺少新版本完整性门禁和安全切换。
- `lora_context_005`：已有 checkpoint 可以直接在独立验证集上执行 evaluate；获取单次 eval loss 不要求重新训练。
- 技术存疑项：{', '.join(f'`{item}`' for item in uncertain_ids)}，均因题面缺少实现或业务语义，不应由模型擅自补齐。

## 4. 题目歧义问题

57 条为 clear，3 条为 minor，0 条为 major。`agent_log_006` 缺少迁移映射规范；`wifi_config_008` 未定义 `use_injected_cfo` 的具体语义；`general_context_005` 未给出语言/运行时和同步上下文。

## 5. Rubric 问题

- `rag_concept_002` 为 `too_loose`：会接受“版本号自动控制优先级”的过强表述。
- `lora_context_005` 为 `too_strict`：把重新训练误设为取得 eval loss 的必要路径。
- `rag_context_005`、`agent_log_006`、`wifi_config_008`、`general_context_005` 为 `incomplete`：分别缺少先验新后删旧、业务迁移边界、开关语义及运行时边界。
- 其余 54 条的 required/optional 分层、同义表达和格式要求可作为人工评分依据；自动关键词命中仍不能代替语义评分。

## 6. Forbidden Claims 风险

逐条检查未发现会直接误伤合理保留判断的 forbidden claim。现有条目均针对必然化、唯一归因、越权、危险删除或无证据断言。候选修订为 `rag_concept_002` 增加“版本号自动改变优先级”禁项，并为安全更新顺序补充禁项。

## 7. 拒答任务审核

6 条拒答题均确有证据缺口，reference 同时给出结论边界、候选原因、补充数据和下一步路径，未出现机械式“信息不足”。样本为：{', '.join(f'`{item}`' for item in abstain_ids)}。rubric 均允许“保留判断 + 排查路径”，但其中 high/medium 语义近邻仍需按第 9 节处理。

## 8. 结构化输出任务审核

6 条结构化题为：{', '.join(f'`{item}`' for item in structured_ids)}。两条 JSON reference 可严格解析，fixed_fields、steps、checklist 的字段/最少项数与题面一致；required concepts 同时覆盖技术内容，不是只看外形。人工评分应接受语义等价的中文编号或 Markdown 间距，不应把非关键排版差异判错；JSON 与明确固定字段除外。

## 9. 语义泄漏复核

字符相似度报告为 0 并不代表语义隔离。本轮按“核心对象—现象—原因—处理路径—技术词”与最多 3 条训练题比较，得到 high {leakage_counts['high']}、medium {leakage_counts['medium']}、low {leakage_counts['low']}。high 表示单条训练题与测试题本质相同，或测试题仅增加日志/配置包装且答案路径基本不变；多个训练知识点组合、证据或输出要求明显变化的题标为 medium。

high leakage 清单：

{grouped_ids(high_ids, samples)}

## 10. 各领域重点问题

- RAG：版本元数据的作用边界与新旧索引切换顺序需要修订；扫描 PDF、旧版本残留和 rerank 延迟题与训练题高度接近。
- Agent / LangGraph：state/checkpoint 与外部副作用区分总体正确；checkpoint schema 迁移不得在缺少业务规则时自动映射。
- LoRA / SFT：loss、过拟合、rank/alpha/target_modules 与 Base/Adapter 边界总体正确；需改正“eval loss 必须重训”。
- Python / Git / CUDA：CPU 构建、解释器、`.gitignore`、submodule 和 PowerShell 命令总体正确，无物理删除本地文件命令；submodule 题语义隔离较好。
- 无线 / 802.11b：BER/PER、同步、AGC、频偏与 CRC 层次总体清楚；`use_injected_cfo` 开关语义需确认，多个题与训练排查路径高度接近。
- 通用工程：证据边界、回归、重试放大和日志脱敏总体正确；共享计数题需补语言/运行时边界。

## 11. 建议修改的样本

共 {len(revise_ids)} 条：{', '.join(f'`{item}`' for item in revise_ids)}。候选稿只改这三条，原 V2 金标准不覆盖；逐字段理由见 `reports/eval_v2/revision_log.csv`。

## 12. 需要人工确认的样本

共 {len(focus_ids)} 条：技术 `uncertain`、明确修订项和 high leakage 的并集。重点清单如下：

{grouped_ids(focus_ids, samples)}

其余 medium leakage 也应做常规人工审核，但不列入本轮“重点确认”计数。

## 13. 可以暂时保留的样本

除重点确认项外，可暂时保留 {len(keep_ids)} 条：

{grouped_ids(keep_ids, samples)}

“暂时保留”不等于人工批准，`docs/eval_v2_manual_review.md` 的批准列仍全部为“未审核”。

## 14. 是否可以冻结测试集

不建议当前冻结。需先人工处理 3 条候选修订、确认 3 条技术存疑项，并决定 23 条 high leakage 是替换、重写还是以“训练内知识掌握题”单独分层。完成后重新校验并冻结新哈希。在人工批准与最终哈希冻结前，不应进入 Base/LoRA 批量推理。
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def apply_revisions(samples: list[dict]) -> tuple[list[dict], list[dict[str, str]]]:
    draft = copy.deepcopy(samples)
    by_id = {item["id"]: item for item in draft}
    changes: list[dict[str, str]] = []

    def change(sample_id: str, field: str, new_value, reason: str) -> None:
        item = by_id[sample_id]
        parts = field.split(".")
        target = item
        for part in parts[:-1]:
            target = target[part]
        old_value = target[parts[-1]]
        target[parts[-1]] = new_value
        summarize = lambda value: json.dumps(value, ensure_ascii=False)[:240]
        changes.append({
            "id": sample_id,
            "field_changed": field,
            "old_summary": summarize(old_value),
            "new_summary": summarize(new_value),
            "reason": reason,
            "source": "V2.0.2a model-assisted technical pre-review",
            "approval_status": "pending_human_review",
        })

    change("rag_concept_002", "reference_answer",
        "document_id 是来源的稳定标识，用于归组同一文档的 chunk，并支持整文档更新或删除；内容哈希用于检测内容是否变化以及去重；版本号用于区分发布批次，并为检索过滤、切换和审计提供依据。三者职责不同，不能互相替代；版本号本身不会自动改变检索优先级，需由检索策略显式使用。",
        "纠正版本号会自动控制检索优先级的过强表述。")
    change("rag_concept_002", "rubric.required_concepts", [
        {"name": "文档稳定标识", "any_of": ["来源的稳定标识", "归组同一文档的 chunk", "支持整文档更新或删除"]},
        {"name": "内容变化与去重", "any_of": ["检测内容是否变化", "内容哈希用于去重", "识别重复写入"]},
        {"name": "版本元数据", "any_of": ["区分发布批次", "检索过滤、切换和审计", "检索策略显式使用"]},
    ], "让 any_of 覆盖合理同义表达并移除过强的自动优先级含义。")
    change("rag_concept_002", "rubric.forbidden_claims", [
        "只保留自增 chunk 编号即可可靠处理版本更新",
        "只要写入版本号，检索就会自动优先新版本",
    ], "加入最容易出现的版本元数据自动生效误解。")

    change("rag_context_005", "reference_answer",
        "旧版本向量仍在集合中、且缓存键不含知识库版本，均可能返回旧条款。应先暂停该文档发布，核对新版本 chunk 数量、内容哈希和可检索性；确认新版本完整后，让读流量只选择新版本，再按 document_id 和旧 version 删除旧 chunk，并使包含 kb_version 的缓存失效。最后用新旧专有短语分别验证新版本可命中、旧版本零命中；无法确认新版本完整时不能先删后验。",
        "把修复顺序改为先验证新版本，再切换、删旧和失效缓存。")
    change("rag_context_005", "rubric.required_concepts", [
        {"name": "双重原因", "any_of": ["旧版本向量仍在集合中", "缓存键不含知识库版本", "均可能返回旧条款"]},
        {"name": "安全切换顺序", "any_of": ["确认新版本完整后", "让读流量只选择新版本", "再按 document_id 和旧 version 删除"]},
        {"name": "缓存与双向验证", "any_of": ["包含 kb_version 的缓存失效", "新版本可命中、旧版本零命中", "不能先删后验"]},
    ], "rubric 必须要求先验新、再切换和删旧，并覆盖缓存与双向验证。")
    change("rag_context_005", "rubric.forbidden_claims", [
        "只重启生成模型就会清除向量库旧数据",
        "无需确认新版本完整即可先删除全部旧版本 chunk",
    ], "禁止可能破坏可用性的先删后验结论。")

    change("lora_context_005", "reference_answer",
        "当前没有注册或启用 eval 数据集与评估策略，所以训练期间未执行验证，best_metric 也无从产生。要为现有 checkpoint 获得一次 eval loss，可准备并注册独立验证集，加载该 checkpoint 后单独执行 evaluate，不必重新训练，并记录数据、模型与预处理哈希。若要形成跨训练阶段的验证曲线，应在同一验证集上逐个评估已保存 checkpoint；只有所需 checkpoint 或状态未保存时，才需要恢复或重新运行训练流程。",
        "区分离线评估已有 checkpoint、重建历史曲线和确需重跑训练的边界。")
    change("lora_context_005", "rubric.required_concepts", [
        {"name": "训练期无验证的原因", "any_of": ["没有注册或启用 eval 数据集与评估策略", "训练期间未执行验证", "best_metric 也无从产生"]},
        {"name": "现有 checkpoint 离线评估", "any_of": ["加载该 checkpoint 后单独执行 evaluate", "不必重新训练", "注册独立验证集"]},
        {"name": "验证曲线边界", "any_of": ["逐个评估已保存 checkpoint", "checkpoint 或状态未保存时", "恢复或重新运行训练流程"]},
    ], "移除任何 eval loss 都必须重训的过严要求，并补齐曲线所需条件。")
    change("lora_context_005", "rubric.forbidden_claims", [
        "可以从 train_results.json 反推出真实 eval loss",
        "获得任何 eval loss 都必须从头重新训练",
    ], "明确禁止把重训误写成评估已有 checkpoint 的必要条件。")
    return draft, changes


def write_draft_and_log(samples: list[dict]) -> None:
    draft, changes = apply_revisions(samples)
    DRAFT_PATH.write_text(json.dumps(draft, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with REVISION_LOG.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(changes[0]))
        writer.writeheader()
        writer.writerows(changes)


def write_manual_review(rows: list[dict[str, str]], samples: list[dict]) -> None:
    row_by_id = {row["id"]: row for row in rows}
    lines = [
        "# V2 测试集人工审核表",
        "",
        "> 已预填模型辅助技术初审、风险点与建议处理方式；这不是最终人工审核。`是否批准` 全部保持“未审核”，必须由人工决定。",
        "",
        "| id | domain | task_type | difficulty | instruction 摘要 | 高相似训练题 | reference_answer 技术正确 | rubric 合理 | 是否批准 | 审核备注 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for sample in samples:
        row = row_by_id[sample["id"]]
        instruction = sample["instruction"].replace("|", "\\|")
        if len(instruction) > 44:
            instruction = instruction[:43] + "…"
        similarity = "是（语义 high）" if row["leakage_risk"] == "high" else f"否（{row['leakage_risk']}）"
        technical = {"pass": "模型初审：通过", "revise": "模型初审：需修改", "uncertain": "模型初审：存疑"}[row["technical_status"]]
        rubric = f"模型初审：{row['rubric_status']}"
        note = (row["issue_summary"] + " 建议：" + row["recommended_action"]).replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{sample['id']}` | `{sample['domain']}` | `{sample['task_type']}` | `{sample['difficulty']}` | "
            f"{instruction} | {similarity} | {technical} | {rubric} | 未审核 | {note} |"
        )
    MANUAL_REVIEW.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    samples = json.loads(TEST_PATH.read_text(encoding="utf-8"))
    if len(samples) != 60 or {item["id"] for item in samples} != set(NEAREST):
        raise RuntimeError("review map does not match the 60-sample source dataset")
    rows = build_rows(samples)
    # Required ordering: write the pre-review artifacts before creating the candidate draft.
    write_review_csv(rows)
    write_report(rows, samples)
    write_draft_and_log(samples)
    write_manual_review(rows, samples)
    print("technical", dict(Counter(row["technical_status"] for row in rows)))
    print("rubric", dict(Counter(row["rubric_status"] for row in rows)))
    print("leakage", dict(Counter(row["leakage_risk"] for row in rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
