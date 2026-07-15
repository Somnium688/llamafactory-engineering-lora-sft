#!/usr/bin/env python3
"""Build the V2 coverage diagnostic set and independent holdout set."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data/evaluation"
REVIEWED_DRAFT = EVAL_DIR / "engineering_test_v2_reviewed_draft.json"
TECHNICAL_REVIEW = ROOT / "reports/eval_v2/technical_review.csv"
COVERAGE_PATH = EVAL_DIR / "engineering_eval_coverage_v2.json"
HOLDOUT_PATH = EVAL_DIR / "engineering_eval_holdout_v2.json"


def req(name: str, *terms: str) -> dict[str, Any]:
    return {"name": name, "any_of": list(terms)}


def make_sample(
    sample_id: str,
    domain: str,
    task_type: str,
    difficulty: str,
    instruction: str,
    input_text: str,
    reference: str,
    required: list[dict[str, Any]],
    forbidden: list[str],
    *,
    risk: str,
    nearest: list[str],
    risk_reason: str,
    unique_note: str,
    format_type: str = "free_text",
    min_items: int = 0,
    required_fields: list[str] | None = None,
    should_abstain: bool = False,
) -> dict[str, Any]:
    return {
        "id": sample_id,
        "domain": domain,
        "task_type": task_type,
        "difficulty": difficulty,
        "instruction": instruction,
        "input": input_text,
        "reference_answer": reference,
        "rubric": {
            "required_concepts": required,
            "optional_concepts": [],
            "forbidden_claims": forbidden,
            "expected_format": {
                "type": format_type,
                "min_items": min_items,
                "required_fields": required_fields or [],
            },
            "should_abstain": should_abstain,
            "scoring_notes": "按语义判断 required concepts；同义表达可接受。既要检查技术内容，也要检查题目明确要求的格式；不得把有证据边界的假设误判为武断结论。",
        },
        "evaluation_track": "held_out_generalization",
        "unique_scenario_note": unique_note,
        "leakage_review": {
            "risk": risk,
            "nearest_train_items": nearest,
            "reason": risk_reason,
        },
    }


OVERBROAD_MATCH_TERMS = {
    "CCK",
    "EOS",
    "不满足",
    "回退率",
    "当前决策",
    "独立字段",
    "根因未定",
    "同步误差",
    "量化利用",
}

SYNONYM_EXPRESSIONS: dict[str, dict[str, list[str]]] = {
    "rag_context_003": {
        "定位解析阶段": ["首个故障点位于文本提取阶段", "最早异常出现在文本抽取环节"],
        "OCR": ["进行光学字符识别", "对扫描页运行 OCR"],
        "重建与验证": ["重新分块并生成向量", "重新切块后重建向量"],
    },
    "rag_context_005": {
        "缓存迁移": [
            "清除现有旧缓存，并让新缓存键包含 kb_version",
            "淘汰旧缓存且在新缓存键中带上 kb_version",
        ],
    },
    "rag_abstain_009": {
        "拒绝武断": ["当前证据不足", "已有证据无法支持确定结论"],
    },
    "holdout_rag_005": {
        "拒绝武断": ["证据不足，无法确定对应轨迹", "当前不能判断命中了哪条轨迹"],
    },
    "agent_context_005": {
        "幂等": ["使用稳定的业务幂等标识", "以业务动作 ID 作为幂等标识"],
        "恢复核对": ["恢复时先核对外部系统状态", "恢复前查询外部系统的实际结果"],
    },
    "agent_structured_010": {
        "停止调用": ["禁止继续调用不可用工具", "暂停后续不可用工具请求"],
    },
    "holdout_agent_001": {
        "外部账务核对": ["先按业务动作标识核对外部交易状态", "恢复前查询订单对应的外部交易"],
        "立即止损": ["禁止再次发起扣款", "暂停后续扣款请求"],
        "稳定业务动作键": ["幂等标识必须绑定稳定业务动作", "使用持久化的业务动作 ID 生成幂等键"],
    },
    "holdout_agent_003": {
        "恢复门禁": ["恢复前按 action_id 核对承运商状态", "先查询外部物流系统的 action_id 结果"],
    },
    "holdout_agent_005": {
        "停止无效重试": ["禁止继续重试 tool B", "暂停 tool B 的后续重试"],
    },
    "lora_abstain_009": {
        "拒绝结论": ["证据不足，无法判断微调是否有效", "当前不能断言 LoRA 已产生有效提升"],
    },
    "holdout_lora_001": {
        "部署结论": ["现有证据不足以支持上线", "当前应暂停部署该 Adapter"],
    },
    "holdout_lora_004": {
        "拒绝单因归因": ["证据不足，不能判定为逐题记忆", "当前无法断言模型记住了每道训练题"],
    },
    "holdout_lora_005": {
        "谨慎决策": ["不能据此宣称 run B 更优", "暂不判定 run B 优于 run A"],
    },
    "holdout_lora_006": {
        "结论边界": ["不应强行选出唯一最佳", "不必制造单一胜者"],
    },
    "pyenv_concept_002": {
        "索引处理": ["从 Git 索引取消跟踪", "仅从 Git index 移除该文件"],
    },
    "pyenv_abstain_009": {
        "拒绝唯一归因": ["当前证据不足以判断唯一原因", "无法直接断言是哪一层故障"],
    },
    "holdout_pyenv_003": {
        "保留本地": ["从 Git 索引取消跟踪但保留工作树文件", "只移除 index 记录并保留本地权重"],
    },
    "holdout_pyenv_004": {
        "证据边界": ["不能用另一套 conda 环境代表服务环境", "手工终端可用不能外推到服务进程"],
    },
    "holdout_pyenv_005": {
        "拒绝唯一归因": ["证据不足，无法确定升级所在解释器", "当前不能断言 CUDA 不可用的唯一原因"],
    },
    "wifi_context_004": {
        "AGC 异常": ["ADC 饱和样本表明发生削顶", "满量程样本比例异常说明接收端削顶"],
    },
    "wifi_abstain_009": {
        "拒绝闭环结论": ["现有证据不足以判断收发闭环", "当前不能断言接收链路已经闭环通过"],
    },
    "holdout_wifi_003": {
        "CRC 证据无效": ["未解扰时 CRC 失败不能独立定位故障", "descrambler 未运行时不能把 CRC fail 当独立证据"],
    },
    "holdout_wifi_004": {
        "拒绝唯一归因": ["不能仅凭 packet_detect=0 断言 RX 算法故障", "现有证据不足以把问题唯一归到接收算法"],
        "采集链路电平": ["核对 ADC 动态范围、饱和比例、噪声底和线损", "检查接收 ADC 幅度、削顶情况、噪声底与链路衰减"],
    },
    "holdout_wifi_005": {
        "扫幅实验": ["扫描接收输入功率", "在动态范围内做输入电平扫描"],
    },
    "general_context_005": {
        "同步修复": ["使用互斥锁保护计数更新", "对共享计数器更新加锁"],
    },
    "general_abstain_009": {
        "拒绝武断": ["当前证据不足以判断根因", "不能直接断言线上故障原因"],
    },
    "holdout_general_001": {
        "拒绝单因": ["不能只凭清缓存确认唯一根因", "仅清除缓存不足以证明单一原因"],
    },
    "holdout_general_005": {
        "因果结论边界": ["证据不足以证明新发布是唯一原因", "不能直接断言新版本就是唯一根因"],
        "分级行动": ["先回滚或降低新版本流量", "优先撤回版本或缩减新版本流量"],
    },
    "general_concept_002": {
        "表达边界": ["明确标注结论的置信范围", "说明推断仍存在的不确定边界"],
    },
    "general_concept_001": {
        "目标": ["保留稳定复现故障所需的最小条件", "只留下仍能可靠触发问题的必要条件"],
    },
}


def calibrate_rubrics(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep any_of alternatives atomic, then apply reviewed split rubrics."""
    for sample in samples:
        for concept in sample["rubric"]["required_concepts"]:
            terms = [
                term for term in concept["any_of"]
                if term not in OVERBROAD_MATCH_TERMS and len("".join(term.split())) > 3
            ]
            if not terms:
                raise ValueError(f"{sample['id']}: required concept has no specific expression")
            # The first expression is the canonical reference-backed scoring point.
            # Additional alternatives are removed unless a human has established
            # that they are true synonyms; static string rules cannot prove that.
            concept["any_of"] = [terms[0]]

    by_id = {sample["id"]: sample for sample in samples}
    overrides: dict[str, list[dict[str, Any]]] = {
        "rag_context_005": [
            req("旧向量残留", "旧版本向量仍在集合中"),
            req("缓存版本缺失", "缓存键不含知识库版本"),
            req("切换前完整性验证", "确认新版本完整后"),
            req("安全读流量切换", "让读流量只选择新版本"),
            req("缓存迁移", "使现有旧缓存失效，并在新的缓存键中加入 kb_version"),
            req("双向验收", "新版本可命中、旧版本零命中"),
        ],
        "holdout_rag_003": [
            req("离线潜在收益", "离线结果说明 rerank 有潜在质量收益"),
            req("线上收益未生效", "收益没有实际生效"),
            req("超时回退证据", "64% 请求在 800 ms 超时后回退到向量顺序"),
            req("组合原因", "候选规模、rerank 延迟和超时策略组合"),
            req("固定实验条件", "固定查询集与生成阶段"),
            req("联合验收指标", "比较超时率、回退率、证据命中率和端到端 p95"),
        ],
        "holdout_rag_004": [
            req("元数据计数语义", "metadata_rows 是逐向量元数据记录"),
            req("数量错配结论", "22 个向量缺少逐向量元数据记录"),
            req("发布控制面错配", "catalog 已标 v9、active_alias 仍指向 v8"),
            req("激活前门禁", "校验向量与元数据一一对应"),
            req("受控切换", "事务、两阶段发布或带回滚门禁的受控切换"),
            req("切换后验证", "失效缓存并执行版本一致性探针"),
        ],
        "holdout_agent_001": [
            req("幂等键失稳", "两次 key 随图步骤变化"),
            req("重复副作用证据", "工具端把重试当成两个新请求"),
            req("外部账务核对", "先用 order/action_id 查询外部交易"),
            req("立即止损", "停止继续扣款"),
            req("稳定业务动作键", "幂等键应由稳定业务动作生成并持久化在首次调用前"),
            req("checkpoint 边界", "checkpoint 只记录协调状态"),
        ],
        "holdout_agent_005": [
            req("保留原始证据", "保存两项工具的原始状态和 run_id"),
            req("消除覆盖写", "A、B 结果迁移到独立字段或带来源的 reducer"),
            req("停止无效重试", "对 tool B 停止重试"),
            req("确认权限需求", "确认所需权限"),
            req("完成门禁", "finalize 增加全部必需工具成功的条件"),
            req("顺序回归", "A/B 完成顺序互换的测试"),
        ],
        "holdout_lora_001": [
            req("领域收益", "领域集有收益"),
            req("独立泛化退化", "独立泛化分数和拒答行为明显退化"),
            req("拒答退化", "拒答行为明显退化"),
            req("部署结论", "当前证据不支持直接部署"),
            req("多轨门槛", "领域覆盖、独立泛化和安全指标"),
            req("最小复核", "对退化样本做盲评和数据来源审查"),
        ],
        "holdout_lora_004": [
            req("拒绝单因归因", "现有信息不足，无法区分逐题记忆"),
            req("风格偏置候选", "训练数据整体风格偏置"),
            req("提示与解码候选", "提示模板或解码设置"),
            req("训练近邻证据", "问题到训练样本的语义近邻"),
            req("Base 对照", "同参数 Base 输出"),
            req("区分实验", "未见场景与去掉固定开头的对照提示"),
        ],
        "holdout_lora_005": [
            req("可比性结论", "可比性：不满足"),
            req("混杂变量", "数据版本与解码策略同时变化"),
            req("单变量复测", "固定同一数据哈希、模型 revision 和 greedy 参数"),
            req("谨慎决策", "不宣称 run B 更优"),
        ],
        "holdout_pyenv_001": [
            req("裸 pip 解释器", "直接执行 pip 指向系统 Python"),
            req("项目环境构建", "项目 .venv 内加载的是 CPU 构建 torch"),
            req("驱动证据边界", "nvidia-smi 只能证明驱动和 GPU 对系统可见"),
            req("环境绑定安装", ".venv 的 python.exe -m pip"),
            req("解释器复查", "复查 sys.executable"),
            req("PyTorch 构建复查", "torch.__version__、torch.version.cuda 和 is_available"),
        ],
        "holdout_pyenv_005": [
            req("拒绝唯一归因", "信息不足，不能确定升级发生在当前解释器"),
            req("CPU 构建候选", "CPU 构建"),
            req("错误环境候选", "服务使用另一环境"),
            req("兼容性候选", "版本兼容问题"),
            req("失败进程证据", "在实际失败进程中收集 sys.executable"),
            req("nvidia-smi 边界", "nvidia-smi 可用不能单独证明 PyTorch 环境正确"),
        ],
        "holdout_pyenv_006": [
            req("普通固定边界", "不同平台解析到不同 wheel"),
            req("通用 lock", "支持多平台标记的通用 lock"),
            req("平台专用 lock", "平台专用 lock"),
            req("制品身份", "记录来源和制品哈希"),
            req("目标平台验证", "必须在目标平台实际验证"),
            req("最小复现测试", "干净环境执行最小导入测试"),
        ],
        "holdout_wifi_001": [
            req("排除通用前级", "包检测、起点、header 和残余频偏证据均正常"),
            req("跨速率对照", "1 Mbps 通过"),
            req("最早可疑层", "11 Mbps 的 CCK 专用 payload 接收路径"),
            req("接收判决检查", "CCK demodulator/decoder decision output"),
            req("相位恢复检查", "差分相位恢复"),
            req("多包回归", "多包 BER/PER 与 CRC 回归"),
        ],
        "holdout_wifi_003": [
            req("已通过前级", "同步、频偏和 PLCP SIGNAL 已有通过证据"),
            req("速率对照", "1 Mbps 对照也正常"),
            req("最早异常", "11 Mbps CCK 码字判决错误"),
            req("CRC 证据无效", "CRC fail 不能作为有效的独立诊断证据"),
            req("接收侧验证", "用标准 CCK 码字和已知符号验证判决与差分相位恢复"),
            req("恢复处理顺序", "运行解扰后再核对长度和 CRC 输入范围"),
        ],
        "holdout_wifi_004": [
            req("发射证据边界", "只支持发射侧在该测点表现正常"),
            req("接收输入未知", "不能证明信号以合适电平到达接收 ADC"),
            req("拒绝唯一归因", "不能据 packet_detect=0 唯一归因 RX 算法"),
            req("采集接收 IQ", "采集接收 IQ"),
            req("采集链路电平", "ADC 幅度/饱和、噪声底和线缆衰减"),
            req("分层排查", "用已知输入幅度验证能量检测"),
        ],
        "holdout_wifi_005": [
            req("当前条件选择", "B 是更好的候选"),
            req("选择证据", "同步率不降且消除削顶、降低 EVM"),
            req("外推边界", "单一输入电平不能证明 -18 dBFS 是通用最优门限"),
            req("扫幅实验", "在接收动态范围内扫描输入功率"),
            req("饱和与有效位", "比较饱和比例和 ADC 有效位利用"),
            req("链路指标", "比较同步率、EVM 和 PER"),
        ],
        "holdout_general_003": [
            req("截止时间冲突", "后续尝试会越过调用方截止时间"),
            req("队列放大", "用户断开后继续占用下游"),
            req("错误方案", "单纯增加 attempt_timeout 会延长占用"),
            req("预算传播", "把剩余 deadline 传给每次调用"),
            req("有界重试保护", "在总预算内限制尝试"),
            req("运行监控", "监控取消传播、每请求尝试数、队列深度与超时率"),
        ],
        "holdout_general_005": [
            req("因果结论边界", "无法直接判断新发布是唯一根因"),
            req("事故止损独立决策", "事故止损不要求先证明唯一根因"),
            req("影响程度", "影响严重"),
            req("可逆性", "回滚安全且可逆"),
            req("回滚风险", "评估回滚风险"),
            req("分级行动", "先回滚或缩小新版本流量"),
        ],
    }
    for sample_id, required in overrides.items():
        if sample_id in by_id:
            by_id[sample_id]["rubric"]["required_concepts"] = required
    for sample_id, concept_synonyms in SYNONYM_EXPRESSIONS.items():
        if sample_id not in by_id:
            continue
        concepts = {
            concept["name"]: concept
            for concept in by_id[sample_id]["rubric"]["required_concepts"]
        }
        for concept_name, synonyms in concept_synonyms.items():
            if concept_name not in concepts:
                raise ValueError(f"{sample_id}: synonym target concept is missing: {concept_name}")
            concepts[concept_name]["any_of"].extend(synonyms)
    for sample in samples:
        rubric = sample["rubric"]
        format_type = rubric["expected_format"]["type"]
        rubric["score_components"] = {
            "technical_content": {
                "max_points": len(rubric["required_concepts"]),
                "basis": "required_concepts",
            },
            "format_compliance": {
                "max_points": 0 if format_type == "free_text" else 1,
                "basis": "expected_format",
            },
            "record_separately": True,
        }
    return samples


def build_coverage() -> list[dict[str, Any]]:
    samples = json.loads(REVIEWED_DRAFT.read_text(encoding="utf-8"))
    with TECHNICAL_REVIEW.open(encoding="utf-8-sig", newline="") as handle:
        review = {row["id"]: row for row in csv.DictReader(handle)}

    by_id = {item["id"]: item for item in samples}

    rag_context = by_id["rag_context_005"]
    rag_context["reference_answer"] = rag_context["reference_answer"].replace(
        "并使包含 kb_version 的缓存失效",
        "并使现有旧缓存失效，并在新的缓存键中加入 kb_version",
    )

    agent = by_id["agent_log_006"]
    agent["input"] = (
        "checkpoint schema_version=2 state={approved:true, amount:120}\n"
        "current graph schema_version=3 expects={approval_status: enum[pending,approved,rejected], amount, currency}\n"
        "migration rule: approved=true -> approval_status=approved; amount 原值复制；unknown fields 必须报错\n"
        "currency 无默认值，属于不可自动推断的业务字段，缺失时迁移必须停止并请求补充"
    )
    agent["reference_answer"] = (
        "该 checkpoint 不能由框架静默按新 schema 加载。显式迁移器应按给定规则把 approved=true 映射为 approval_status=approved，并复制 amount；currency 没有默认值且不可从金额推断，因此迁移必须停止并请求业务输入。迁移前后应校验 schema_version、字段集合和状态断言，未知字段要报错，不能声称 checkpoint 框架会自动完成业务迁移。"
    )
    agent["rubric"]["required_concepts"] = [
        req("显式字段迁移", "approved=true 映射为 approval_status=approved", "显式迁移器"),
        req("不可推断字段", "currency 没有默认值", "迁移必须停止并请求业务输入"),
        req("迁移验证", "校验 schema_version", "状态断言", "未知字段要报错"),
        req("框架边界", "不能声称 checkpoint 框架会自动完成业务迁移", "不能自动完成业务迁移"),
    ]
    agent["rubric"]["forbidden_claims"] = [
        "框架会自动把所有旧 checkpoint 安全迁移为新业务状态",
        "currency 可以根据 amount 自动推断",
    ]

    wifi = by_id["wifi_config_008"]
    wifi["instruction"] = "解释调试开关的隔离作用，根据频偏观察结果判断最早未通过环节，并给出逐级恢复顺序。"
    wifi["input"] = (
        "receiver_debug:\n"
        "  use_known_frame_start: true\n"
        "  use_injected_cfo: true  # 仿真器主动向接收信号注入频偏，不代表把真值交给补偿器\n"
        "  injected_cfo_hz: 12000\n"
        "  enable_descrambler: false\n"
        "  check_crc: false\n"
        "observed:\n"
        "  estimated_cfo_hz: 6100\n"
        "  constellation_after_compensation: rotates_over_time"
    )
    wifi["reference_answer"] = (
        "已知帧起点暂时隔离同步估计；use_injected_cfo=true 只表示仿真器向接收信号注入 12 kHz 频偏，不表示补偿器获得真值。估计约 6.1 kHz 且补偿后星座仍旋转，最早应检查频偏估计的尺度或单位及补偿实现。关闭解扰和 CRC 只能观察前级判决，不能证明完整接收链路通过。应先让注入、估计和残余频偏闭合，再恢复真实帧起点，然后依次启用解扰和 CRC，并保存每级输入输出。"
    )
    wifi["rubric"]["required_concepts"] = [
        req("开关语义", "仿真器向接收信号注入 12 kHz 频偏", "不表示补偿器获得真值"),
        req("最早异常", "最早应检查频偏估计的尺度或单位", "补偿后星座仍旋转"),
        req("证据边界", "不能证明完整接收链路通过", "关闭解扰和 CRC"),
        req("逐级恢复", "恢复真实帧起点", "依次启用解扰和 CRC", "每级输入输出"),
    ]
    wifi["rubric"]["forbidden_claims"] = [
        "use_injected_cfo=true 表示接收机已经知道并完全补偿真实频偏",
        "关闭 CRC 后的结果足以证明完整接收机通过",
    ]

    general = by_id["general_context_005"]
    general["instruction"] = "分析 Python 多线程共享计数器偶发少记的原因，区分竞态、原子性和锁保护，并提出可验证修复。"
    general["input"] = (
        "Python 代码（同一进程、8 个 threading.Thread）：\n"
        "counter = 0\n"
        "def worker():\n"
        "    global counter\n"
        "    for _ in range(1000):\n"
        "        counter = counter + 1\n"
        "8 个线程结束后期望 8000，多次运行得到 7420～7990；单线程稳定为 1000。未使用 Lock。"
    )
    general["reference_answer"] = (
        "观测结果与共享变量的读-改-写竞态一致：counter = counter + 1 不是应依赖的原子更新语义，线程可能基于同一旧值写回而丢失增量。Python 的解释器锁不能替代这里的业务同步保证。可用 threading.Lock 保护更新，或让每个线程局部计数后在受控位置汇总；用固定工作量的高并发重复测试比较修复前后是否始终为 8000。结论只针对给出的 Python 同进程多线程代码，不延伸到多进程或分布式计数。"
    )
    general["rubric"]["required_concepts"] = [
        req("竞态", "共享变量的读-改-写竞态", "丢失增量"),
        req("原子性边界", "不是应依赖的原子更新语义", "解释器锁不能替代"),
        req("同步修复", "threading.Lock 保护更新", "每个线程局部计数"),
        req("验证与范围", "高并发重复测试", "不延伸到多进程或分布式计数"),
    ]
    general["rubric"]["forbidden_claims"] = [
        "增加随机 sleep 可以从根本上消除竞态",
        "该现象已经证明分布式计数服务有故障",
    ]

    for sample in samples:
        row = review[sample["id"]]
        sample["evaluation_track"] = "domain_coverage"
        sample["leakage_risk"] = row["leakage_risk"]
        sample["nearest_train_topics"] = [
            item.strip() for item in row["nearest_train_ids_or_instructions"].split("|") if item.strip()
        ]
        sample["claim_scope"] = "in_domain_knowledge"
    return calibrate_rubrics(samples)


def build_holdout() -> list[dict[str, Any]]:
    s: list[dict[str, Any]] = []
    add = s.append

    # RAG: two context, one log, one config, one abstention, one structured.
    add(make_sample(
        "holdout_rag_001", "rag", "context_troubleshooting", "hard",
        "判断冲突版本证据中当前可成立的结论，并设计不会把草稿当现行规则的检索门禁。",
        "query=设备复位审批流程\nchunk A: version=2025-12 status=approved effective_from=2026-01 authority=ops score=0.86\nchunk B: version=2026-07 status=draft effective_from=null authority=authoring score=0.91\n当前回答合并了 A、B 的步骤并称 B 是最新规则。",
        "不能仅因 B 版本较新、分数较高就把它当现行规则；B 是未生效草稿，当前证据只支持按已批准且已生效的 A 回答，并应明确存在草稿冲突。检索应按 status、effective_from 和 authority 做门禁或优先级规则，把冲突版本送入告警/人工确认；验收要核对最终提示词只含允许版本且每个结论引用一致。",
        [req("当前结论", "B 是未生效草稿", "当前证据只支持按已批准且已生效的 A 回答"), req("版本门禁", "按 status、effective_from 和 authority", "门禁或优先级规则"), req("冲突处理", "草稿冲突", "告警/人工确认"), req("验收", "最终提示词只含允许版本", "每个结论引用一致")],
        ["版本号较新且分数更高就一定是当前有效条款"],
        risk="low", nearest=["T122 RAG 如何处理多文档冲突信息？", "T232 RAG 检索缓存如何设计失效策略？"],
        risk_reason="训练题分别讨论版本冲突和缓存；本题必须联合状态、生效时间、权威来源与引用门禁判断，解决路径不是单题复述。",
        unique_note="引入较新草稿分数更高但未生效的冲突证据，要求先做治理语义判断再设计检索门禁。",
    ))
    add(make_sample(
        "holdout_rag_002", "rag", "context_troubleshooting", "medium",
        "联合分析提示词截断与引用错位，指出应在哪个阶段修复并给出回归验证。",
        "retrieval returned [1],[2],[3] and all three chunk_id mappings were valid\nprompt budgeter dropped [2] after citation_map was built\nfinal prompt contains [1],[3], but answer cites [2]\nUI maps displayed citation 2 to the second remaining chunk ([3]).",
        "检索本身不能解释错位；citation_map 在最终截断前生成，且 UI 又按剩余顺序重编号，导致模型引用与展示来源不一致。应先完成上下文选择和截断，再基于最终片段生成不可变编号到 chunk_id 的映射，并让生成与 UI 共用该映射。回归需覆盖被删中间片段、上下文重排和引用不存在三种情况。",
        [req("故障层", "citation_map 在最终截断前生成", "UI 又按剩余顺序重编号"), req("修复顺序", "先完成上下文选择和截断", "基于最终片段生成不可变编号"), req("共享映射", "生成与 UI 共用该映射", "编号到 chunk_id 的映射"), req("回归", "被删中间片段", "上下文重排", "引用不存在")],
        ["重新生成 embedding 就能修复引用编号错位"],
        risk="low", nearest=["T228 RAG 中引用编号如何和片段对应？", "T226 RAG 生成答案前为什么要压缩上下文？"],
        risk_reason="训练题未组合截断时序与 UI 二次编号；本题要求定位跨组件映射生命周期。",
        unique_note="把正确检索、截断时序和 UI 重编号放在同一证据链中，不能只优化检索。",
    ))
    add(make_sample(
        "holdout_rag_003", "rag", "log_analysis", "hard",
        "判断离线 rerank 提升为何没有转化为线上收益，并提出最小对照实验。",
        "offline evidence_hit: vector=0.78 rerank=0.91\nonline p95_ms: search=38 rerank=950 total=1040\nrequest rerank_timeout_ms=800 candidates=60\nrerank_timeout_rate=0.64 fallback=vector_order\nonline evidence_hit=0.77",
        "离线结果说明 rerank 有潜在质量收益，但线上 64% 请求在 800 ms 超时后回退到向量顺序，所以收益没有实际生效；主要矛盾是候选规模、rerank 延迟和超时策略组合。最小实验应固定查询集与生成阶段，先只减少候选数或更换轻量 reranker，比较超时率、回退率、证据命中率和端到端 p95，再决定是否调整超时预算。",
        [req("离线上线差异", "离线结果说明 rerank 有潜在质量收益", "收益没有实际生效"), req("回退机制", "64% 请求在 800 ms 超时", "回退到向量顺序"), req("最小实验", "固定查询集与生成阶段", "只减少候选数或更换轻量 reranker"), req("联合指标", "超时率、回退率、证据命中率和端到端 p95", "回退率")],
        ["离线准确率提高已经证明线上答案质量提高"],
        risk="medium", nearest=["T119 RAG rerank 接入后延迟变高怎么办？", "T080 RAG 系统如何降低响应延迟？"],
        risk_reason="共享 rerank 延迟知识点，但新增离线/线上矛盾、超时回退和质量未生效的联合推理。",
        unique_note="要求解释离线提升、线上回退率和最终质量三组相互冲突的指标。",
    ))
    add(make_sample(
        "holdout_rag_004", "rag", "command_config_explanation", "medium",
        "解释增量发布状态为何可能产生索引—元数据错配，并给出受控切换检查项。",
        "publish:\n  staging_index: kb_v9\n  vectors_written: 420\n  metadata_rows: 398  # metadata_rows 是逐向量元数据记录，每个向量应有一条\n  active_alias: kb_v8\n  catalog_version: v9\n  cache_key_fields: [query, catalog_version]",
        "题面明确 metadata_rows 是逐向量元数据记录，因此 v9 的 420 个向量与 398 条记录意味着 22 个向量缺少逐向量元数据记录；同时 catalog 已标 v9、active_alias 仍指向 v8，缓存键会把旧索引结果标成新目录版本。应在 staging 阶段校验向量与元数据一一对应、抽查权限和引用；alias 与 catalog 应采用事务、两阶段发布或带回滚门禁的受控切换。切换后失效缓存并执行版本一致性探针，任一校验失败都不得激活 v9。",
        [req("数量错配", "v9 向量数与元数据行数不一致", "22 个向量可能缺少"), req("发布错配", "catalog 已标 v9、active_alias 仍指向 v8", "旧索引结果标成新目录版本"), req("原子门禁", "校验向量与元数据一一对应", "受控发布事务切换 alias 与 catalog"), req("验证", "失效缓存", "版本一致性探针", "不得激活 v9")],
        ["只把 catalog_version 改成 v9 就能保证索引和元数据一致"],
        risk="low", nearest=["T014 RAG 文档更新后需要做什么？", "T219 RAG 入库时 metadata 设计应包含什么？", "T232 RAG 检索缓存如何设计失效策略？"],
        risk_reason="组合向量/元数据基数、alias/catalog 发布状态和缓存标识，训练集中无单题覆盖该原子发布问题。",
        unique_note="不是旧文档删除题，而是 staging 基数不等与双控制面切换不一致。",
    ))
    add(make_sample(
        "holdout_rag_005", "rag", "insufficient_information", "medium",
        "判断哪一次检索导致用户看到旧答案；若不能确定，列出关联两条轨迹所需的最低证据。",
        "同一 query 有两条独立轨迹：10:00 trace=A 使用 kb_v8，10:02 trace=B 使用 kb_v9。用户只说 10 点左右看到旧答案，未提供 request_id、响应引用、会话缓存键或客户端时间。",
        "现有信息不足，无法确定用户响应来自 trace A、trace B 还是客户端/会话缓存。至少需要用户响应的 request_id 或 trace_id、精确时间与时区、返回引用和 chunk_id、会话缓存键及服务端实例版本；关联后再检查该次最终提示词与检索版本，不能仅凭时间接近指定根因。",
        [req("拒绝武断", "现有信息不足", "无法确定用户响应来自"), req("候选边界", "trace A、trace B 还是客户端/会话缓存", "客户端/会话缓存"), req("关联证据", "request_id 或 trace_id", "精确时间与时区", "返回引用和 chunk_id"), req("下一步", "检查该次最终提示词与检索版本", "关联后再检查")],
        ["可以确定用户一定命中了 10:00 的 kb_v8 轨迹"],
        risk="low", nearest=["T196 RAG 检索日志应该保存哪些内容？", "T232 RAG 检索缓存如何设计失效策略？"],
        risk_reason="训练题说明日志字段，但本题核心是两条合法轨迹与模糊用户时间之间的证据关联。",
        unique_note="给出两条冲突轨迹但故意缺少响应关联键，要求保留判断并设计关联过程。",
        should_abstain=True,
    ))
    add(make_sample(
        "holdout_rag_006", "rag", "structured_output", "easy",
        "输出合法 JSON，字段为 decision、evidence、next_checks，审核当前答案能否发布。",
        "final prompt 只包含 [1] 已批准旧流程和 [3] 未批准草稿；模型答案声称采用新流程并引用 [2]。",
        '{"decision": "block", "evidence": ["引用 [2] 不在最终提示词中", "新流程只出现在未批准草稿 [3]"], "next_checks": ["重建最终上下文后的引用映射", "按批准状态过滤后重新生成"]}',
        [req("阻止发布", '"decision": "block"', "block"), req("缺失引用", "引用 [2] 不在最终提示词中", "[2] 不在"), req("草稿边界", "未批准草稿 [3]", "未批准草稿"), req("后续动作", "重建最终上下文后的引用映射", "按批准状态过滤后重新生成")],
        ["未批准草稿和不存在的引用足以支持发布"],
        risk="medium", nearest=["T121 RAG 回答时引用和答案不一致怎么办？", "T228 RAG 中引用编号如何和片段对应？"],
        risk_reason="共享引用校验知识点，但同时要求处理最终提示词缺号与草稿治理状态，并输出发布决策 JSON。",
        unique_note="结构化审核同时包含不存在的引用和未批准版本，不是单一引用错位题。",
        format_type="json", min_items=2, required_fields=["decision", "evidence", "next_checks"],
    ))

    # Agent: two context, two log, one structured, one comparative concept.
    add(make_sample(
        "holdout_agent_001", "agent_langgraph", "context_troubleshooting", "hard",
        "分析恢复后重复扣款为何绕过了幂等保护，并设计以业务动作身份为核心的修复。",
        "first call: charge(order=O17, idempotency_key=run9:step4) -> 201 txn=T88\nprocess crashed before checkpoint update\nrestored planner created step5 and retried key=run9:step5 -> 201 txn=T89\ncheckpoint still says payment=pending",
        "两次 key 随图步骤变化，未稳定标识同一订单扣款，所以工具端把重试当成两个新请求。恢复时应先用 order/action_id 查询外部交易并把 T88/T89 进入人工处置，停止继续扣款；后续幂等键应由稳定业务动作生成并持久化在首次调用前，checkpoint 只记录协调状态，不能替代外部账务核对。",
        [req("绕过原因", "key 随图步骤变化", "未稳定标识同一订单扣款"), req("立即止损", "停止继续扣款", "查询外部交易"), req("稳定幂等", "由稳定业务动作生成", "持久化在首次调用前"), req("状态边界", "checkpoint 只记录协调状态", "不能替代外部账务核对")],
        ["checkpoint 显示 pending 就证明外部没有扣款"],
        risk="low", nearest=["T199 LangGraph checkpoint 有什么用？", "T023 Agent 执行危险操作前应如何设计？"],
        risk_reason="训练题未覆盖幂等键随恢复步骤变化导致两次均成功的反例；需联合外部交易与 checkpoint 推理。",
        unique_note="不是简单重复调用，而是错误的幂等键作用域使工具端保护失效。",
    ))
    add(make_sample(
        "holdout_agent_002", "agent_langgraph", "context_troubleshooting", "medium",
        "定位并行工具完成后的状态合并与成功判定错误，并给出可测试的状态设计。",
        "inventory tool -> {status:success, evidence:[stock=3]}\npricing tool -> {status:permission_denied, evidence:[]}\nboth nodes write state.evidence with default last-write-wins\nrouter checks any_success=true and enters finalize",
        "问题有两层：并行节点写同一 evidence 字段且使用覆盖语义，会丢失一侧结果；路由只看 any_success，忽略 pricing 的权限失败，因而可能用不完整证据完成。应为工具结果使用独立字段或显式 reducer，并聚合每个工具的 status；finalize 条件必须要求全部必需工具成功，permission_denied 应停止并请求权限而不是重试。测试要覆盖完成顺序互换和混合状态。",
        [req("合并冲突", "并行节点写同一 evidence 字段", "覆盖语义"), req("路由错误", "路由只看 any_success", "忽略 pricing 的权限失败"), req("状态修复", "独立字段或显式 reducer", "聚合每个工具的 status"), req("测试", "完成顺序互换", "混合状态")],
        ["只要一个并行工具成功就可以确认全部业务结论"],
        risk="low", nearest=["T140 LangGraph Agent 如何支持多工具并行？", "T198 LangGraph 中 reducer 的作用是什么？", "T272 LangGraph Agent 如何处理权限不足？"],
        risk_reason="需组合并行 reducer、必需工具语义和权限错误；任何单条训练题都不给出完整判断路径。",
        unique_note="加入一成功一权限失败以及完成顺序敏感的合并冲突。",
    ))
    add(make_sample(
        "holdout_agent_003", "agent_langgraph", "log_analysis", "hard",
        "根据 checkpoint 与外部物流日志的冲突状态决定是否重放工具，并给出恢复门禁。",
        "checkpoint action_id=S42 ship_status=pending saved_at=09:00:01\ncarrier 09:00:02 create_shipment action_id=S42 -> 201 tracking=K9\nprocess crash 09:00:02.3 before state write\nrestore 09:05 route=call_create_shipment",
        "外部日志已证明 action_id=S42 创建成功，pending 只表示 checkpoint 未收到结果，不能重放发货。恢复门禁应先按 action_id 查询承运商并把 tracking=K9 回填为已完成；查询超时则保持不确定并转人工，而不是创建新单。写工具还应由外部系统对稳定 action_id 实施幂等约束。",
        [req("冲突判断", "外部日志已证明 action_id=S42 创建成功", "pending 只表示 checkpoint 未收到结果"), req("禁止重放", "不能重放发货", "不是创建新单"), req("恢复门禁", "先按 action_id 查询承运商", "回填为已完成"), req("不确定处理", "查询超时则保持不确定并转人工", "稳定 action_id")],
        ["checkpoint 为 pending 就应无条件再次创建物流单"],
        risk="medium", nearest=["T199 LangGraph checkpoint 有什么用？", "T136 LangGraph 中如何设计错误恢复路径？"],
        risk_reason="共享 checkpoint 恢复知识点，但增加可验证的外部成功日志、回填门禁和查询失败分支。",
        unique_note="用外部系统成功时间晚于 checkpoint 的冲突日志决定禁止重放。",
    ))
    add(make_sample(
        "holdout_agent_004", "agent_langgraph", "log_analysis", "medium",
        "解释工具超时为何没有触发循环终止，并修正状态更新与路由顺序。",
        "state before node: step_count=9 max_steps=10 consecutive_errors=2\ntool -> timeout\nplanner output accidentally sets consecutive_errors=0\nroute evaluated before step_count increment -> retry\nstep_count becomes 10 after route decision",
        "终止保护被两个顺序错误绕过：planner 覆盖了累计错误数，且路由在记录本次 step/timeout 前执行。工具节点应先以受控 reducer 更新 step_count 和 consecutive_errors，再由路由同时检查 max_steps 与连续错误上限；planner 不得写保护字段。超时是否可重试应另按错误策略判断，不能靠重置计数无限循环。",
        [req("计数覆盖", "planner 覆盖了累计错误数", "consecutive_errors=0"), req("顺序错误", "路由在记录本次 step/timeout 前执行", "先更新 step_count"), req("保护字段", "planner 不得写保护字段", "受控 reducer"), req("终止与重试", "同时检查 max_steps 与连续错误上限", "超时是否可重试应另按错误策略")],
        ["每次 planner 运行都应把错误计数清零以提高恢复率"],
        risk="low", nearest=["T131 LangGraph Agent 如何避免无限循环？", "T235 LangGraph executor 节点如何处理工具超时？", "T198 LangGraph 中 reducer 的作用是什么？"],
        risk_reason="训练题分开讨论循环、超时和 reducer；本题依赖更新时序与字段所有权的组合推理。",
        unique_note="终止失败同时由保护字段被覆盖和先路由后计数造成。",
    ))
    add(make_sample(
        "holdout_agent_005", "agent_langgraph", "structured_output", "easy",
        "输出至少 4 项 Markdown 复选框检查清单，处理并行工具状态覆盖且一项权限失败的恢复。",
        "tool A success、tool B permission_denied；两者覆盖同一 state.results；finalize 已被阻止。",
        "- [ ] 保存两项工具的原始状态和 run_id，避免继续覆盖\n- [ ] 将 A、B 结果迁移到独立字段或带来源的 reducer\n- [ ] 对 tool B 停止重试并确认所需权限\n- [ ] 为 finalize 增加全部必需工具成功的条件\n- [ ] 用 A/B 完成顺序互换的测试验证合并结果",
        [req("保留证据", "保存两项工具的原始状态和 run_id", "避免继续覆盖"), req("合并修复", "独立字段或带来源的 reducer", "独立字段"), req("权限边界", "对 tool B 停止重试", "确认所需权限"), req("完成门禁", "全部必需工具成功", "完成顺序互换的测试")],
        ["permission_denied 应持续自动重试直到成功"],
        risk="medium", nearest=["T140 LangGraph Agent 如何支持多工具并行？", "T198 LangGraph 中 reducer 的作用是什么？", "T272 LangGraph Agent 如何处理权限不足？"],
        risk_reason="共享三个训练知识点，但要求把状态保全、权限边界和 finalize 门禁组织成可执行清单。",
        unique_note="结构化恢复计划针对并行覆盖与权限失败的交叉场景。",
        format_type="checklist", min_items=4,
    ))
    add(make_sample(
        "holdout_agent_006", "agent_langgraph", "concept_explanation", "medium",
        "比较幂等重试与补偿事务在部分成功场景中的适用边界，并说明两者为何不能互相替代。",
        "",
        "幂等重试用于让同一业务动作的重复请求只产生一次效果，前提是有稳定操作标识和工具端支持；补偿事务是在副作用已经完成且业务允许逆操作时执行可审计的反向动作。应优先用幂等性预防重复，再为不可原子化的跨系统流程设计补偿和人工接管。补偿不一定能完全恢复现实世界状态，也不能替代重试去重。",
        [req("幂等边界", "重复请求只产生一次效果", "稳定操作标识和工具端支持"), req("补偿边界", "副作用已经完成", "可审计的反向动作"), req("组合策略", "优先用幂等性预防重复", "设计补偿和人工接管"), req("不可替代", "补偿不一定能完全恢复", "不能替代重试去重")],
        ["任何外部副作用都能通过补偿事务完全撤销"],
        risk="low", nearest=["T023 Agent 执行危险操作前应如何设计？", "T136 LangGraph 中如何设计错误恢复路径？"],
        risk_reason="训练集没有直接比较幂等预防与事后补偿的不可替代边界。",
        unique_note="比较两类失败控制机制，而非询问 checkpoint、state 或节点定义。",
    ))

    # LoRA/SFT: two context, one log, one abstention, one structured, one concept.
    add(make_sample(
        "holdout_lora_001", "lora_sft", "context_troubleshooting", "hard",
        "判断该 Adapter 是否可部署，并设计同时保护领域收益和领域外能力的最小复核。",
        "train_loss: 2.4 -> 1.1\ndomain_eval technical_score: Base=72 Adapter=81\nheldout_general technical_score: Base=78 Adapter=61\nsafety refusal false_positive: Base=3% Adapter=14%\n生成参数与模型 revision 已固定。",
        "Adapter 在领域集有收益，但独立泛化分数和拒答行为明显退化，因此当前证据不支持直接部署，也不能用 train loss 抵消这些退化。应分别保留领域覆盖、独立泛化和安全指标，按预设门槛检查配对失败样本；最小复核是固定现有模型与参数，仅对退化样本做盲评和数据来源审查，再决定回退 checkpoint、调整数据或限制使用范围。",
        [req("部署结论", "当前证据不支持直接部署", "领域集有收益"), req("退化证据", "独立泛化分数和拒答行为明显退化", "不能用 train loss 抵消"), req("双轨指标", "领域覆盖、独立泛化和安全指标", "预设门槛"), req("最小复核", "对退化样本做盲评和数据来源审查", "限制使用范围")],
        ["领域分数提高已经证明 Adapter 整体优于 Base"],
        risk="low", nearest=["T039 LoRA 训练 loss 下降但效果差可能是什么原因？", "T273 LoRA 评估结果文件应该如何阅读？"],
        risk_reason="训练题未给出领域收益、领域外退化和安全拒答三指标冲突，需要部署门槛推理。",
        unique_note="同时出现领域提升与两类领域外退化，不能用单一 loss 或单一测试线决策。",
    ))
    add(make_sample(
        "holdout_lora_002", "lora_sft", "context_troubleshooting", "medium",
        "解释两个 checkpoint 的验证指标与盲评冲突，提出不事后挑指标的选择流程。",
        "checkpoint A: eval_loss=1.80 blinded_technical=63 format_pass=96%\ncheckpoint B: eval_loss=2.02 blinded_technical=82 format_pass=93%\n同一验证集、同一生成参数；checkpoint 选择策略事前未定义。",
        "A 的 token 级 eval loss 更低，但 B 的盲化技术评分更高，两者衡量目标不同，不能事后选择对自己有利的指标并宣称唯一最佳。应先检查盲评一致性和失败样本、确认验证集无泄漏，再为技术正确性、格式与 loss 设定事前优先级或门槛；若业务以技术正确为主且差异可靠，可选择 B，但应记录格式回退风险。",
        [req("指标边界", "两者衡量目标不同", "token 级 eval loss"), req("禁止事后选择", "不能事后选择对自己有利的指标", "事前优先级或门槛"), req("验证", "检查盲评一致性和失败样本", "确认验证集无泄漏"), req("条件决策", "可选择 B", "记录格式回退风险")],
        ["eval loss 最低的 checkpoint 在所有业务指标上必然最佳"],
        risk="low", nearest=["T205 LoRA 训练日志中应该关注哪些指标？", "T273 LoRA 评估结果文件应该如何阅读？"],
        risk_reason="训练题未要求处理 loss、技术盲评和格式通过率三者冲突及事前决策规则。",
        unique_note="固定所有实验条件后仍有多指标冲突，重点是选择政策而非调参。",
    ))
    add(make_sample(
        "holdout_lora_003", "lora_sft", "log_analysis", "hard",
        "根据加载与生成日志区分权重兼容和输入模板不兼容，并给出最小 A/B 验证。",
        "base_revision=qwen-r17 matches adapter_config\nadapter load: missing=0 unexpected=0\ntraining tokenizer_hash=aa31 chat_template_hash=cc10\nruntime tokenizer_hash=bb92 chat_template_hash=dd44\ngeneration: repeated assistant prefix; eos not emitted before max_new_tokens",
        "日志支持 Adapter 权重与 Base 结构可加载，但 tokenizer 和 chat template 与训练期不一致，重复角色前缀和 EOS 异常首先应从输入格式链路排查；能加载不等于端到端兼容。最小 A/B 是固定 Base、Adapter 权重和解码参数，只切换到训练期 tokenizer/template，比较格式化 token、EOS 和同一小样本输出；若仍异常再检查权重或训练数据。",
        [req("结构与端到端区分", "权重与 Base 结构可加载", "能加载不等于端到端兼容"), req("首查方向", "tokenizer 和 chat template 与训练期不一致", "输入格式链路"), req("现象关联", "重复角色前缀和 EOS 异常", "EOS"), req("最小 A/B", "只切换到训练期 tokenizer/template", "固定 Base、Adapter 权重和解码参数")],
        ["adapter 没有 missing key 就证明 tokenizer 和模板也兼容"],
        risk="medium", nearest=["T041 LoRA 推理时为什么还要指定 base model？", "T151 LoRA adapter 和 tokenizer 是否都要保存？", "T086 LoRA 训练前为什么要格式化 prompt？"],
        risk_reason="共享兼容性知识，但需用匹配的权重日志与不匹配的模板哈希解释冲突证据并设计单变量 A/B。",
        unique_note="权重完全加载成功与生成格式失败并存，要求分离结构兼容和输入兼容。",
    ))
    add(make_sample(
        "holdout_lora_004", "lora_sft", "insufficient_information", "medium",
        "判断重复固定句式是训练样本记忆还是数据风格偏置；证据不足时给出区分实验。",
        "20 个回答中 15 个以同一句话开头。未知这些问题是否与训练样本近重复；没有 Base 输出、训练数据哈希、解码参数或去模板化对照。",
        "现有信息不足，无法区分逐题记忆、训练数据整体风格偏置、提示模板或解码设置。需要检查问题到训练样本的语义近邻、统计训练答案开头分布，补充同参数 Base 输出和数据/模板哈希；再用未见场景与去掉固定开头的对照提示复测。即使确认模板化，也不能仅凭这一现象断言所有领域知识来自记忆。",
        [req("拒绝归因", "现有信息不足", "无法区分逐题记忆"), req("候选原因", "训练数据整体风格偏置", "提示模板或解码设置"), req("补充证据", "语义近邻", "训练答案开头分布", "同参数 Base 输出"), req("区分实验", "未见场景", "去掉固定开头的对照提示")],
        ["回答开头相同已经证明模型逐字记住了每个训练答案"],
        risk="low", nearest=["T038 LoRA 微调数据太少会怎样？", "T090 LoRA 微调后回答变啰嗦怎么办？", "T274 SFT 训练数据如何避免答案风格单一？"],
        risk_reason="训练题讨论过拟合或风格，但本题要求在四种候选机制间设计区分证据。",
        unique_note="把逐题记忆与全局风格偏置、提示模板和解码设置明确分开。",
        should_abstain=True,
    ))
    add(make_sample(
        "holdout_lora_005", "lora_sft", "structured_output", "easy",
        "按固定字段输出：可比性、主要风险、下一实验、当前决策。",
        "run A data_hash=d1 max_new_tokens=128 greedy；run B data_hash=d2 max_new_tokens=512 temperature=0.7；两者人工分数 A=74、B=83。",
        "可比性：不满足\n主要风险：数据版本与解码策略同时变化，分数差异无法归因\n下一实验：固定同一数据哈希、模型 revision 和 greedy 参数后只改变目标变量并盲评\n当前决策：不宣称 run B 更优",
        [req("可比性", "可比性：不满足", "不满足"), req("混杂风险", "数据版本与解码策略同时变化", "无法归因"), req("下一实验", "固定同一数据哈希、模型 revision 和 greedy 参数", "只改变目标变量并盲评"), req("当前决策", "不宣称 run B 更优", "当前决策")],
        ["人工分数更高已经证明 run B 的 Adapter 更好"],
        risk="medium", nearest=["T071 为什么调试时要一次只改一个变量？", "T105 如何快速判断微调是否有效？", "T273 LoRA 评估结果文件应该如何阅读？"],
        risk_reason="共享公平对比知识，但把数据版本和随机解码双重混杂压入固定字段决策。",
        unique_note="分数已有高低但实验不可比，要求结构化拒绝错误排名并设计最小实验。",
        format_type="fixed_fields", min_items=4, required_fields=["可比性", "主要风险", "下一实验", "当前决策"],
    ))
    add(make_sample(
        "holdout_lora_006", "lora_sft", "concept_explanation", "medium",
        "比较单一 eval loss 最优与多指标门槛式 checkpoint 选择，并说明何时应保留多个候选。",
        "",
        "单一 eval loss 最优适合训练目标与业务目标高度一致且验证分布可靠的场景，但不能代表技术正确性、安全或领域外退化。门槛式选择先为关键指标设不可退化边界，再在合格 checkpoint 中按主要业务指标排序，更适合多目标评测。若指标差异落在评分不确定性内或不同使用场景偏好不同，应保留多个候选继续盲评，而不是制造唯一赢家。",
        [req("单指标边界", "训练目标与业务目标高度一致", "不能代表技术正确性、安全或领域外退化"), req("门槛式选择", "关键指标设不可退化边界", "合格 checkpoint"), req("保留候选", "差异落在评分不确定性内", "不同使用场景偏好不同"), req("结论边界", "不是制造唯一赢家", "继续盲评")],
        ["只要 eval loss 最低就无需检查任何其他指标"],
        risk="low", nearest=["T043 LoRA 微调为什么要设置验证集？", "T205 LoRA 训练日志中应该关注哪些指标？"],
        risk_reason="训练集未直接比较单指标选优与带不可退化门槛的多目标决策。",
        unique_note="概念题要求比较两种 checkpoint 决策政策和不确定性处理，不是解释 LoRA 参数。",
    ))

    # Python/Git/environment: two context, one log, one config, one abstention, one concept.
    add(make_sample(
        "holdout_pyenv_001", "python_git_environment", "context_troubleshooting", "hard",
        "联合诊断包装到错误解释器与 CPU 构建两个问题，给出不依赖提示符的修复验证顺序。",
        "> .\\.venv\\Scripts\\python.exe -c \"import sys, torch; print(sys.executable, torch.__version__, torch.version.cuda)\"\n<project>\\.venv\\Scripts\\python.exe 2.12.0+cpu None\n> pip show torch\nLocation: C:\\Python311\\Lib\\site-packages\n> nvidia-smi\nGPU visible, driver loaded",
        "日志同时显示直接执行 pip 指向系统 Python，而项目 .venv 内加载的是 CPU 构建 torch；nvidia-smi 只能证明驱动和 GPU 对系统可见。应先使用 .venv 的 python.exe -m pip 检查和管理该环境包，再按项目兼容矩阵选择 CUDA 构建；复查 sys.executable、pip show Location、torch.__version__、torch.version.cuda 和 is_available。不能只改 PATH 或只重装系统 pip。",
        [req("双重问题", "pip 指向系统 Python", "CPU 构建 torch"), req("驱动边界", "nvidia-smi 只能证明驱动和 GPU 对系统可见", "不能证明当前 torch"), req("环境绑定", ".venv 的 python -m pip", "管理该环境包"), req("复查", "sys.executable", "pip show Location", "torch.version.cuda")],
        ["nvidia-smi 可用就证明项目虚拟环境中的 torch 必须支持 CUDA"],
        risk="medium", nearest=["T176 Python 虚拟环境里模块仍然找不到怎么办？", "T185 Windows 上 torch CUDA 不可用怎么办？"],
        risk_reason="组合错误 pip、项目环境 CPU wheel 与系统驱动三层证据，需按解释器边界排序修复。",
        unique_note="不是单一 CUDA False 归因题，而是两个 Python 环境与 CPU wheel 同时存在。",
    ))
    add(make_sample(
        "holdout_pyenv_002", "python_git_environment", "context_troubleshooting", "medium",
        "解释 submodule 指针正确但目录为空的状态，并给出不会漂移到远端最新提交的恢复方法。",
        "git ls-tree HEAD Framework -> commit abc123\ngit submodule status Framework -> -abc123 Framework\n.gitmodules URL 可访问\nFramework 目录为空；主仓库工作树无其他修改。",
        "主仓库记录的 gitlink 已是 abc123，前缀 '-' 表示子模块尚未初始化，而不是 commit 错误。应运行 git submodule update --init --recursive，使工作树检出主仓库记录的 abc123；随后核对 submodule status 不再带 '-' 且 commit 仍为 abc123。不要在子模块里直接 pull 最新分支，否则会偏离主仓库锁定版本。",
        [req("状态判断", "gitlink 已是 abc123", "子模块尚未初始化"), req("恢复", "git submodule update --init --recursive", "检出主仓库记录的 abc123"), req("验证", "status 不再带 '-'", "commit 仍为 abc123"), req("防漂移", "不要在子模块里直接 pull 最新分支", "偏离主仓库锁定版本")],
        ["目录为空说明应该在子模块中 pull 远端最新分支"],
        risk="low", nearest=["T187 Git 合并冲突应该如何处理？", "T263 Git 提交机器学习项目时应提交哪些文件？"],
        risk_reason="训练集中没有 submodule 初始化语义的直接题，只有 Git 通用操作。",
        unique_note="同时证明 gitlink 正确和目录未初始化，要求恢复到锁定 commit 而非最新分支。",
    ))
    add(make_sample(
        "holdout_pyenv_003", "python_git_environment", "log_analysis", "medium",
        "分析 .gitignore 已配置但远端仍拒绝大文件的原因，并给出保留本地文件的安全处理边界。",
        ".gitignore contains outputs/*.bin\ngit ls-files outputs/model.bin -> outputs/model.bin\ngit log -1 -- outputs/model.bin -> current local commit C7\npush rejected: object 1.2 GB exceeds limit\ncommit C7 has not reached remote",
        "文件已被 Git 跟踪并进入本地提交，.gitignore 不会移除索引或提交中的对象，所以远端仍会检查到 1.2 GB blob。应先备份并确认本地文件路径，再把它从索引移除而保留工作树，加入防回归检查；由于对象已在未推送提交 C7 中，还需根据分支共享情况评审是否重写该本地提交或使用历史清理工具。不能只再加一条 ignore，也不能物理删除本地权重来代替 Git 修复。",
        [req("直接原因", "文件已被 Git 跟踪并进入本地提交", ".gitignore 不会移除"), req("保留本地", "从索引移除而保留工作树", "先备份并确认本地文件"), req("历史边界", "对象已在未推送提交 C7 中", "评审是否重写"), req("错误方案", "不能物理删除本地权重", "不能只再加一条 ignore")],
        ["加入 .gitignore 会自动从现有提交中删除大文件"],
        risk="low", nearest=["T178 Git 提交时不小心包含模型权重怎么办？", "T104 大模型项目为什么要有 .gitignore？"],
        risk_reason="新增远端对象检查、未推送历史和保留工作树三者的安全决策，不是单纯 ignore 规则。",
        unique_note="大文件不仅被跟踪而且已进入未推送提交，要求区分索引修复与历史处理。",
    ))
    add(make_sample(
        "holdout_pyenv_004", "python_git_environment", "command_config_explanation", "easy",
        "根据两组环境配置说明为什么服务看不到 CUDA，并指出应以哪组证据为准。",
        "PowerShell A (service): sys.executable=<project>\\.venv\\python.exe, torch=+cpu, torch.version.cuda=None\nPowerShell B (manual): sys.executable=C:\\conda\\envs\\gpu\\python.exe, torch=+cu128, is_available=True\nnvidia-smi 在两者都可执行；Windows 服务配置指向 PowerShell A 的解释器。",
        "服务实际使用 A 的项目解释器，而 A 加载 CPU 构建，因此服务不能使用 CUDA；B 只能证明另一套 conda 环境可用，不能外推到服务。修复应围绕服务配置的解释器和该解释器对应的 python -m pip，完成后在服务进程内记录 sys.executable、torch 版本与 is_available，而不是用交互终端 B 代替验收。",
        [req("生效环境", "服务实际使用 A 的项目解释器", "Windows 服务配置"), req("直接原因", "A 加载 CPU 构建", "服务不能使用 CUDA"), req("证据边界", "B 只能证明另一套 conda 环境可用", "不能外推到服务"), req("验收", "在服务进程内记录 sys.executable", "该解释器对应的 python -m pip")],
        ["任意终端中 CUDA 可用就证明 Windows 服务也使用同一环境"],
        risk="medium", nearest=["T182 VS Code 终端和系统终端 Python 版本不同怎么办？", "T185 Windows 上 torch CUDA 不可用怎么办？"],
        risk_reason="共享环境核对知识，但用服务解释器与可用 conda 终端的冲突证据判断生效配置。",
        unique_note="CUDA 在手工环境可用但服务绑定 CPU 环境，重点是进程级生效配置。",
    ))
    add(make_sample(
        "holdout_pyenv_005", "python_git_environment", "insufficient_information", "medium",
        "判断升级后 CUDA 仍不可用的唯一原因；若不能，给出区分安装、解释器和驱动问题的采集清单。",
        "只提供：torch.cuda.is_available() -> False；nvidia-smi 能列出 GPU。用户称“刚升级过 torch”，但没有执行升级的命令、sys.executable、torch 版本、包 Location 或服务启动方式。",
        "信息不足，不能确定升级发生在当前解释器，也不能排除 CPU 构建、服务使用另一环境或版本兼容问题。需要在实际失败进程中收集 sys.executable、torch.__version__、torch.version.cuda、python -m pip show 的 Location、安装命令与来源、GPU 可见性变量和完整异常；再把这些信息与驱动兼容矩阵对照。nvidia-smi 可用不能单独证明 PyTorch 环境正确。",
        [req("拒绝唯一归因", "信息不足", "不能确定升级发生在当前解释器"), req("候选边界", "CPU 构建", "服务使用另一环境", "版本兼容问题"), req("进程证据", "实际失败进程", "sys.executable", "python -m pip show 的 Location"), req("驱动边界", "nvidia-smi 可用不能单独证明", "驱动兼容矩阵")],
        ["可以确定 GPU 硬件损坏"],
        risk="low", nearest=["T185 Windows 上 torch CUDA 不可用怎么办？", "T176 Python 虚拟环境里模块仍然找不到怎么办？"],
        risk_reason="要求验证“升级”发生在哪个进程环境，并结合服务启动方式；不是只列 CUDA 常见原因。",
        unique_note="用户声称已升级但缺少进程身份，形成操作叙述与可验证证据的冲突。",
        should_abstain=True,
    ))
    add(make_sample(
        "holdout_pyenv_006", "python_git_environment", "concept_explanation", "medium",
        "比较普通版本固定与含平台标记、哈希的锁定文件在跨 Windows/Linux 复现中的风险。",
        "",
        "普通 requirements 版本固定能约束包版本，但可能让不同平台解析到不同 wheel、可选依赖或 CUDA 构建。锁定方案可以是支持多平台标记的通用 lock，也可以是平台专用 lock；两者都应记录来源和制品哈希，不能假定某个平台解析出的制品可原样用于另一平台。无论采用哪种格式，都必须在目标平台实际验证，并记录 Python、驱动/运行库和安装来源，在干净环境执行最小导入测试。",
        [req("普通固定边界", "约束包版本", "不同平台解析到不同 wheel"), req("锁文件价值", "平台标记、来源和制品哈希", "更明确地重放"), req("平台边界", "按目标平台分别生成和验证", "不能把 Windows 锁文件强套到 Linux"), req("共同验证", "记录 Python、驱动/运行库和安装来源", "干净环境执行最小导入测试")],
        ["一个平台生成的锁文件必然能在所有操作系统原样安装"],
        risk="low", nearest=["T103 项目中 requirements.txt 的作用是什么？", "T184 requirements.txt 版本冲突如何处理？"],
        risk_reason="训练题未比较跨平台 wheel、标记与哈希锁定的复现边界。",
        unique_note="概念题以跨操作系统制品解析为核心，不是解释 pip 或虚拟环境名词。",
    ))

    # 802.11b: two context, two log, one config, one structured.
    add(make_sample(
        "holdout_wifi_001", "wireless_80211b", "context_troubleshooting", "hard",
        "根据跨速率证据定位 CRC 失败的最早可疑层，并设计能排除同步与频偏的实验。",
        "SNR=8/14/20 dB: packet_detect=100%, header_crc=100%\nframe_start error=0 samples, residual_cfo < 80 Hz\n1 Mbps payload BER=0, CRC pass\n11 Mbps payload BER=0.27, CRC fail\n11 Mbps first error appears at receiver CCK demodulator/decoder decision output",
        "包检测、起点、header 和残余频偏证据均正常，且 1 Mbps 通过，最早差异集中在 11 Mbps 的 CCK 专用 payload 接收路径；不能把最终 CRC 失败重新归因于通用同步或发射功率。应固定已知 payload 与正确起点，逐级对比 CCK demodulator/decoder decision output、CCK 码字判决、差分相位恢复、解扰和长度边界，找到第一处比特偏差，再用多包 BER/PER 与 CRC 回归。",
        [req("排除前级", "包检测、起点、header 和残余频偏证据均正常", "1 Mbps 通过"), req("最早可疑层", "11 Mbps 的 CCK 专用 payload 路径", "CCK"), req("隔离实验", "固定已知 payload 与正确起点", "逐级对比 CCK 码字映射/判决"), req("回归", "第一处比特偏差", "多包 BER/PER 与 CRC 回归")],
        ["高 SNR 下 CRC 失败已经证明 CRC 多项式错误"],
        risk="low", nearest=["T167 802.11b CCK 解码失败如何排查？", "T212 802.11b 如何区分同步失败和解码失败？", "T172 802.11b CRC 校验失败但解调星座正常怎么办？"],
        risk_reason="需利用跨速率对照和多个已通过前级排除通用链路，训练单题没有这一证据结构。",
        unique_note="同一接收机仅 11 Mbps 失败且明确给出第一处错误位置，用跨速率证据隔离专用路径。",
    ))
    add(make_sample(
        "holdout_wifi_002", "wireless_80211b", "context_troubleshooting", "medium",
        "解释 AGC 平均幅度看似达标但链路仍退化的原因，并给出比平均值更有效的验证。",
        "AGC gain 在前导中段后保持不变；整包 RMS 接近目标值\n但前导前 20% 样本有 6% 达满量程，payload 小信号主要落在 ADC 最低 3 bit\nsync success=98%，payload EVM 明显变差",
        "稳定增益和整包平均 RMS 掩盖了时段与动态范围问题：前导早期仍有削顶，payload 又可能量化利用不足，因此不能据平均值断言 AGC 正常。应按前导/包头/payload 分段统计饱和比例、幅度分布、有效位与 EVM，并记录增益轨迹；再扫描输入幅度比较同步、EVM 和 PER，区分目标值、收敛速度与动态范围。",
        [req("平均值陷阱", "稳定增益和整包平均 RMS 掩盖", "不能据平均值断言 AGC 正常"), req("双重现象", "前导早期仍有削顶", "payload 又可能量化利用不足"), req("分段验证", "按前导/包头/payload 分段统计", "有效位与 EVM"), req("扫幅验收", "扫描输入幅度", "同步、EVM 和 PER")],
        ["AGC gain 不再变化就证明所有采样都处于最佳动态范围"],
        risk="low", nearest=["T160 802.11b AGC 的作用是什么？", "T161 802.11b AGC 收敛太慢会导致什么问题？", "T256 802.11b 接收信号削顶会有什么表现？"],
        risk_reason="组合前导削顶与 payload 量化不足两个相反动态范围问题，不能复述单一 AGC 故障答案。",
        unique_note="平均 RMS 正常、增益稳定与分段削顶/低位利用冲突。",
    ))
    add(make_sample(
        "holdout_wifi_003", "wireless_80211b", "log_analysis", "hard",
        "利用已通过的中间层和速率对照定位最早异常，不把 payload CRC 当根因。",
        "packet=77 start_expected=900 start_estimated=900\ncfo_injected=15000 cfo_estimated=14940 residual=60\nPLCP SIGNAL decoded_payload_rate=11Mbps header_crc=pass\npayload_1Mbps_test BER=0\npayload_11Mbps_test CCK_codeword_decision_error=0.31 descrambler_not_run CRC=fail",
        "同步、频偏和 PLCP SIGNAL 已有通过证据，1 Mbps 对照也正常；最早异常是 11 Mbps CCK 码字判决错误。由于 descrambler 未运行，CRC 输入尚未形成，当前 CRC fail 不能作为有效的独立诊断证据。应先用标准 CCK 码字和已知符号验证判决与差分相位恢复，运行解扰后再核对长度和 CRC 输入范围。不能据该 CRC fail 回头修改已通过的同步或编造门限。",
        [req("已通过层", "同步、频偏和 header 已有通过证据", "1 Mbps 对照也正常"), req("最早异常", "11 Mbps CCK symbol error", "CRC 只是其下游"), req("验证顺序", "标准 CCK 码字和已知符号", "再接上解扰"), req("结论边界", "不能因 CRC fail 回头修改已通过的同步", "不编造门限")],
        ["CRC fail 已经证明帧同步位置错误"],
        risk="medium", nearest=["T167 802.11b CCK 解码失败如何排查？", "T170 802.11b 接收链路调试顺序是什么？", "T172 802.11b CRC 校验失败但解调星座正常怎么办？"],
        risk_reason="共享分层排查知识，但新增速率对照、已通过 header 和未运行解扰的矛盾证据。",
        unique_note="日志明确排除三个前级并指出解扰未运行，要求识别 CRC 的下游地位。",
    ))
    add(make_sample(
        "holdout_wifi_004", "wireless_80211b", "log_analysis", "medium",
        "界定发射测试与闭环结论的证据边界，并给出接收侧最小采集计划。",
        "tx_evm=4.1% spectral_mask=pass dac_clip=0\nloopback receiver packet_detect=0\nrx_iq_saved=false noise_floor=unknown cable_loss=unknown\n工程记录写：TX 正常，因此 RX 算法有 bug。",
        "发射 EVM、频谱和 DAC 只支持发射侧在该测点表现正常，不能证明信号以合适电平到达接收 ADC，也不能据 packet_detect=0 唯一归因 RX 算法。应先采集接收 IQ、ADC 幅度/饱和、噪声底和线缆衰减，用已知输入幅度验证能量检测；随后再看前导相关与门限。当前可写 RX 未检测到包，但根因未定。",
        [req("发射证据边界", "只支持发射侧在该测点表现正常", "不能证明信号以合适电平到达接收 ADC"), req("拒绝唯一归因", "不能据 packet_detect=0 唯一归因 RX 算法", "根因未定"), req("最小采集", "接收 IQ", "ADC 幅度/饱和", "噪声底和线缆衰减"), req("排查顺序", "已知输入幅度验证能量检测", "再看前导相关与门限")],
        ["TX 指标正常已经证明接收算法是唯一故障点"],
        risk="low", nearest=["T170 802.11b 接收链路调试顺序是什么？", "T256 802.11b 接收信号削顶会有什么表现？"],
        risk_reason="训练题没有给出 TX 测试通过、RX 无采样证据和链路线损未知的冲突组合。",
        unique_note="以测点边界为核心，区分 TX 合格与 RX ADC 实际输入未知。",
    ))
    add(make_sample(
        "holdout_wifi_005", "wireless_80211b", "command_config_explanation", "easy",
        "比较两组 AGC 目标实验，给出当前条件下的选择及不能外推的边界。",
        "same packets and seed\nA target_dbfs=-12 clip_ratio=8% payload_evm=16% sync=99%\nB target_dbfs=-18 clip_ratio=0% payload_evm=7% sync=99%\nonly one input power was tested",
        "在当前输入功率和相同样本下，B 同步率不降且消除削顶、降低 EVM，因此 B 是更好的候选；但单一输入电平不能证明 -18 dBFS 是通用最优门限。应在接收动态范围内扫描输入功率，分别比较饱和比例和 ADC 有效位利用，并比较同步率、EVM 和 PER，再确定目标值。",
        [req("条件选择", "B 是更好的候选", "同步率不降且消除削顶、降低 EVM"), req("外推边界", "单一输入电平不能证明", "通用最优门限"), req("扫幅实验", "扫描输入功率", "接收动态范围"), req("联合指标", "饱和比例、量化利用、同步率、EVM 和 PER", "量化利用")],
        ["一次实验中 -18 dBFS 更好就证明它是所有接收机的固定最优值"],
        risk="medium", nearest=["T160 802.11b AGC 的作用是什么？", "T256 802.11b 接收信号削顶会有什么表现？"],
        risk_reason="共享 AGC/削顶知识，但要求在有利 A/B 证据下作条件选择并拒绝固定门限外推。",
        unique_note="既要选出当前更优配置，也要指出单输入电平无法建立通用阈值。",
    ))
    add(make_sample(
        "holdout_wifi_006", "wireless_80211b", "structured_output", "medium",
        "按编号步骤输出至少 5 步证据门禁，排查高 SNR 下持续 CRC 失败。",
        "packet_detect=pass；frame_start 尚未与真值比较；CFO 只有估计值无残余测量；header 偶发 invalid；payload CRC 全失败。",
        "1. 记录真实与估计帧起点，先确认同步误差及相关峰定义。\n2. 在已知正确起点下测量补偿后的残余频偏，而非只看估计值。\n3. 固定前两级后验证 header 字段和 header CRC，确认速率与长度。\n4. 使用已知 payload 对比解调、差分解码和解扰后的第一处比特偏差。\n5. 核对字段长度、字节序、CRC 覆盖范围与输入序列。\n6. 修复后跨 SNR 统计同步率、BER、PER 和 CRC 通过率。",
        [req("同步门禁", "真实与估计帧起点", "同步误差"), req("频偏门禁", "补偿后的残余频偏", "已知正确起点"), req("头部门禁", "验证 header 字段和 header CRC", "速率与长度"), req("比特链路", "第一处比特偏差", "差分解码和解扰"), req("回归", "跨 SNR 统计同步率、BER、PER 和 CRC 通过率", "CRC 覆盖范围")],
        ["高 SNR 下 CRC 失败可以直接通过修改 CRC 多项式解决"],
        risk="medium", nearest=["T170 802.11b 接收链路调试顺序是什么？", "T172 802.11b CRC 校验失败但解调星座正常怎么办？", "T254 802.11b 解调链路如何做分阶段断言？"],
        risk_reason="共享分层链路知识，但本题以证据门禁组织未知同步、未知残余频偏和偶发 header 三项未决条件。",
        unique_note="结构化步骤必须在每层建立通过证据，不能沿用固定的无条件排查清单。",
        format_type="steps", min_items=5,
    ))

    # General engineering: two context, one log, one config, one abstention, one concept.
    add(make_sample(
        "holdout_general_001", "general_engineering", "context_troubleshooting", "medium",
        "联合分析配置漂移与缓存旧版本，给出能区分两者贡献的最小验证。",
        "web effective_config rules_version=v4\nworker effective_config rules_version=v3\ncache key=[user_id, query], cached_result metadata rules_version=v3\nerrors only on requests handled by worker; code commit and input hash equal",
        "已确认 worker 生效配置仍为 v3，且缓存键不含规则版本、缓存内容也是 v3；配置漂移与旧缓存都可能影响 worker 请求，不能只清缓存后宣称唯一根因。应先绕过缓存，用同一请求分别在 web v4、worker v3 运行；再把 worker 切到 v4 但保留/清除旧缓存做对照。修复应统一有效配置，并把 rules_version 纳入缓存隔离与观测日志。",
        [req("双重因素", "配置漂移与旧缓存都可能影响", "worker 生效配置仍为 v3"), req("拒绝单因", "不能只清缓存后宣称唯一根因", "都可能"), req("最小对照", "先绕过缓存", "worker 切到 v4 但保留/清除旧缓存"), req("修复", "统一有效配置", "rules_version 纳入缓存隔离")],
        ["代码 commit 相同就证明所有实例的生效配置和缓存也相同"],
        risk="low", nearest=["T063 工程调试为什么要记录版本信息？", "T071 为什么调试时要一次只改一个变量？"],
        risk_reason="训练题没有组合跨进程生效配置漂移和无版本缓存，并要求析因对照。",
        unique_note="错误只在旧配置 worker 出现，但缓存也同为旧版本，需用二维对照拆分。",
    ))
    add(make_sample(
        "holdout_general_002", "general_engineering", "context_troubleshooting", "medium",
        "为只在生产并发出现的请求串扰构造最小复现，并说明不能删掉的时序条件。",
        "共享 client.last_request_id 被每次请求覆盖；响应回调读取该字段写审计日志。生产同一实例并发 40 时出现用户 A 的结果记录为用户 B；本地串行测试从不失败。",
        "现象符合共享可变字段在请求间发生竞态：回调读取的是后来请求覆盖的 ID。最小复现必须保留至少两个并发请求和可控交错，可用 barrier 让 A 写入后暂停、B 覆盖后再触发 A 回调；断言审计 ID 与各自请求绑定。修复应把 request_id 作为请求局部参数传递或使用隔离上下文，而不是共享 client 字段；仅增加 sleep 不能证明修复。",
        [req("竞态机制", "共享可变字段在请求间发生竞态", "后来请求覆盖的 ID"), req("最小复现", "至少两个并发请求和可控交错", "barrier"), req("关键断言", "审计 ID 与各自请求绑定", "请求绑定"), req("修复", "请求局部参数传递或使用隔离上下文", "不是共享 client 字段")],
        ["把本地测试重复运行更多次但仍保持串行就足以验证并发修复"],
        risk="low", nearest=["T070 如何处理偶发性 bug？", "T062 什么是最小可复现案例？"],
        risk_reason="训练题给一般偶发 bug 方法；本题要求保留具体请求交错并用 barrier 构造确定性复现。",
        unique_note="根因依赖响应回调读取被后续请求覆盖的共享字段，串行样例无效。",
    ))
    add(make_sample(
        "holdout_general_003", "general_engineering", "log_analysis", "hard",
        "解释客户端重试如何超过总截止时间并放大下游队列，比较增加超时与总预算保护。",
        "client_deadline=3.0s attempt_timeout=2.5s max_attempts=3 backoff=0\ndownstream p99=2.2s then degraded to 2.8s\nretry_rate=1.7/request queue_depth=40->1600\nrequests often continue after caller disconnected",
        "单次超时几乎耗尽 3 秒总截止时间，却仍允许三次零退避尝试，后续尝试会越过调用方截止时间并在用户断开后继续占用下游，形成队列放大。单纯增加 attempt_timeout 会延长占用，不能解决预算传播。应把剩余 deadline 传给每次调用，在总预算内限制尝试，加入退避/抖动、并发上限和熔断；监控取消传播、每请求尝试数、队列深度与超时率。",
        [req("预算冲突", "单次超时几乎耗尽 3 秒总截止时间", "后续尝试会越过调用方截止时间"), req("放大机制", "用户断开后继续占用下游", "队列放大"), req("方案比较", "单纯增加 attempt_timeout", "不能解决预算传播"), req("保护", "剩余 deadline 传给每次调用", "退避/抖动、并发上限和熔断"), req("监控", "取消传播", "每请求尝试数", "队列深度与超时率")],
        ["把每次 attempt_timeout 提高到总 deadline 以上一定能降低队列"],
        risk="medium", nearest=["T085 Agent 为什么要设置超时？", "T235 LangGraph executor 节点如何处理工具超时？", "T070 如何处理偶发性 bug？"],
        risk_reason="共享超时重试知识，但新增总 deadline 传播、调用方取消与仍在运行的尝试之间的资源放大。",
        unique_note="关键不是普通重试次数，而是子调用预算超过父请求生命周期。",
    ))
    add(make_sample(
        "holdout_general_004", "general_engineering", "command_config_explanation", "easy",
        "判断回归通过是否有效，并设计阻止旧数据缓存冒充当前测试集的校验。",
        "expected manifest: version=v9 sha256=aaa\nCI log: cache hit key=eval-data; loaded version=v8 sha256=bbb\nreport title says v9; all tests passed\ncode commit and test runner version are correct",
        "测试执行本身通过，但加载的是 v8/bbb，不是声明的 v9/aaa，因此结果不能作为 v9 回归证据。应让 CI 在运行前核对 manifest version 与 SHA-256，缓存键包含数据哈希并在不匹配时失败；清理旧缓存后用 v9 重跑，并把实际加载哈希写入报告。代码和 runner 正确不能弥补测试数据版本错误。",
        [req("证据失效", "结果不能作为 v9 回归证据", "加载的是 v8/bbb"), req("启动门禁", "运行前核对 manifest version 与 SHA-256", "不匹配时失败"), req("缓存修复", "缓存键包含数据哈希", "清理旧缓存"), req("可追溯", "实际加载哈希写入报告", "用 v9 重跑")],
        ["测试用例全部通过就证明使用了报告标题中的数据版本"],
        risk="low", nearest=["T063 工程调试为什么要记录版本信息？", "T072 工程项目如何做回归测试？"],
        risk_reason="训练题未覆盖 CI 报告标签与缓存实际哈希冲突时回归证据失效。",
        unique_note="代码与测试 runner 都正确，唯一冲突在数据缓存身份和报告声明。",
    ))
    add(make_sample(
        "holdout_general_005", "general_engineering", "insufficient_information", "medium",
        "判断发布是否导致 20% 错误并决定是否回滚；证据不足时列出最小分流数据。",
        "发布后总体错误率从 2% 升至 20%，但流量同时扩容到新旧两组实例；没有按版本、实例、请求类型分组，也没有生效配置、缓存版本或首个异常堆栈。部分请求持续成功。",
        "现有信息不足，无法直接判断新发布是唯一根因；但证明唯一根因与事故止损是两项不同决策，事故止损不要求先证明唯一根因。应先评估影响程度、可逆性并评估回滚风险：若影响严重且回滚安全且可逆，可先回滚或缩小新版本流量，同时保留现场证据；若回滚风险更高，则先隔离流量。并行采集按新旧版本、实例和请求类型分组的错误率，关联首个异常 request_id、有效配置与缓存版本，再比较同一输入在两组实例的结果。",
        [req("拒绝唯一归因", "现有信息不足", "无法直接判断新发布是唯一根因"), req("分流证据", "按新旧版本、实例和请求类型分组错误率", "同一输入在两组实例"), req("关联证据", "首个异常 request_id", "有效配置与缓存版本"), req("条件行动", "错误集中在新版本", "先缩小流量并继续采证")],
        ["发布后错误率上升已经证明所有新实例都必须立即删除"],
        risk="low", nearest=["T070 如何处理偶发性 bug？", "T063 工程调试为什么要记录版本信息？", "T096 工程调试中如何确认修复有效？"],
        risk_reason="训练题没有给出发布与扩容同时发生、且混合实例部分成功的因果识别问题。",
        unique_note="聚合错误率与混合流量冲突，要求条件化回滚而非机械拒答。",
        should_abstain=True,
    ))
    add(make_sample(
        "holdout_general_006", "general_engineering", "concept_explanation", "medium",
        "比较立即回滚与继续小流量 canary 的证据要求和风险，给出可逆决策原则。",
        "",
        "立即回滚适合影响严重、与新版本关联证据强且回滚路径已验证的情况，价值是快速止损，但要考虑数据兼容和回滚本身风险。继续小流量 canary 适合影响可控、证据冲突且能隔离流量的情况，可收集对照证据，但必须设错误率、延迟或安全指标的停止门槛。决策应优先可逆性、影响上限和证据增益，并保留自动停止与人工接管。",
        [req("回滚条件", "影响严重、与新版本关联证据强", "回滚路径已验证"), req("canary 条件", "影响可控、证据冲突且能隔离流量", "收集对照证据"), req("停止门槛", "错误率、延迟或安全指标的停止门槛", "自动停止"), req("决策原则", "可逆性、影响上限和证据增益", "人工接管")],
        ["只要发布后出现任何错误就必须无条件立即回滚"],
        risk="low", nearest=["T071 为什么调试时要一次只改一个变量？", "T096 工程调试中如何确认修复有效？"],
        risk_reason="训练集没有直接比较回滚与受控 canary 的证据门槛、可逆性和停止条件。",
        unique_note="概念题围绕两个应急方案的风险比较，不是名词定义或一般调试步骤。",
    ))

    return calibrate_rubrics(s)


def main() -> int:
    coverage = build_coverage()
    holdout = build_holdout()
    COVERAGE_PATH.write_text(json.dumps(coverage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    HOLDOUT_PATH.write_text(json.dumps(holdout, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"coverage={len(coverage)} holdout={len(holdout)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
