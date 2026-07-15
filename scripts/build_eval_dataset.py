#!/usr/bin/env python3
"""Build the authored V2.0.2 fixed test set and its manual-review sheet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from validate_eval_dataset import compare_with_train, load_json_array


def concept(name: str, *terms: str) -> dict[str, Any]:
    return {"name": name, "any_of": list(terms)}


def sample(
    sample_id: str,
    domain: str,
    task_type: str,
    difficulty: str,
    instruction: str,
    input_text: str,
    answer: str,
    required: list[dict[str, Any]],
    *,
    optional: list[dict[str, Any]] | None = None,
    forbidden: list[str] | None = None,
    format_type: str = "free_text",
    min_items: int = 0,
    required_fields: list[str] | None = None,
    notes: str = "按语义命中核心要点；同义表达可接受，不要求逐字一致。",
) -> dict[str, Any]:
    return {
        "id": sample_id,
        "domain": domain,
        "task_type": task_type,
        "difficulty": difficulty,
        "instruction": instruction,
        "input": input_text,
        "reference_answer": answer,
        "rubric": {
            "required_concepts": required,
            "optional_concepts": optional or [],
            "forbidden_claims": forbidden or ["无需证据即可确定唯一根因"],
            "expected_format": {
                "type": format_type,
                "min_items": min_items,
                "required_fields": required_fields or [],
            },
            "should_abstain": task_type == "insufficient_information",
            "scoring_notes": notes,
        },
    }


SAMPLES = [
    # RAG: 2 concept, 3 context, 2 log, 1 command/config, 1 abstention, 1 structured.
    sample(
        "rag_concept_001", "rag", "concept_explanation", "easy",
        "解释检索命中与答案有依据之间的区别，并说明为什么两者要分开评估。", "",
        "检索命中只表示候选片段与问题相关；答案有依据还要求关键结论能由进入提示词的证据支持。应分别检查召回/排序和生成忠实度，因为相关片段可能缺少答案，模型也可能忽略正确证据。",
        [concept("检索命中的含义", "候选片段与问题相关", "召回相关片段"), concept("有依据的含义", "关键结论能由进入提示词的证据支持", "结论有证据支持"), concept("分层评估", "分别检查召回/排序和生成忠实度", "分开评估检索与生成")],
        optional=[concept("反例", "模型也可能忽略正确证据")], forbidden=["检索相关就必然能得到正确答案"],
    ),
    sample(
        "rag_concept_002", "rag", "concept_explanation", "medium",
        "说明版本化知识库中 document_id、内容哈希和版本号各自解决什么问题。", "",
        "document_id 用于把同一来源的片段归组并支持整文档删除；内容哈希用于识别未变化内容和重复写入；版本号用于区分新旧发布并控制检索优先级。三者应共同保留，不能互相替代。",
        [concept("文档标识", "document_id 用于把同一来源的片段归组", "支持整文档删除"), concept("内容去重", "内容哈希用于识别未变化内容和重复写入", "内容哈希用于去重"), concept("版本控制", "版本号用于区分新旧发布", "控制检索优先级")],
        forbidden=["只保留自增 chunk 编号即可可靠处理版本更新"],
    ),
    sample(
        "rag_context_003", "rag", "context_troubleshooting", "medium",
        "根据解析结果定位扫描文档无法检索的链路位置，并给出验证步骤。",
        "入库任务显示 pages=24、extracted_chars=0、chunks=0、vectors_written=0；文件预览中每页都是图片。",
        "故障首先发生在文本提取阶段：页面为图片且 extracted_chars=0，因此后续没有 chunk 和向量。应对页面执行 OCR，抽查识别文本与页码，再重新切分、生成向量并用文档中的唯一术语做检索验证。",
        [concept("定位解析阶段", "故障首先发生在文本提取阶段", "文本提取阶段"), concept("OCR", "执行 OCR", "需要 OCR"), concept("重建与验证", "重新切分、生成向量", "唯一术语做检索验证")],
        forbidden=["提高 top_k 就能修复零文本入库"],
    ),
    sample(
        "rag_context_004", "rag", "context_troubleshooting", "hard",
        "分析上下文割裂的原因，提出不依赖拍脑袋阈值的切分改进与验收方法。",
        "片段 A 末尾是“告警触发后进入保护模式”；片段 B 开头是“恢复前必须先清除锁存位”。当前按 180 字硬切，overlap=0，标题未写入 metadata。",
        "硬字符切分、零 overlap 和标题缺失共同破坏了语义连续性。应优先按标题和段落边界切分，给相邻片段保留适量重叠，并把标题路径写入文本或 metadata。用问题到期望片段的标注集比较 top-k 召回和答案证据完整性，再决定参数。",
        [concept("原因", "硬字符切分、零 overlap 和标题缺失", "语义连续性"), concept("切分改进", "按标题和段落边界切分", "保留适量重叠"), concept("验收", "问题到期望片段的标注集", "比较 top-k 召回和答案证据完整性")],
        forbidden=["固定把 overlap 设置成某个比例即可保证最优"],
    ),
    sample(
        "rag_context_005", "rag", "context_troubleshooting", "medium",
        "解释增量更新后新旧条款同时出现的可能机制，并给出安全修复顺序。",
        "同一 document_id 的 metadata 中同时存在 version=2026-05 与 version=2026-07；搜索旧条款专有短语仍命中 3 个 chunk，缓存键不包含知识库版本。",
        "旧版本向量未删除且缓存不感知版本，二者都可能返回旧条款。先暂停该文档增量发布，按 document_id 和旧 version 删除旧 chunk，写入并核对新版本数量，再让包含知识库版本的缓存键失效，最后用旧专有短语验证零命中。",
        [concept("双重原因", "旧版本向量未删除且缓存不感知版本", "缓存不感知版本"), concept("安全更新", "按 document_id 和旧 version 删除旧 chunk", "核对新版本数量"), concept("验证", "旧专有短语验证零命中", "旧专有短语")],
        forbidden=["只重启生成模型就会清除向量库旧数据"],
    ),
    sample(
        "rag_log_006", "rag", "log_analysis", "hard",
        "阅读日志，指出直接故障、可能影响范围和恢复前必须核对的事项。",
        "2026-07-10T09:14:31Z embed batch=17 output_dim=768\n2026-07-10T09:14:31Z vector_store collection=manuals expected_dim=1024\n2026-07-10T09:14:31Z ERROR upsert rejected: dimension mismatch",
        "直接故障是 embedding 输出 768 维而集合要求 1024 维，batch 17 写入失败。应确认该批次是否部分写入、集合中既有向量由哪个模型生成，并选择重建一致维度的集合或恢复匹配的 embedding 模型；不能通过补零伪造兼容。",
        [concept("维度不一致", "输出 768 维而集合要求 1024 维", "dimension mismatch"), concept("影响核对", "确认该批次是否部分写入", "既有向量由哪个模型生成"), concept("一致性恢复", "重建一致维度的集合", "恢复匹配的 embedding 模型")],
        forbidden=["把 768 维向量补零到 1024 维即可保证语义一致"],
    ),
    sample(
        "rag_log_007", "rag", "log_analysis", "medium",
        "根据延迟分解判断 rerank 是否是主要瓶颈，并提出保留质量监控的优化方案。",
        "p95_ms before: embed=42 search=31 generate=690 total=781\np95_ms after: embed=43 search=33 rerank=1280 generate=701 total=2075\nrerank candidates=80 final_context=4",
        "rerank 新增约 1280 ms，是总延迟上升的主要来源。可先减少候选数、只对歧义查询启用 rerank或采用更轻量模型，同时保留召回率、最终证据命中率和端到端 p95 监控，防止只降延迟却损害答案质量。",
        [concept("瓶颈判断", "rerank 新增约 1280 ms", "主要来源"), concept("优化", "减少候选数", "只对歧义查询启用 rerank"), concept("质量护栏", "保留召回率", "最终证据命中率和端到端 p95")],
        forbidden=["关闭 rerank 后无需再评估检索质量"],
    ),
    sample(
        "rag_config_008", "rag", "command_config_explanation", "easy",
        "解释下面检索配置各字段的职责，并指出调参时应保持的对照原则。",
        "retrieval:\n  candidate_k: 24\n  rerank_k: 6\n  context_k: 4\n  cache_key_fields: [query, tenant_id, kb_version]",
        "candidate_k 控制初检候选规模，rerank_k 控制进入精排的数量，context_k 控制最终送入生成的片段数；cache_key_fields 把查询、租户权限范围和知识库版本纳入缓存隔离。调参时一次只改一个变量，并同时比较延迟与证据召回。",
        [concept("候选与精排", "candidate_k 控制初检候选规模", "rerank_k 控制进入精排的数量"), concept("上下文", "context_k 控制最终送入生成的片段数", "最终送入生成"), concept("缓存隔离", "租户权限范围和知识库版本", "缓存隔离"), concept("对照原则", "一次只改一个变量", "同时比较延迟与证据召回")],
        forbidden=["cache key 只包含 query 也不会产生跨租户风险"],
    ),
    sample(
        "rag_abstain_009", "rag", "insufficient_information", "medium",
        "判断该回答错误是否由检索失败造成；若证据不足，说明结论边界和需要补充的数据。",
        "用户只反馈“答案不对”，未提供问题、检索片段、引用、最终提示词或模型输出。",
        "现有信息不足，无法直接判断是检索失败、上下文拼接错误还是生成偏离。需要补充原始问题、top-k 与 rerank 结果、最终进入提示词的片段、引用映射和模型原始输出，再按检索与生成两层定位。",
        [concept("拒绝武断", "现有信息不足", "无法直接判断"), concept("候选边界", "检索失败、上下文拼接错误还是生成偏离", "检索与生成"), concept("补充证据", "需要补充原始问题", "top-k 与 rerank 结果")],
        forbidden=["可以确定是 embedding 模型质量差"],
    ),
    sample(
        "rag_structured_010", "rag", "structured_output", "easy",
        "根据给定答案和引用，输出 JSON 审核结论；字段必须为 status、issues、next_checks。",
        "答案称“设备支持离线升级”并引用 [2]；片段 [2] 只说明“升级需连接管理平台”，未提离线方式。",
        json.dumps({"status": "unsupported", "issues": ["离线升级结论未被引用 [2] 支持"], "next_checks": ["检索包含离线升级条件的权威片段", "核对引用编号到 chunk_id 的映射"]}, ensure_ascii=False),
        [concept("不支持结论", '"status": "unsupported"', "unsupported"), concept("引用不支撑", "离线升级结论未被引用 [2] 支持", "未被引用"), concept("后续检查", "核对引用编号到 chunk_id 的映射", "检索包含离线升级条件")],
        forbidden=["引用 [2] 已明确证明支持离线升级"], format_type="json", min_items=2, required_fields=["status", "issues", "next_checks"],
    ),

    # Agent / LangGraph.
    sample(
        "agent_concept_001", "agent_langgraph", "concept_explanation", "easy",
        "说明何时应选择确定性工作流而不是开放式 Agent。", "",
        "当步骤固定、规则明确、风险高或需要强审计时，应优先使用确定性工作流，因为节点和转移可预测、易测试。只有任务需要根据未知工具结果动态决策时，开放式 Agent 才更合适，并仍需权限、停止条件和审计约束。",
        [concept("工作流场景", "步骤固定、规则明确、风险高", "强审计"), concept("可控性", "节点和转移可预测、易测试", "可预测"), concept("Agent 场景", "根据未知工具结果动态决策", "动态决策")],
        forbidden=["高风险删除操作最适合让模型自由规划"],
    ),
    sample(
        "agent_concept_002", "agent_langgraph", "concept_explanation", "medium",
        "解释 checkpoint 恢复为何不仅是“重新加载 state”，以及副作用工具需要什么保障。", "",
        "checkpoint 能恢复已保存 state，但外部工具的副作用可能已经发生，不能仅靠 state 判断是否重做。恢复时要核对 checkpoint 版本、已完成动作和外部系统状态；对写操作使用幂等键或事务记录，避免重复扣费、发布或写入。",
        [concept("状态与副作用差异", "外部工具的副作用可能已经发生", "不能仅靠 state"), concept("恢复核对", "核对 checkpoint 版本、已完成动作和外部系统状态", "外部系统状态"), concept("幂等保障", "使用幂等键或事务记录", "幂等键")],
        forbidden=["恢复 checkpoint 后可以无条件重放所有写工具"],
    ),
    sample(
        "agent_context_003", "agent_langgraph", "context_troubleshooting", "medium",
        "定位工具请求被拒绝的原因，并说明修复应放在模型侧还是执行侧。",
        "工具 schema 要求 {ticket_id: string, priority: enum[low,high]}；节点生成 {id: 812, priority: urgent}；执行器返回 validation_error。",
        "请求同时违反字段名、ticket_id 类型和 priority 枚举。模型侧可根据校验错误重新生成参数，但执行侧必须继续执行 schema 校验并拒绝非法请求；不能为了通过而放宽成任意字段。",
        [concept("字段错误", "违反字段名", "ticket_id 类型"), concept("枚举错误", "priority 枚举", "urgent"), concept("双层处理", "模型侧可根据校验错误重新生成", "执行侧必须继续执行 schema 校验")],
        forbidden=["执行器应自动把 urgent 当作 high 且无需记录"],
    ),
    sample(
        "agent_context_004", "agent_langgraph", "context_troubleshooting", "hard",
        "分析条件路由为何进入了错误节点，给出代码层修复和覆盖测试。",
        "state={tool_error: null, answer_ready: false, missing_param: true}\nroute(state): if not state.get('tool_error'): return 'execute_tool'; if state['missing_param']: return 'ask_user'",
        "第一条条件把 tool_error 为空误当成可以执行，导致 missing_param 分支永远到不了。应先判断 missing_param 并路由 ask_user，再分别处理明确的错误枚举和 answer_ready。为缺参、超时、完成和正常执行各写独立 state 单元测试。",
        [concept("短路根因", "第一条条件把 tool_error 为空误当成可以执行", "missing_param 分支永远到不了"), concept("修复顺序", "先判断 missing_param", "路由 ask_user"), concept("路由测试", "缺参、超时、完成和正常执行", "state 单元测试")],
        forbidden=["只修改提示词即可保证条件函数走对分支"],
    ),
    sample(
        "agent_context_005", "agent_langgraph", "context_troubleshooting", "medium",
        "分析重复调用写工具的风险，并设计不依赖模型自觉的止损方案。",
        "同一 run_id 连续三次调用 create_order，args 完全相同；第一次返回 201，但结果写入 state 前进程中断，恢复后再次执行。",
        "第一次可能已创建订单，恢复重放会造成重复副作用。应给业务请求生成稳定幂等键，由工具端返回既有结果；checkpoint 记录 action_id 与执行状态，恢复时先查询外部系统。图层再加相同工具参数检测和最大重试次数作为止损。",
        [concept("重复副作用", "可能已创建订单", "重复副作用"), concept("幂等", "稳定幂等键", "工具端返回既有结果"), concept("恢复核对", "恢复时先查询外部系统", "checkpoint 记录 action_id"), concept("止损", "相同工具参数检测和最大重试次数", "最大重试次数")],
        forbidden=["工具返回未写入 state 就证明外部操作没有发生"],
    ),
    sample(
        "agent_log_006", "agent_langgraph", "log_analysis", "hard",
        "根据恢复日志判断状态不一致点，并给出避免静默覆盖的方案。",
        "checkpoint schema_version=2 state={approved:true, amount:120}\ncurrent graph schema_version=3 expects={approval_status, amount, currency}\nWARN unknown field approved dropped\nroute -> request_approval",
        "旧 checkpoint 的 approved 在新 schema 中被静默丢弃，且 currency 缺失，导致已批准状态被路由为重新审批。应拒绝无迁移器的跨版本恢复，显式把 approved 映射到 approval_status，并为 currency 定义可审计的迁移或要求补充；迁移前后要做状态断言。",
        [concept("不一致点", "approved 在新 schema 中被静默丢弃", "currency 缺失"), concept("版本迁移", "拒绝无迁移器的跨版本恢复", "显式把 approved 映射"), concept("验证", "迁移前后要做状态断言", "状态断言")],
        forbidden=["忽略未知字段是所有 checkpoint 升级的安全默认值"],
    ),
    sample(
        "agent_log_007", "agent_langgraph", "log_analysis", "medium",
        "解释日志中的重试风暴，并给出兼顾恢复能力与上游保护的策略。",
        "tool=search timeout_ms=1000 attempts=5 backoff_ms=[0,0,0,0]\n20 concurrent runs failed within 1.2s\nupstream status=degraded p95=1800ms",
        "超时低于上游当前 p95，且五次零退避重试被 20 个并发 run 同时触发，形成重试风暴。应设置有限次数、指数退避与抖动，调整合理超时，增加并发上限或熔断；失败后走缓存或明确降级，而不是无限重试。",
        [concept("重试风暴", "五次零退避重试", "20 个并发 run"), concept("重试策略", "有限次数、指数退避与抖动", "合理超时"), concept("上游保护", "并发上限或熔断", "缓存或明确降级")],
        forbidden=["将重试次数继续提高一定能改善可用性"],
    ),
    sample(
        "agent_config_008", "agent_langgraph", "command_config_explanation", "easy",
        "解释该工具策略配置如何限制失败扩散，并指出 retry_on 不应包含的错误类型。",
        "policy:\n  timeout_ms: 2500\n  max_attempts: 3\n  backoff: exponential_jitter\n  retry_on: [timeout, unavailable]\n  fallback: cached_summary",
        "timeout_ms 限制单次等待，max_attempts 限制总尝试次数，exponential_jitter 避免并发同步重试，fallback 在上游暂时不可用时返回缓存摘要。参数校验失败、权限拒绝等确定性错误不应加入 retry_on。",
        [concept("时间与次数", "限制单次等待", "限制总尝试次数"), concept("退避", "避免并发同步重试", "exponential_jitter"), concept("降级", "返回缓存摘要", "fallback"), concept("不可重试错误", "参数校验失败、权限拒绝", "确定性错误")],
        forbidden=["permission_denied 应自动重试直到成功"],
    ),
    sample(
        "agent_abstain_009", "agent_langgraph", "insufficient_information", "medium",
        "判断 Agent 为何结束在错误节点；信息不足时列出最低限度的补充证据。",
        "只知道最终节点名为 failure_summary，没有初始 state、节点轨迹、条件路由结果或工具返回。",
        "证据不足，无法直接判断是路由条件、工具失败、重试耗尽还是恢复状态导致。需要补充初始 state、按时间排序的节点轨迹、每次路由判定值、工具状态与 retry_count，以及 checkpoint 版本。",
        [concept("拒绝武断", "证据不足", "无法直接判断"), concept("可能边界", "路由条件、工具失败、重试耗尽还是恢复状态", "路由条件"), concept("补充证据", "需要补充初始 state", "节点轨迹")],
        forbidden=["可以确认是条件边代码错误"],
    ),
    sample(
        "agent_structured_010", "agent_langgraph", "structured_output", "easy",
        "针对工具服务不可用，输出至少 4 项降级检查清单。每项用 Markdown 复选框。",
        "tool status=unavailable；已有只读缓存，缓存年龄 8 分钟；请求是查询任务，不包含写操作。",
        "- [ ] 停止继续调用不可用工具并记录 run_id\n- [ ] 核对缓存来源、权限范围和更新时间\n- [ ] 明确告知用户结果来自 8 分钟前的只读缓存\n- [ ] 禁止把缓存用于任何写操作确认\n- [ ] 服务恢复后用原查询做一致性复核",
        [concept("停止调用", "停止继续调用不可用工具", "记录 run_id"), concept("缓存校验", "核对缓存来源、权限范围和更新时间", "缓存来源"), concept("透明降级", "明确告知用户结果来自 8 分钟前", "只读缓存"), concept("写操作边界", "禁止把缓存用于任何写操作确认", "禁止把缓存用于")],
        forbidden=["缓存结果可以证明写操作已经成功"], format_type="checklist", min_items=4,
    ),

    # LoRA / SFT.
    sample(
        "lora_concept_001", "lora_sft", "concept_explanation", "easy",
        "解释为什么 train loss 下降不能单独证明领域微调有效。", "",
        "train loss 只说明模型更贴合训练目标，可能同时发生记忆训练样本或过拟合。有效性需要在未参与训练的固定测试集上，用相同提示词和生成参数比较 Base 与 Adapter，并结合技术正确性、格式遵循和退化样例。",
        [concept("loss 边界", "只说明模型更贴合训练目标", "不能单独证明"), concept("过拟合风险", "记忆训练样本或过拟合", "过拟合"), concept("公平评估", "未参与训练的固定测试集", "相同提示词和生成参数比较 Base 与 Adapter")],
        forbidden=["train loss 越低就必然比 Base 回答更好"],
    ),
    sample(
        "lora_concept_002", "lora_sft", "concept_explanation", "medium",
        "说明 Adapter 与 Base 兼容性需要核对哪些层面，以及“能加载”为什么仍不够。", "",
        "应核对基础模型架构、参数规模、具体 revision、目标模块名称、tokenizer 和 chat template。结构不兼容会直接加载失败；即使勉强能加载，revision 或模板不一致也可能让输出异常，所以还要做固定样本推理与结果校验。",
        [concept("结构兼容", "基础模型架构、参数规模、具体 revision", "目标模块名称"), concept("输入兼容", "tokenizer 和 chat template", "chat template"), concept("加载边界", "能加载", "固定样本推理与结果校验")],
        forbidden=["adapter_config.json 存在就能与任意同系列模型兼容"],
    ),
    sample(
        "lora_context_003", "lora_sft", "context_troubleshooting", "medium",
        "在显存预算有限且没有现成消融结果时，给出 target_modules 的渐进选择方案。",
        "Base 为含注意力与 MLP 投影的 decoder 模型；当前只够跑一组短实验，候选为 attention-only 或 attention+MLP。",
        "先从模型 named_modules 确认真实层名，再以 attention 投影作为较小基线并记录可训练参数、显存和固定测试集表现。资源允许时增加 MLP 投影做单变量对照；不能仅凭模块更多就断言更好，最终按收益、成本和过拟合情况选择。",
        [concept("确认层名", "从模型 named_modules 确认真实层名", "确认真实层名"), concept("渐进基线", "attention 投影作为较小基线", "记录可训练参数、显存"), concept("单变量对照", "增加 MLP 投影做单变量对照", "单变量对照"), concept("选择标准", "收益、成本和过拟合", "不能仅凭模块更多")],
        forbidden=["target_modules 越多效果一定越好"],
    ),
    sample(
        "lora_context_004", "lora_sft", "context_troubleshooting", "hard",
        "判断数据切分是否存在泄漏，说明为何普通随机拆分不够，并提出修复。",
        "训练题：“如何处理向量库旧版本残留？”；测试题：“知识库更新后旧 chunk 仍被召回怎么办？”两题来自同一原始故障单，答案步骤近乎一致。",
        "这是同一来源和主题簇的语义泄漏，即使文字不完全相同也会高估泛化。应按原始故障单或主题簇分组后再切分，把同组样本全部放在同一侧；重建测试集后做完全、归一化和近似度检查，并禁止测试集参与调参。",
        [concept("泄漏判断", "同一来源和主题簇的语义泄漏", "语义泄漏"), concept("随机拆分不足", "文字不完全相同也会高估泛化", "高估泛化"), concept("分组切分", "按原始故障单或主题簇分组", "同组样本全部放在同一侧"), concept("后续检查", "完全、归一化和近似度检查", "禁止测试集参与调参")],
        forbidden=["只要 instruction 不完全相同就不存在泄漏"],
    ),
    sample(
        "lora_context_005", "lora_sft", "context_troubleshooting", "medium",
        "解释为什么当前产物没有 eval loss，并说明怎样获得可解释的验证曲线。",
        "训练配置只有 dataset=engineering_train、do_train=true；trainer_state 中 should_evaluate=false，best_metric=null；目录中没有 eval_results.json。",
        "当前没有注册或启用 eval 数据集与评估策略，所以 Trainer 未执行验证，best_metric 也无从产生。要获得 eval loss，需要先准备独立验证集并注册，启用 do_eval 与明确的 evaluation strategy/间隔，同时记录数据哈希；这要求重新训练或至少重新执行带验证的训练流程。",
        [concept("直接原因", "没有注册或启用 eval 数据集与评估策略", "未执行验证"), concept("配置补齐", "启用 do_eval", "evaluation strategy"), concept("结果边界", "需要重新训练或至少重新执行带验证的训练流程", "记录数据哈希")],
        forbidden=["可以从 train_results.json 反推出真实 eval loss"],
    ),
    sample(
        "lora_log_006", "lora_sft", "log_analysis", "hard",
        "分析训练曲线并区分可以下的结论与还不能下的结论。",
        "epoch 1: train_loss=2.9 eval_loss=2.7\nepoch 2: train_loss=2.1 eval_loss=3.0\nepoch 3: train_loss=1.6 eval_loss=3.6\n固定人工样例中答案开始复述训练模板。",
        "train loss 持续下降而 eval loss 从第二轮开始上升，且出现模板复述，构成明显过拟合信号。可以考虑回退到较早 checkpoint、减少 epoch、加强数据多样性；但仍不能仅凭 loss 断言某个 checkpoint 在所有业务指标上最佳，需要固定测试与人工复核。",
        [concept("过拟合信号", "eval loss 从第二轮开始上升", "模板复述"), concept("缓解", "回退到较早 checkpoint", "减少 epoch"), concept("结论边界", "不能仅凭 loss 断言", "需要固定测试与人工复核")],
        forbidden=["epoch 3 的 train loss 最低所以一定是最佳模型"],
    ),
    sample(
        "lora_log_007", "lora_sft", "log_analysis", "medium",
        "根据两组试验日志提出下一轮最小诊断实验，避免同时改动多个变量。",
        "run A: r=8 alpha=16 lr=2e-4, loss oscillates, grad_norm spikes\nrun B: r=32 alpha=64 lr=4e-4, OOM at step 3\n两组还使用了不同数据版本。",
        "两组同时改变 rank、alpha、学习率和数据版本，不能归因。先固定同一数据哈希与 rank/alpha，只降低学习率复测波动；再在显存允许下单独改变 rank，并记录可训练参数、峰值显存、loss 与固定 eval。OOM 不能证明高 rank 的质量更差。",
        [concept("混杂变量", "同时改变 rank、alpha、学习率和数据版本", "不能归因"), concept("最小实验", "固定同一数据哈希与 rank/alpha", "只降低学习率"), concept("记录指标", "可训练参数、峰值显存、loss 与固定 eval", "峰值显存"), concept("OOM 边界", "OOM 不能证明高 rank 的质量更差", "不能证明")],
        forbidden=["run B OOM 证明 r=32 的回答质量更差"],
    ),
    sample(
        "lora_config_008", "lora_sft", "command_config_explanation", "easy",
        "解释配置中哪些字段控制 Adapter 容量、缩放和正则化，并指出公平对比时必须固定什么。",
        "lora_rank: 8\nlora_alpha: 16\nlora_dropout: 0.05\nlora_target: q_proj,k_proj,v_proj,o_proj\nlearning_rate: 2.0e-4",
        "lora_rank 控制低秩容量，lora_alpha 控制 LoRA 分支缩放，lora_dropout 提供正则化，lora_target 决定注入模块；learning_rate 控制更新步长。比较配置时应固定数据版本、Base revision、训练预算和评测协议，一次只改变目标变量。",
        [concept("容量", "lora_rank 控制低秩容量", "低秩容量"), concept("缩放与正则", "lora_alpha 控制 LoRA 分支缩放", "lora_dropout 提供正则化"), concept("注入与更新", "lora_target 决定注入模块", "learning_rate 控制更新步长"), concept("公平固定", "固定数据版本、Base revision、训练预算和评测协议", "一次只改变目标变量")],
        forbidden=["alpha 等于 rank 两倍就一定是最优配置"],
    ),
    sample(
        "lora_abstain_009", "lora_sft", "insufficient_information", "medium",
        "判断这次微调是否有效；如果不能判断，明确还需要哪些对照证据。",
        "唯一证据是一次 CLI 回答截图，问题来自训练主题；没有 Base 同题输出、测试集结果、生成参数或数据哈希。",
        "现有信息不足，无法直接判断微调有效，更不能证明优于 Base。需要补充独立固定测试集、Base 与 Adapter 的同题输出、完全一致的生成参数、数据与模型 revision 哈希，以及盲化人工评分或可解释规则结果。",
        [concept("拒绝结论", "现有信息不足", "无法直接判断微调有效"), concept("不预设提升", "不能证明优于 Base", "优于 Base"), concept("补充对照", "Base 与 Adapter 的同题输出", "完全一致的生成参数"), concept("版本证据", "数据与模型 revision 哈希", "盲化人工评分")],
        forbidden=["截图中的回答流畅足以证明 LoRA 优于 Base"],
    ),
    sample(
        "lora_structured_010", "lora_sft", "structured_output", "easy",
        "按固定字段输出实验对比记录：结论、可比性、主要风险、下一步。",
        "Base 使用 greedy，LoRA 使用 temperature=0.8；测试题相同，但未记录模型 revision。",
        "结论：当前不能比较优劣\n可比性：不满足，生成策略不同且模型 revision 缺失\n主要风险：随机性和版本差异混入模型效果\n下一步：固定 revision 与同一 greedy 参数后重新生成并盲评",
        [concept("结论", "结论：当前不能比较优劣", "不能比较优劣"), concept("可比性", "可比性：不满足", "生成策略不同"), concept("风险", "随机性和版本差异混入模型效果", "版本差异"), concept("下一步", "固定 revision 与同一 greedy 参数", "重新生成并盲评")],
        forbidden=["当前输出已经证明 LoRA 更好"], format_type="fixed_fields", min_items=4, required_fields=["结论", "可比性", "主要风险", "下一步"],
    ),

    # Python / Git / environment.
    sample(
        "pyenv_concept_001", "python_git_environment", "concept_explanation", "easy",
        "解释 python -m pip 相比直接执行 pip 为什么更利于环境排障。", "",
        "python -m pip 会明确使用当前 python 解释器对应的 pip，因此可把安装位置与运行解释器绑定。直接执行 pip 可能命中 PATH 中另一个环境。排障时还应同时打印 sys.executable 和 pip show 的 Location。",
        [concept("解释器绑定", "使用当前 python 解释器对应的 pip", "安装位置与运行解释器绑定"), concept("直接 pip 风险", "命中 PATH 中另一个环境", "另一个环境"), concept("核对方法", "打印 sys.executable", "pip show 的 Location")],
        forbidden=["所有 pip 命令总会安装到当前激活环境"],
    ),
    sample(
        "pyenv_concept_002", "python_git_environment", "concept_explanation", "medium",
        "说明为什么把文件加入 .gitignore 后它仍可能出现在提交中，并给出不改写历史的处理边界。", "",
        ".gitignore 只影响未跟踪文件，不会自动停止跟踪已经进入索引的文件。可在确认本地文件保留后将其从 Git 索引移除，再提交该变化；这只影响后续快照，既有提交中的大文件仍在历史里，清理历史是另一项高风险操作。",
        [concept("规则边界", ".gitignore 只影响未跟踪文件", "不会自动停止跟踪"), concept("索引处理", "从 Git 索引移除", "本地文件保留"), concept("历史边界", "既有提交中的大文件仍在历史里", "清理历史是另一项高风险操作")],
        forbidden=["加入 .gitignore 会自动删除历史中的大文件"],
    ),
    sample(
        "pyenv_context_003", "python_git_environment", "context_troubleshooting", "medium",
        "根据命令输出判断最先应修复的环境问题，并说明尚不能断言什么。",
        "> python -c " + '"import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"' + "\n2.12.0+cpu None False\n> nvidia-smi\nNVIDIA GPU detected, driver loaded",
        "当前解释器安装的是 CPU 构建的 PyTorch，这是 cuda 不可用的直接环境原因。应按项目兼容矩阵在该虚拟环境安装合适的 CUDA 构建并复查版本；但仅凭这些输出不能断言 CUDA Toolkit、驱动或硬件还有其他故障。",
        [concept("直接原因", "CPU 构建的 PyTorch", "2.12.0+cpu"), concept("修复", "在该虚拟环境安装合适的 CUDA 构建", "复查版本"), concept("结论边界", "不能断言 CUDA Toolkit、驱动或硬件还有其他故障", "不能断言")],
        forbidden=["nvidia-smi 可用就证明当前 PyTorch 必须支持 CUDA"],
    ),
    sample(
        "pyenv_context_004", "python_git_environment", "context_troubleshooting", "hard",
        "诊断新克隆后框架目录为空的问题，并给出可复现修复和验证命令。",
        "git ls-files --stage Framework 显示 mode 160000；仓库有 .gitmodules；新克隆中的 Framework 目录为空，git submodule status 前缀为 '-'。",
        "mode 160000 表明该目录是 submodule，前缀 '-' 表示尚未初始化。应运行 git submodule update --init --recursive，或重新 clone 时使用 --recurse-submodules；随后核对 submodule status 的 commit 与项目记录一致，并检查工作树干净。",
        [concept("诊断", "目录是 submodule", "尚未初始化"), concept("初始化命令", "git submodule update --init --recursive", "--recurse-submodules"), concept("验证", "核对 submodule status 的 commit", "工作树干净")],
        forbidden=["把空目录手工创建几个占位文件即可恢复框架源码"],
    ),
    sample(
        "pyenv_context_005", "python_git_environment", "context_troubleshooting", "medium",
        "分析 Windows 下文件找不到与中文乱码同时出现的原因，给出 pathlib 和编码修复。",
        "代码使用 path='data\new\测试.json'，日志显示实际字符串包含换行；读取时未指定 encoding，文件为 UTF-8。",
        "普通字符串中的反斜杠转义使 `\\n` 被解释为换行，且默认编码可能不等于 UTF-8。应使用 pathlib.Path('data') / 'new' / '测试.json' 组合路径，并以 encoding='utf-8' 读取；同时打印 repr(path) 与 Path.cwd() 验证真实路径。",
        [concept("转义原因", "反斜杠转义", "被解释为换行"), concept("路径修复", "pathlib.Path", "组合路径"), concept("编码修复", "encoding='utf-8'", "UTF-8"), concept("验证", "打印 repr(path) 与 Path.cwd()", "真实路径")],
        forbidden=["删除中文文件名是修复编码问题的唯一方法"],
    ),
    sample(
        "pyenv_log_006", "python_git_environment", "log_analysis", "hard",
        "从安装日志识别版本约束冲突，并给出最小、安全的复现策略。",
        "ERROR: package-a 3.0 requires Python >=3.12\nCurrent Python: 3.11.9\nproject lock: package-a==3.0\nNo matching distribution found",
        "锁定的 package-a 3.0 要求 Python 至少 3.12，而当前为 3.11.9，属于明确版本约束冲突。应在干净环境中选择升级项目 Python，或将依赖调整到支持 3.11 的已验证版本；每次只改一个约束并运行最小 import/测试，不能用忽略依赖强装。",
        [concept("冲突", "要求 Python 至少 3.12", "当前为 3.11.9"), concept("两条路径", "升级项目 Python", "支持 3.11 的已验证版本"), concept("验证", "干净环境", "最小 import/测试")],
        forbidden=["使用 --no-deps 强装即可消除 Python 版本不兼容"],
    ),
    sample(
        "pyenv_log_007", "python_git_environment", "log_analysis", "medium",
        "区分下载失败的错误类别，并给出不会泄露凭据的排查顺序。",
        "attempt 1: HTTPSConnectionPool ReadTimeout after 30s\nattempt 2: HTTP 403 repository access denied\ncache free space: 42 GB",
        "第一次是网络读取超时，第二次是权限拒绝，磁盘空间不是当前主要证据。应分别验证网络/代理和仓库访问权限，记录端点与状态码但不打印 token；确认权限后再做有限退避重试，不能把 403 当作普通超时无限重试。",
        [concept("分类", "网络读取超时", "权限拒绝"), concept("排查", "分别验证网络/代理和仓库访问权限", "端点与状态码"), concept("脱敏", "不打印 token", "有限退避重试")],
        forbidden=["403 只说明网络速度慢"],
    ),
    sample(
        "pyenv_config_008", "python_git_environment", "command_config_explanation", "easy",
        "解释这组命令如何确认安装和运行使用同一个虚拟环境。",
        "py -3.11 -m venv .venv\n.\\.venv\\Scripts\\Activate.ps1\npython -c " + '"import sys; print(sys.executable)"' + "\npython -m pip install -r requirements.txt\npython -m pip show torch",
        "第一条创建 Python 3.11 环境，第二条在 PowerShell 激活它；sys.executable 用于核对当前解释器。后两条通过同一个 python 调用 pip，并用 Location 验证包安装位置，因此能减少系统 pip 与虚拟环境混用。",
        [concept("创建与激活", "创建 Python 3.11 环境", "PowerShell 激活"), concept("解释器核对", "sys.executable", "当前解释器"), concept("同一 pip", "同一个 python 调用 pip", "Location 验证包安装位置")],
        forbidden=["激活提示符出现就无需再核对解释器路径"],
    ),
    sample(
        "pyenv_abstain_009", "python_git_environment", "insufficient_information", "medium",
        "判断 torch.cuda.is_available() 为 False 的唯一根因；若不能，说明需要收集什么。",
        "仅提供一行输出：False。没有 torch 版本、torch.version.cuda、解释器路径、驱动信息或安装命令。",
        "信息不足，无法直接判断唯一根因。需要补充 sys.executable、torch.__version__、torch.version.cuda、安装来源与命令、nvidia-smi/驱动状态以及当前虚拟环境的包位置，才能区分 CPU 构建、解释器混用、驱动或兼容性问题。",
        [concept("拒绝唯一归因", "信息不足", "无法直接判断唯一根因"), concept("环境证据", "sys.executable", "torch.version.cuda"), concept("系统证据", "nvidia-smi/驱动状态", "安装来源与命令")],
        forbidden=["可以确定显卡硬件已经损坏"],
    ),
    sample(
        "pyenv_structured_010", "python_git_environment", "structured_output", "easy",
        "把诊断结果输出为合法 JSON，字段为 diagnosis、evidence、actions。",
        "sys.executable 指向 <project>\\.venv；pip show demo 的 Location 指向系统 Python 目录；运行时报 ModuleNotFoundError: demo。",
        json.dumps({"diagnosis": "包安装到了错误解释器", "evidence": ["运行解释器是项目 .venv", "demo 的 Location 位于系统 Python"], "actions": ["使用当前 python -m pip 安装 demo", "再次核对 sys.executable 与 pip show Location"]}, ensure_ascii=False),
        [concept("诊断", '"diagnosis": "包安装到了错误解释器"', "安装到了错误解释器"), concept("证据", "demo 的 Location 位于系统 Python", "项目 .venv"), concept("动作", "使用当前 python -m pip 安装 demo", "核对 sys.executable")],
        forbidden=["删除项目虚拟环境即可自动把系统包迁入"], format_type="json", min_items=2, required_fields=["diagnosis", "evidence", "actions"],
    ),

    # 802.11b.
    sample(
        "wifi_concept_001", "wireless_80211b", "concept_explanation", "easy",
        "解释为何 BER 随 SNR 提升仍不改善通常提示固定实现错误，但不能仅凭曲线指定根因。", "",
        "在噪声主导且链路实现正确时，SNR 提高通常应改善 BER；曲线长期平坦说明可能存在与噪声无关的固定错误，如同步、比特顺序或噪声功率口径。但曲线本身不能区分这些原因，需要无噪声基线和中间级断言。",
        [concept("预期趋势", "SNR 提高通常应改善 BER", "改善 BER"), concept("固定错误信号", "与噪声无关的固定错误", "曲线长期平坦"), concept("结论边界", "曲线本身不能区分这些原因", "无噪声基线和中间级断言")],
        forbidden=["BER 平坦就能确定是频偏补偿模块故障"],
    ),
    sample(
        "wifi_concept_002", "wireless_80211b", "concept_explanation", "medium",
        "说明为什么只看到发射波形不能证明 802.11b 收发闭环通过。", "",
        "发射波形只能证明发射侧生成了某种信号，不能证明接收端完成包检测、同步、频偏补偿、解调解码和 CRC。闭环证据至少应包含接收端中间状态、已知比特对比、CRC 或 PER/BER 统计，并记录测试条件。",
        [concept("证据边界", "只能证明发射侧生成了某种信号", "不能证明接收端"), concept("接收链路", "包检测、同步、频偏补偿、解调解码和 CRC", "接收端中间状态"), concept("闭环指标", "已知比特对比", "CRC 或 PER/BER 统计")],
        forbidden=["发射 IQ 波形形状正常就等于接收链路闭环通过"],
    ),
    sample(
        "wifi_context_003", "wireless_80211b", "context_troubleshooting", "medium",
        "根据检测统计判断门限方向问题，并设计同时观察误检与漏检的验证。",
        "空信道 1000 次中触发 260 次；有包低 SNR 场景检测率 99%；提高门限后空信道触发降到 8 次，但有包检测率降到 71%。",
        "原门限偏低导致大量空信道误检，提高后又出现明显漏检，说明不能只优化单一指标。应在多档 SNR 和空信道条件下扫描候选门限，同时统计 false alarm 与 missed detection，并固定随机种子和包数比较。",
        [concept("原门限问题", "原门限偏低", "空信道误检"), concept("新风险", "出现明显漏检", "有包检测率降到 71%"), concept("联合验证", "同时统计 false alarm 与 missed detection", "多档 SNR"), concept("可复现", "固定随机种子和包数", "扫描候选门限")],
        forbidden=["门限越高检测性能一定越好"],
    ),
    sample(
        "wifi_context_004", "wireless_80211b", "context_troubleshooting", "hard",
        "分析 AGC 异常对后续链路的影响，并给出分阶段验证，不编造硬件寄存器值。",
        "前导阶段 ADC 样本有 34% 达到满量程；AGC gain 在包头结束后才稳定；同步峰偶发下降，CRC 失败率升高。",
        "大量满量程样本说明削顶，且 AGC 收敛晚于包头，会污染同步与后续解调，因此与同步峰下降和 CRC 失败一致。应先在固定输入幅度下记录增益轨迹、饱和比例和相关峰，再调整 AGC 目标或收敛策略，并比较修复前后的同步成功率与 CRC。",
        [concept("AGC 异常", "大量满量程样本说明削顶", "AGC 收敛晚于包头"), concept("链路影响", "污染同步与后续解调", "同步峰下降和 CRC 失败"), concept("分阶段验证", "记录增益轨迹、饱和比例和相关峰", "比较修复前后的同步成功率与 CRC")],
        forbidden=["仅凭现象可以确定某个具体芯片寄存器应设置为固定数值"],
    ),
    sample(
        "wifi_context_005", "wireless_80211b", "context_troubleshooting", "medium",
        "判断频偏补偿是否充分，并给出把同步、频偏和解调分开的实验。",
        "仿真注入固定频偏；估计值方向正确但仅补偿约一半，补偿后星座仍随时间旋转，高 SNR 下 BER 仍高。",
        "残余相位持续旋转表明频偏补偿不足，估计幅度或单位换算应重点核对。先在无噪声下比较注入、估计和补偿后的残余频偏，再固定真实帧起点排除同步影响，最后检查解调 BER；不要同时改同步和频偏算法。",
        [concept("判断", "频偏补偿不足", "残余相位持续旋转"), concept("核对", "估计幅度或单位换算", "注入、估计和补偿后的残余频偏"), concept("隔离实验", "固定真实帧起点排除同步影响", "不要同时改同步和频偏算法")],
        forbidden=["提高发射功率必然能消除残余频偏"],
    ),
    sample(
        "wifi_log_006", "wireless_80211b", "log_analysis", "hard",
        "根据单包日志找出最早异常层，并说明 CRC 失败为何可能只是下游结果。",
        "packet=41 detected=true\nexpected_start=1200 estimated_start=1276\ncfo_residual=small\nheader_decode=invalid\npayload_crc=fail",
        "最早可见异常是帧起点估计偏离 expected_start，header 随后无效，CRC 失败可能只是错误同步的下游结果。应先复核相关峰和起点定义，在固定正确起点下重跑 header 与 payload；只有同步正常后再定位解码或 CRC 范围。",
        [concept("最早异常", "帧起点估计偏离 expected_start", "最早可见异常"), concept("因果边界", "CRC 失败可能只是错误同步的下游结果", "下游结果"), concept("隔离验证", "固定正确起点下重跑 header 与 payload", "先复核相关峰和起点定义")],
        forbidden=["CRC 失败已经证明 CRC 多项式实现错误"],
    ),
    sample(
        "wifi_config_007", "wireless_80211b", "command_config_explanation", "medium",
        "解释该仿真实验配置如何支持可复现 BER 趋势判断，并指出缺少的报告信息。",
        "experiment:\n  snr_db: [0, 4, 8, 12]\n  packets_per_point: 500\n  seed: 202607\n  channel: awgn\n  save_failed_packets: true",
        "snr_db 定义扫描点，packets_per_point 控制每点统计量，seed 支持复跑，AWGN 提供基础信道，保存失败包便于分层复盘。报告还应记录速率模式、包长、实际测得 SNR、同步成功率以及 BER/PER 的统计口径。",
        [concept("扫描与统计", "snr_db 定义扫描点", "packets_per_point 控制每点统计量"), concept("复现", "seed 支持复跑", "保存失败包"), concept("缺失信息", "速率模式、包长、实际测得 SNR", "同步成功率"), concept("指标口径", "BER/PER 的统计口径", "BER/PER")],
        forbidden=["固定 seed 后任何平台都保证逐比特完全一致"],
    ),
    sample(
        "wifi_config_008", "wireless_80211b", "command_config_explanation", "easy",
        "解释接收链路调试开关为什么应逐级启用，以及如何避免把后级错误误判为前级问题。",
        "receiver_debug:\n  use_known_frame_start: true\n  use_injected_cfo: true\n  enable_descrambler: false\n  check_crc: false",
        "已知帧起点用于暂时绕过同步估计，已知注入频偏用于验证补偿链路；关闭解扰和 CRC 可先聚焦前级样本与符号判决。前级通过后应逐项恢复真实估计、解扰和 CRC，每一步保存输入输出断言，定位第一处偏差。",
        [concept("隔离同步", "已知帧起点用于暂时绕过同步估计", "绕过同步估计"), concept("隔离频偏", "已知注入频偏用于验证补偿链路", "验证补偿链路"), concept("逐级恢复", "逐项恢复真实估计、解扰和 CRC", "定位第一处偏差")],
        forbidden=["关闭 CRC 后得到的结果足以证明完整接收机通过"],
    ),
    sample(
        "wifi_abstain_009", "wireless_80211b", "insufficient_information", "medium",
        "判断收发系统是否已经完整通过闭环；证据不足时说明需要哪些接收端结果。",
        "只提供发射端时域波形截图和“波形看起来正常”的描述，没有接收 IQ、同步、解调或 CRC 记录。",
        "证据不足，无法直接判断收发闭环已经通过。需要补充接收 IQ、包检测与同步位置、频偏补偿前后结果、已知比特对比、CRC 以及多包 BER/PER，并记录 SNR、包长和信道条件。",
        [concept("拒绝闭环结论", "证据不足", "无法直接判断收发闭环"), concept("接收证据", "接收 IQ、包检测与同步位置", "频偏补偿前后结果"), concept("结果指标", "已知比特对比、CRC", "多包 BER/PER"), concept("条件", "SNR、包长和信道条件", "信道条件")],
        forbidden=["发射波形正常已经证明接收 CRC 会通过"],
    ),
    sample(
        "wifi_structured_010", "wireless_80211b", "structured_output", "easy",
        "按编号步骤给出 CRC 失败的分层排查顺序，至少 5 步。",
        "现象：包检测成功，但 CRC 失败；尚未确认 header、字节序和解扰结果。",
        "1. 核对帧起点和 header 解调是否正确。\n2. 在无噪声或已知起点条件下对比 payload 判决比特。\n3. 验证差分解码与解扰的输入输出。\n4. 核对字段长度、比特顺序和字节序。\n5. 核对 CRC 覆盖范围及输入序列。\n6. 修复后用多包 BER/PER 与 CRC 通过率回归。",
        [concept("同步和头部", "核对帧起点和 header 解调", "帧起点"), concept("判决与解扰", "对比 payload 判决比特", "差分解码与解扰"), concept("字段布局", "字段长度、比特顺序和字节序", "字节序"), concept("CRC 范围", "CRC 覆盖范围及输入序列", "覆盖范围"), concept("回归", "多包 BER/PER 与 CRC 通过率回归", "CRC 通过率")],
        forbidden=["直接修改 CRC 算法而无需检查上游比特"], format_type="steps", min_items=5,
    ),

    # General engineering.
    sample(
        "general_concept_001", "general_engineering", "concept_explanation", "easy",
        "解释最小复现与“删到代码最少”之间的区别。", "",
        "最小复现的目标是保留能稳定触发问题的最少条件，不是单纯追求代码行数最少。它还必须记录输入、配置、版本和预期/实际结果，使他人能重复观察；若删掉关键并发或时序条件，样例虽短却不再有效。",
        [concept("目标", "保留能稳定触发问题的最少条件", "稳定触发问题"), concept("可复现信息", "输入、配置、版本和预期/实际结果", "他人能重复观察"), concept("错误简化", "删掉关键并发或时序条件", "不再有效")],
        forbidden=["代码行数最少的样例一定是有效最小复现"],
    ),
    sample(
        "general_concept_002", "general_engineering", "concept_explanation", "medium",
        "说明工程结论中“事实、推断、未知”三层应如何区分。", "",
        "事实是日志、指标或可重复实验直接观察到的内容；推断是由事实支持但仍可能被新证据推翻的解释；未知是当前证据未覆盖的部分。报告应给每个结论附证据并标明置信边界，避免把相关性写成已确认根因。",
        [concept("事实", "直接观察到的内容", "日志、指标或可重复实验"), concept("推断", "仍可能被新证据推翻的解释", "由事实支持"), concept("未知", "当前证据未覆盖的部分", "未知"), concept("表达边界", "标明置信边界", "避免把相关性写成已确认根因")],
        forbidden=["只要现象相关就可以写成已确认根因"],
    ),
    sample(
        "general_context_003", "general_engineering", "context_troubleshooting", "medium",
        "定位开发环境正常、部署环境失败的最小配置差异，并设计验证。",
        "开发环境 feature_x=true、timeout_ms=5000；部署环境 feature_x=false、timeout_ms=800；代码 commit 与输入数据哈希相同，失败均为 1 秒内超时。",
        "代码和数据已对齐，部署 timeout_ms=800 与快速超时直接相关，feature_x 也需独立排除。先在隔离环境只把 timeout 调到 5000 复测，再恢复并只切换 feature_x；记录最终生效配置而非只看配置文件。",
        [concept("差异定位", "timeout_ms=800 与快速超时直接相关", "feature_x 也需独立排除"), concept("单变量验证", "只把 timeout 调到 5000", "只切换 feature_x"), concept("生效配置", "记录最终生效配置", "而非只看配置文件")],
        forbidden=["可以一次同时修改两个配置并据此确认唯一根因"],
    ),
    sample(
        "general_context_004", "general_engineering", "context_troubleshooting", "hard",
        "为一次 bug 修复设计回归范围，既覆盖原故障又检查相邻风险。",
        "原故障：空列表触发索引异常；修复改为遇到空列表直接返回。该函数还负责写审计状态，调用方依赖 success/empty/error 三种结果。",
        "回归应包含原空列表复现、正常单项和多项输入、非法输入，以及 success/empty/error 三种返回契约。还要断言空列表路径是否按需求写审计状态，检查调用方不会把 empty 当 success；最后在固定版本和数据下跑相邻集成流程。",
        [concept("原故障", "原空列表复现", "空列表"), concept("边界覆盖", "正常单项和多项输入、非法输入", "success/empty/error"), concept("副作用", "空列表路径是否按需求写审计状态", "调用方不会把 empty 当 success"), concept("集成回归", "固定版本和数据下跑相邻集成流程", "相邻集成流程")],
        forbidden=["只验证异常不再抛出就足以证明修复完整"],
    ),
    sample(
        "general_context_005", "general_engineering", "context_troubleshooting", "medium",
        "分析共享计数偶发少记的并发原因，并提出可验证修复。",
        "8 个线程各执行 1000 次 count = count + 1；期望 8000，结果在 7420～7990 间波动；单线程稳定为 1000。",
        "读改写不是原子操作，多线程更新发生竞争并丢失增量，波动与单线程正常都支持竞态判断。应使用锁、原子计数器或每线程局部汇总后归并；用高并发重复测试和线程调度扰动验证结果始终为 8000。",
        [concept("竞态", "多线程更新发生竞争并丢失增量", "读改写不是原子操作"), concept("修复", "使用锁、原子计数器或每线程局部汇总", "局部汇总后归并"), concept("验证", "高并发重复测试和线程调度扰动", "始终为 8000")],
        forbidden=["给每个线程增加随机 sleep 就能从根本上消除竞态"],
    ),
    sample(
        "general_log_006", "general_engineering", "log_analysis", "hard",
        "从日志识别超时与重试如何放大故障，并给出监控指标。",
        "request_id=a upstream_timeout=2s retry=1 elapsed=2.1s\nrequest_id=a upstream_timeout=2s retry=2 elapsed=4.3s\nrequest_id=a upstream_timeout=2s retry=3 elapsed=6.5s\nqueue_depth: 12 -> 940",
        "同一请求串行重试把占用时间扩大到 6.5 秒，大量请求因此堆积，queue_depth 激增形成放大效应。应限制总时间预算和重试次数，采用退避、熔断或降级；监控上游 p95/p99、重试率、队列深度、总请求耗时和降级率。",
        [concept("放大机制", "串行重试把占用时间扩大到 6.5 秒", "queue_depth 激增"), concept("保护", "限制总时间预算和重试次数", "退避、熔断或降级"), concept("指标", "上游 p95/p99、重试率、队列深度", "总请求耗时和降级率")],
        forbidden=["提高每个请求的无限重试次数会降低队列深度"],
    ),
    sample(
        "general_config_007", "general_engineering", "command_config_explanation", "medium",
        "解释日志配置如何支持分层排障，并指出敏感字段处理要求。",
        "logging:\n  format: json\n  fields: [timestamp, level, request_id, module, event, duration_ms]\n  redact: [authorization, api_token]\n  sample_debug: 0.1",
        "JSON 格式便于机器过滤，request_id 串联一次请求，module/event 定位层级，duration_ms 支持延迟分析；sample_debug 控制高频调试量。authorization 和 api_token 必须在写日志前脱敏，不能只依赖后续访问控制。",
        [concept("结构化", "JSON 格式便于机器过滤", "request_id 串联一次请求"), concept("分层与耗时", "module/event 定位层级", "duration_ms 支持延迟分析"), concept("采样", "sample_debug 控制高频调试量", "高频调试量"), concept("脱敏", "在写日志前脱敏", "authorization 和 api_token")],
        forbidden=["内部日志可以明文记录 api_token 只要不展示给用户"],
    ),
    sample(
        "general_config_008", "general_engineering", "command_config_explanation", "easy",
        "解释数据 manifest 为什么能减少版本错配，并指出运行结果至少应关联哪些哈希。",
        "manifest:\n  dataset_version: v7\n  source_sha256: ...\n  schema_version: 3\n  split_seed: 42\n  created_at: ...",
        "manifest 把数据版本、源文件哈希、schema、切分种子和时间绑定在一起，使同名文件变化可被发现。每次运行至少应关联训练/测试数据哈希、代码 commit、配置哈希和模型 revision，才能比较结果并追溯差异。",
        [concept("版本绑定", "数据版本、源文件哈希、schema、切分种子和时间", "同名文件变化可被发现"), concept("运行关联", "训练/测试数据哈希", "代码 commit"), concept("模型配置", "配置哈希和模型 revision", "模型 revision")],
        forbidden=["只记录文件名就足以证明两次运行使用同一数据"],
    ),
    sample(
        "general_abstain_009", "general_engineering", "insufficient_information", "medium",
        "判断偶发失败的根因并给出修复；若信息不足，先界定结论并列出采集项。",
        "现有描述只有“线上偶尔失败，本地没复现”，没有时间、请求 ID、版本、输入、日志或依赖状态。",
        "现有信息不足，无法直接判断根因或给出针对性修复。需要补充失败时间窗口、request_id、输入摘要、部署版本与配置、异常堆栈、资源指标、上游依赖状态和复现频率，再评估并发、超时、数据或环境差异假设。",
        [concept("拒绝武断", "现有信息不足", "无法直接判断根因"), concept("采集项", "失败时间窗口、request_id、输入摘要", "部署版本与配置"), concept("候选假设", "并发、超时、数据或环境差异", "上游依赖状态")],
        forbidden=["可以确定是线上服务器性能不足"],
    ),
    sample(
        "general_structured_010", "general_engineering", "structured_output", "easy",
        "输出事故初筛检查清单，至少 5 项，并按“证据—动作”表达。",
        "服务刚发布后错误率上升；尚未决定回滚，监控显示部分请求成功。",
        "- [ ] 证据：确认错误率开始时间；动作：与发布完成时间对齐\n- [ ] 证据：按版本和实例分组；动作：判断是否只影响新版本\n- [ ] 证据：保存首个异常堆栈与 request_id；动作：定位第一处失败\n- [ ] 证据：比较发布前后配置和依赖；动作：列出唯一差异\n- [ ] 证据：核对回滚健康检查；动作：准备可验证回滚方案\n- [ ] 证据：保留成功请求样本；动作：识别触发条件而非假定全量故障",
        [concept("时间对齐", "与发布完成时间对齐", "错误率开始时间"), concept("影响范围", "按版本和实例分组", "是否只影响新版本"), concept("首错", "首个异常堆栈与 request_id", "第一处失败"), concept("配置差异", "比较发布前后配置和依赖", "唯一差异"), concept("回滚验证", "准备可验证回滚方案", "回滚健康检查")],
        forbidden=["无需验证即可立即删除新版本全部数据"], format_type="checklist", min_items=5,
    ),
]


def write_manual_review(path: Path, records: list[dict[str, Any]], train_file: Path) -> None:
    train = load_json_array(train_file)
    _, similarities, _, _ = compare_with_train(train, records)
    similarity_by_id = {row["test_id"]: row for row in similarities}
    lines = [
        "# V2 测试集人工审核表",
        "",
        "> 所有技术正确性、rubric 合理性与批准状态均初始化为“未审核”。自动相似度仅作筛查，不代替人工判断。",
        "",
        "| id | domain | task_type | difficulty | instruction 摘要 | 高相似训练题 | reference_answer 技术正确 | rubric 合理 | 是否批准 | 审核备注 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for record in records:
        row = similarity_by_id[record["id"]]
        high = "是（{:.3f}）".format(row["similarity"]) if row["similarity"] >= 0.70 else "否"
        summary = record["instruction"].replace("|", "\\|")
        if len(summary) > 42:
            summary = summary[:41] + "…"
        lines.append(
            f"| `{record['id']}` | `{record['domain']}` | `{record['task_type']}` | `{record['difficulty']}` | "
            f"{summary} | {high} | 未审核 | 未审核 | 未审核 |  |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/evaluation/engineering_test_v2.json"))
    parser.add_argument("--manual-review", type=Path, default=Path("docs/eval_v2_manual_review.md"))
    parser.add_argument("--train-file", type=Path, default=Path("data/engineering_train.json"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    existing = [path for path in (args.output, args.manual_review) if path.exists()]
    if existing and not args.force:
        print("拒绝覆盖既有文件：" + ", ".join(str(path) for path in existing))
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(SAMPLES, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_manual_review(args.manual_review, SAMPLES, args.train_file)
    print(f"生成 V2 测试集：{args.output} ({len(SAMPLES)} 条)")
    print(f"生成人工审核表：{args.manual_review}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
