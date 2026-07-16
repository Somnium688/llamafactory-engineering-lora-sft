# V2.1 新版训练数据设计规范

## 1. 状态与硬边界

本文件只定义数据方案，不授权生成、改写、训练或推理。计划数据集名称为 `engineering_train_v2_1`，目标 800 条，允许验收区间 700～900 条。它必须写入新文件并使用新版本号；`data/engineering_train.json` 作为 V1 基线输入保持 SHA-256 `b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d` 不变。

开始生成任何训练样本前，必须先完成人工技术复核、泄漏复核和 Holdout V3 正式冻结。`engineering_eval_holdout_v3_draft.json` 的 `draft_for_review` 不等于正式冻结；冻结后应生成独立文件、manifest、SHA-256 和审批记录。V2 Coverage/Holdout 与 V3 的 instruction、input、reference_answer、rubric、裁判 rationale、Bad Case 文本均不得作为训练输入或改写种子。

## 2. 数据类别与目标数量

目标总数为 800；在不低于 700、不高于 900 的前提下，可在质量门禁后按比例缩放，但不得为凑数量降低门禁。

| 类别 | 目标数 | 核心能力 |
| --- | ---: | --- |
| 多因素证据与结论边界 | 180 | 区分已证实事实、候选原因、冲突证据与未知项 |
| 日志、配置、状态与实验数据分析 | 180 | 从可核对字段定位组件边界，不用泛化排障清单代替证据 |
| 最小验证与受控实验 | 130 | 固定条件、单变量切换、明确观测量与停止条件 |
| 信息不足、拒答与升级 | 90 | 拒绝唯一归因、列出最少补证、避免副作用重放 |
| 结构化输出 | 90 | JSON、固定字段、步骤与 checklist；内容分和格式分独立 |
| 核心概念与命令/配置解释 | 80 | 准确解释适用边界、参数相互作用和验证命令 |
| 简洁综合与长度校准 | 50 | 在完整覆盖证据链的同时避免模板化长答或过短漏项 |
| **合计** | **800** | 允许一条记录有多个能力标签，但只归入一个主类别计数 |

领域目标为 rag、agent_langgraph、lora_sft、python_git_environment、wireless_80211b、general_engineering 各 120 条，另设 80 条跨领域工程方法样本。每个领域均须含日志/配置、信息不足、结构化输出和最小实验，不得让某一任务类型只出现在单一领域。

## 3. 来源与可追溯性

允许来源：公开且许可兼容的官方技术文档、标准摘要和工具文档；自建的最小可复现实验及其脱敏日志；经人工设计的虚构工程场景；项目自身非评测用途的通用工程知识清单。每条记录必须保存 `source_type`、`source_locator` 或 `synthetic_design_note`、许可/使用依据、`scenario_family_id`、作者、技术复核者和生成日期。

禁止来源：V2/V3 题面、reference、rubric、冻结模型输出、裁判 rationale、Bad Case CSV 的具体证据链，以及对这些文本进行换词、数字替换、组件改名或顺序调整所得的题目。V2 Bad Case 只能在汇总层面说明“需要增强证据边界、格式遵循等能力”，不能提供具体题目或答案作为生成上下文。

## 4. 泄漏防护

1. 在生成器或作者可见的数据包中排除 V2/V3 正文，只提供抽象能力分类和本规范。
2. 每条候选对训练集内部、V2 Coverage、V2 Holdout、冻结 V3 做 exact、归一化和字符/词语义近重复检查；高相似候选直接拒绝，中等相似候选必须人工说明“共享概念但解决路径不同”。
3. 建立不可变 `evaluation_hash_registry`，生成开始前记录 V2/V3 文件 SHA-256；数据门禁再次核对哈希，任何变化都停止流程。
4. 保存 `provenance` 与 `scenario_family_id`；发现题面、证据数字、故障链或 reference 结论与评测样本同构时，整族删除，不能只换词返工。
5. 复核者只按泄漏报告确认，不把评测 reference 复制进训练答案修补技术错误。

## 5. 上下文、日志与组合故障

至少 55% 的记录具有非空 input；至少 30% 包含日志、配置、指标表、实验分桶或状态转移。日志样本必须包含足够的时间、版本、请求/事件身份或观测口径，并混入一至两个真实但非决定性的信号，防止模型只抓单个关键词。

至少 35% 是多因素组合故障，例如版本与缓存策略同时变化、配置源与实例流量权重冲突、环境入口与二进制 ABI 不一致、射频速率与测试参考面共同影响指标。reference 必须明确区分：直接证据、推断、尚未区分的候选原因、最小验证和结论边界。不得把所有因素都写成根因，也不得制造只有作者才能猜到的隐藏事实。

## 6. 拒答与结构化任务

信息不足类目标约 90 条。它们不能只回答“无法判断”，还须说明缺失证据为何关键、列出最少补充字段、给出补证前的安全动作。涉及外部副作用的场景默认禁止盲目重放。

结构化任务目标约 90 条，格式在 JSON、fixed_fields、steps、checklist 间分布。每条 rubric 使用现有 schema，`score_components.technical_content` 与 `format_compliance` 分开记录。JSON reference 必须可解析且包含 required_fields；格式满足不能覆盖事实错误，技术正确也不能免除明确格式要求。

## 7. 限制模板化长回答

- reference 优先采用“结论—证据—最小验证—边界”所需的最短完整表达，不固定要求四段标题。
- 同一 `scenario_family_id` 内至少使用两种自然组织方式；禁用每条都以相同套话开头的批量模板。
- 对 reference 记录字符数和估算 token 分布，人工复核最长 10% 与最短 10%；过长必须证明每段都对应 rubric，过短必须覆盖全部原子概念。
- 训练样本不奖励复述题面、泛化 checklist、无观测指标的“大而全”建议或重复结论。
- 结构化任务只输出要求格式；自由文本允许简短但必须保留关键条件和结论边界。

## 8. Train/validation 划分

先创建完整候选池和 `scenario_family_id`，完成去重与质量门禁后再一次性划分。目标为约 90% train、10% validation；800 条时参考 720/80。划分必须按 `scenario_family_id` 分组，同一故障原型的改写、正反例、不同难度和不同格式不得跨 train/validation。必要时使用领域×主类别分层的 group split，并冻结 `training_data_split_manifest.json`，记录每条 ID、family、split、seed=42、数据 SHA-256 和脚本版本。

E1 与 E2 必须读取完全相同的行和同一 split manifest。validation 不参与参数更新、训练样本选择或事后答案修补；Holdout V2/V3 均不属于 training validation。

## 9. 数据质量门禁

候选进入最终数据前必须全部通过：

1. JSON/schema、字段类型、ID 唯一性、reference 非空和格式解析检查；
2. reference 覆盖每个 required concept，且不含 forbidden claim；required concept 保持原子化；
3. 内部 exact/归一化重复为 0，同 family 的高度近重复合并或删除；
4. 与 V2/V3 高泄漏为 0，中风险逐条人工批准并记录原因；
5. 每条至少一名领域复核者检查技术事实、最小实验是否真为受控实验、结论是否超过证据；高风险外部副作用题需第二复核者；
6. 自动命令、配置和 JSON 片段通过静态解析或沙箱级非破坏验证；不可执行的示例必须明确标为伪代码；
7. 领域、类别、难度、上下文、拒答和结构化配额均满足；
8. family 级 split 无交叉，E1/E2 split manifest 与数据 hash 一致；
9. 随机抽检至少 10%，其中日志/配置、拒答、结构化和每个领域均有覆盖；发现系统性错误时回查整族而非只修抽中项；
10. 在数据冻结 manifest 签署前禁止开始训练。

## 10. 训练期与评测接口

训练配置必须启用独立 validation，按固定频率记录 train loss 和 eval loss，保存 best checkpoint。默认选择规则为最小 eval loss，`early_stopping_patience=3` 次评估、`min_delta=0.001`；若资源约束要求不用 early stopping，必须在训练前把固定 epoch 与 checkpoint 选择规则写入实验注册表，不能看结果后修改。

E1/E2 使用同一数据划分、seed、template、LoRA rank/alpha/dropout/target modules、checkpoint 规则和评测生成协议。Base 与 LoRA 用同一 prompt、样本顺序、生成配置和盲评映射进行公平比较。V2 只作历史基准，不参与调参或训练数据修补；正式冻结的 V3 是新版主要泛化测试，且只能在模型和 checkpoint 选择完成后开启。

## 11. 阶段退出条件

本阶段的退出条件仅是：方案、实验注册表、baseline 归档和 V3 draft/验证报告齐备。它不包括生成 700～900 条训练数据，也不包括创建 E1/E2 权重。下一阶段开始前还需 V3 独立人工复核、正式 freeze manifest、V2/V3 哈希锁和数据生成授权。
