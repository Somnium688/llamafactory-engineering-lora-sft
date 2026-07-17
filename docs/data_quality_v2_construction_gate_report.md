# Data Quality V2 构造门禁报告

## 当前数据审计结论

- 原始训练数据 285 条；审计动作由脚本复算为 KEEP 220、REWRITE 40、DROP 25。
- `sample_id` 为 285 个唯一连续值 `TRAIN-0001`～`TRAIN-0285`，可确定性映射到 1-based `source_index`；但现有审计 CSV **没有 `source_index` 列**（检查结果：false）。
- 现有审计 CSV **没有结构化 `reason_code` / `reason_summary` 列**（检查结果：false），只有 `quality_issues` 与 `action_reason`。本轮复核包保留原分类，并派生 reason code 供人工确认。
- 55 个 Blueprint ID 唯一且连续；四个复核包和本报告均由 `scripts/build_data_quality_v2_gate_packs.py` 重复生成，未靠手工改数量凑目标。
- `DATASET_CARD.md` 的叙述性汇总目前仍是手工文本；本脚本只把审计 CSV 和 55 行 Blueprint 表作为统计事实源重新计算，不把卡片中的手填数字当作权威输入。

## 40 条 REWRITE 主要问题分布

reason code 允许一条多标签，合计不等于 40：EMPTY_INPUT 36、TEMPLATE_GENERIC 16、INSUFFICIENT_BACKGROUND 16、FACT_OR_EVIDENCE_BOUNDARY 11、MISSING_VERIFICATION 8、DEFINITION_ONLY 5、THIN_CONTEXT 3、FACT_OR_VERSION_BOUNDARY 3、SIDE_EFFECT_BOUNDARY_MISSING 2、DESTRUCTIVE_COMMAND_RISK 2、OUTPUT_TOO_SHORT 1、EVIDENCE_BOUNDARY_WEAK 1、SOURCE_POLICY_UNSUPPORTED 1、VERSION_DEPENDENT_ADVICE 1、REPOSITORY_FACT_MISMATCH 1、TRUST_BOUNDARY_WEAK 1。其中高技术风险 4 条（TRAIN-0152、0178、0181、0183），涉及仓库事实不一致、历史改写/危险命令或可信来源边界。所有 `reviewer_decision` 留空，尚未完成正式人工技术复核。

## 25 条 DROP 原因分布

- 近重复：16 条。
- 工程增量不足：9 条。
- 疑似误杀 3 条：TRAIN-0092（隐藏节点概念仍有无线工程价值）、TRAIN-0099（数据 output 质量门禁主题可考虑改写）、TRAIN-0189（Windows 路径场景仍有环境排障价值）。它们只标记 `manual_review_required`，未自动改成 KEEP/REWRITE。
- 每个重复 DROP 均记录代表样本；最终删除仍需人工确认。

## KEEP 抽查结果

- 固定随机种子 `20260716`，六领域各 4 条，共 24 条。
- 发现问题 7 条：3 条 VS Code/cwd/launch 样本疑似被系统性错分到“通用工程”；3 条存在内容或证据边界风险（TRAIN-0039、0149、0254）；1 条存在代理环境变量生效时机表述含混（TRAIN-0180）。
- 结论：抽查发现了可能的系统性领域分类错误，因此当前不能认定 KEEP 静态分类门禁通过；本轮未批量更改 220 条 KEEP。

## 55 条 Blueprint 证据门禁

- ready：16；blocked：39。
- 分领域 ready/total：RAG 3/9、Agent/LangGraph 1/9、LoRA/SFT 7/12、Python/Git/环境 2/10、802.11b 0/7、通用工程 3/8。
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
| `data/engineering_train.json` | `b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d` | PASS |
| `data/evaluation/engineering_eval_holdout_v3.json` | `dc6ff075a7af595bf507fd5ae22f7e4ffe46376c3a2e1c1766b2f11723886435` | PASS |
| `data/evaluation/engineering_eval_holdout_v3_manifest.json` | `9d268692ff40317d9d0289e8f26218ff2e8ff4c0eaad4c79d67ef2a421ad56ba` | PASS |
| `outputs/qwen25_05b_lora/adapter_model.safetensors` | `466056998603a6da5c4a7d0aa8209ad3ddd1c1ca3c4e6ee32e41cd889bf60261` | PASS |
| `outputs/qwen25_05b_lora/adapter_config.json` | `c926041a4e5dab6669b9bd69d2546622912cc5d1a1ce105b4613c0e50801e170` | PASS |

## 下一阶段最小执行建议

1. 人工确认 40 条 REWRITE 的 reason code、技术风险和候选 evidence path，不写新版 output。
2. 人工复核 3 条疑似 DROP 误杀，并对 VS Code 相关 KEEP family 做限定范围的分类复查。
3. 从三个真实项目各抽取最小脱敏 fixture 清单：RAG 失败日志/配置对照、Agent 失败轨迹/state diff、802.11b 配置/命令/输出及字段说明。
4. 对 16 条 ready Blueprint 先做来源审批；未审批前仍不构造正式 instruction/output。
5. 保持 V1、Holdout V3、manifest 与 Adapter 哈希门禁；另行获得正式构造授权后再创建新数据文件。
