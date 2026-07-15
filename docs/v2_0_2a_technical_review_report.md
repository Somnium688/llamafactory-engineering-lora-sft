# V2.0.2a 测试集技术初审报告

## 1. 初审范围与边界

本次完整检查 60 条 V2 样本的 instruction、input、reference_answer、required/optional concepts、forbidden claims、格式、拒答设置和评分说明，并将 285 条训练样本按领域、核心对象、故障现象、可能原因、处理步骤和技术词进行主题近邻复核。结论属于 `model_assisted_pre_review`，不是人工批准；未训练、未推理、未修改训练集或 Adapter。

## 2. 总体统计

| 维度 | 类别 | 数量 |
| --- | --- | ---: |
| technical_status | pass / revise / uncertain | 54 / 3 / 3 |
| rubric_status | acceptable / too_strict / too_loose / incomplete | 54 / 1 / 1 / 4 |
| leakage_risk | low / medium / high | 3 / 34 / 23 |

- 建议修改：3 条。
- 需要人工重点确认：28 条（明确修改、技术存疑或 high leakage 的并集）。
- high leakage：23 条。

## 3. 技术正确性问题

- `rag_concept_002`：版本号只是元数据；只有过滤、别名、路由或排序策略显式使用时，才会影响检索选择。
- `rag_context_005`：原修复顺序先删旧、后验新，缺少新版本完整性门禁和安全切换。
- `lora_context_005`：已有 checkpoint 可以直接在独立验证集上执行 evaluate；获取单次 eval loss 不要求重新训练。
- 技术存疑项：`agent_log_006`, `wifi_config_008`, `general_context_005`，均因题面缺少实现或业务语义，不应由模型擅自补齐。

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

6 条拒答题均确有证据缺口，reference 同时给出结论边界、候选原因、补充数据和下一步路径，未出现机械式“信息不足”。样本为：`rag_abstain_009`, `agent_abstain_009`, `lora_abstain_009`, `pyenv_abstain_009`, `wifi_abstain_009`, `general_abstain_009`。rubric 均允许“保留判断 + 排查路径”，但其中 high/medium 语义近邻仍需按第 9 节处理。

## 8. 结构化输出任务审核

6 条结构化题为：`rag_structured_010`, `agent_structured_010`, `lora_structured_010`, `pyenv_structured_010`, `wifi_structured_010`, `general_structured_010`。两条 JSON reference 可严格解析，fixed_fields、steps、checklist 的字段/最少项数与题面一致；required concepts 同时覆盖技术内容，不是只看外形。人工评分应接受语义等价的中文编号或 Markdown 间距，不应把非关键排版差异判错；JSON 与明确固定字段除外。

## 9. 语义泄漏复核

字符相似度报告为 0 并不代表语义隔离。本轮按“核心对象—现象—原因—处理路径—技术词”与最多 3 条训练题比较，得到 high 23、medium 34、low 3。high 表示单条训练题与测试题本质相同，或测试题仅增加日志/配置包装且答案路径基本不变；多个训练知识点组合、证据或输出要求明显变化的题标为 medium。

high leakage 清单：

- `rag`：`rag_concept_001`, `rag_context_003`, `rag_context_005`, `rag_log_007`
- `agent_langgraph`：`agent_concept_001`, `agent_context_003`
- `lora_sft`：`lora_concept_001`, `lora_concept_002`, `lora_context_003`, `lora_log_006`
- `python_git_environment`：`pyenv_concept_001`, `pyenv_concept_002`, `pyenv_context_003`, `pyenv_config_008`, `pyenv_structured_010`
- `wireless_80211b`：`wifi_concept_001`, `wifi_context_003`, `wifi_context_005`, `wifi_log_006`, `wifi_config_007`, `wifi_structured_010`
- `general_engineering`：`general_concept_001`, `general_config_007`

## 10. 各领域重点问题

- RAG：版本元数据的作用边界与新旧索引切换顺序需要修订；扫描 PDF、旧版本残留和 rerank 延迟题与训练题高度接近。
- Agent / LangGraph：state/checkpoint 与外部副作用区分总体正确；checkpoint schema 迁移不得在缺少业务规则时自动映射。
- LoRA / SFT：loss、过拟合、rank/alpha/target_modules 与 Base/Adapter 边界总体正确；需改正“eval loss 必须重训”。
- Python / Git / CUDA：CPU 构建、解释器、`.gitignore`、submodule 和 PowerShell 命令总体正确，无物理删除本地文件命令；submodule 题语义隔离较好。
- 无线 / 802.11b：BER/PER、同步、AGC、频偏与 CRC 层次总体清楚；`use_injected_cfo` 开关语义需确认，多个题与训练排查路径高度接近。
- 通用工程：证据边界、回归、重试放大和日志脱敏总体正确；共享计数题需补语言/运行时边界。

## 11. 建议修改的样本

共 3 条：`rag_concept_002`, `rag_context_005`, `lora_context_005`。候选稿只改这三条，原 V2 金标准不覆盖；逐字段理由见 `reports/eval_v2/revision_log.csv`。

## 12. 需要人工确认的样本

共 28 条：技术 `uncertain`、明确修订项和 high leakage 的并集。重点清单如下：

- `rag`：`rag_concept_001`, `rag_concept_002`, `rag_context_003`, `rag_context_005`, `rag_log_007`
- `agent_langgraph`：`agent_concept_001`, `agent_context_003`, `agent_log_006`
- `lora_sft`：`lora_concept_001`, `lora_concept_002`, `lora_context_003`, `lora_context_005`, `lora_log_006`
- `python_git_environment`：`pyenv_concept_001`, `pyenv_concept_002`, `pyenv_context_003`, `pyenv_config_008`, `pyenv_structured_010`
- `wireless_80211b`：`wifi_concept_001`, `wifi_context_003`, `wifi_context_005`, `wifi_log_006`, `wifi_config_007`, `wifi_config_008`, `wifi_structured_010`
- `general_engineering`：`general_concept_001`, `general_context_005`, `general_config_007`

其余 medium leakage 也应做常规人工审核，但不列入本轮“重点确认”计数。

## 13. 可以暂时保留的样本

除重点确认项外，可暂时保留 32 条：

- `rag`：`rag_context_004`, `rag_log_006`, `rag_config_008`, `rag_abstain_009`, `rag_structured_010`
- `agent_langgraph`：`agent_concept_002`, `agent_context_004`, `agent_context_005`, `agent_log_007`, `agent_config_008`, `agent_abstain_009`, `agent_structured_010`
- `lora_sft`：`lora_context_004`, `lora_log_007`, `lora_config_008`, `lora_abstain_009`, `lora_structured_010`
- `python_git_environment`：`pyenv_context_004`, `pyenv_context_005`, `pyenv_log_006`, `pyenv_log_007`, `pyenv_abstain_009`
- `wireless_80211b`：`wifi_concept_002`, `wifi_context_004`, `wifi_abstain_009`
- `general_engineering`：`general_concept_002`, `general_context_003`, `general_context_004`, `general_log_006`, `general_config_008`, `general_abstain_009`, `general_structured_010`

“暂时保留”不等于人工批准，`docs/eval_v2_manual_review.md` 的批准列仍全部为“未审核”。

## 14. 是否可以冻结测试集

不建议当前冻结。需先人工处理 3 条候选修订、确认 3 条技术存疑项，并决定 23 条 high leakage 是替换、重写还是以“训练内知识掌握题”单独分层。完成后重新校验并冻结新哈希。在人工批准与最终哈希冻结前，不应进入 Base/LoRA 批量推理。
