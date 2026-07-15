# V2 测试集审计报告

## 1. 数据规模

- 样本数：60
- 测试集 SHA-256：`23f04a1f7ab747015b8a6c0bfa461fc86ef43b93c2886913c54f3f6718d57915`
- 自动校验状态：`pass`

## 2. 领域分布

| 值 | 数量 |
| --- | ---: |
| `agent_langgraph` | 10 |
| `general_engineering` | 10 |
| `lora_sft` | 10 |
| `python_git_environment` | 10 |
| `rag` | 10 |
| `wireless_80211b` | 10 |

## 3. 任务类型分布

| 值 | 数量 |
| --- | ---: |
| `command_config_explanation` | 8 |
| `concept_explanation` | 12 |
| `context_troubleshooting` | 18 |
| `insufficient_information` | 6 |
| `log_analysis` | 10 |
| `structured_output` | 6 |

## 4. 难度分布

| 值 | 数量 |
| --- | ---: |
| `easy` | 18 |
| `hard` | 12 |
| `medium` | 30 |

## 5. 上下文与日志覆盖

- 非空 input：48
- 日志或配置类：18

## 6. 拒答与结构化输出覆盖

- 拒答任务：6
- 结构化输出任务：6

## 7. Schema 校验

- Schema 错误：0

## 8. Required Concepts 自检

- Reference/rubric 自检错误：0

## 9. 测试集内部重复

- 完全或归一化重复错误：0

## 10. 与训练集重复检查

- 相似度 >= 0.85：0
- 完全或归一化重复也会作为错误列入下方。

## 11. 高相似度人工复核项

- 0.70 <= 相似度 < 0.85：0

- 无 0.70～0.85 复核项。

## 12. 当前是否可进入 Base/LoRA 评测

自动校验通过，但状态仍为 `draft_for_manual_review`；应完成人工审核后再进入推理。

### 自动校验错误

- 无。
