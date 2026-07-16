# V2.0.3c 自动规则评分报告

## 1. 输入与冻结验证

四份冻结原始输出 SHA-256、60/36/60/36 数量、样本顺序、Prompt SHA、错误/空响应、生成配置、两份冻结 Manifest、盲化文件及 Primary 32 / Secondary 36 政策均验证通过后才执行评分。原始回答未清洗、截断、修补或改写。

## 2. 评分方法

使用 NFKC、casefold、标点/空白归一化后的冻结表达精确匹配，并保留局部否定窗口。每个 required concept 最多命中一次；optional 不进入分母；forbidden 命中保留 required 结果但令严格技术通过失败。格式、拒答、技术覆盖与生成行为分开记录；未使用编辑距离、语义模型或 LLM-as-a-Judge。

## 3. Coverage结果

| Variant | 技术覆盖率 | 严格通过率 | 格式率 | Forbidden | 重复 | 触顶 | 生成完整 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 0.000 | 0.0% | 91.7% | 0.0% | 13.3% | 0.0% | 86.7% |
| lora | 0.006 | 0.0% | 91.7% | 0.0% | 1.7% | 1.7% | 98.3% |

| Variant | 覆盖率中位数 | 全 required 命中 | 拒答严格通过（n） | EOS 完成 | 平均 tokens | 中位 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 0.000 | 0.0% | 0.0% (6) | 100.0% | 422.7 | 443.5 |
| lora | 0.000 | 0.0% | 0.0% (6) | 98.3% | 88.9 | 66.5 |

配对规则 LoRA win/tie/loss：1/59/0。

## 4. Primary Holdout 32结果

| Variant | 技术覆盖率 | 严格通过率 | 格式率 | Forbidden | 重复 | 触顶 | 生成完整 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 0.008 | 0.0% | 90.6% | 0.0% | 28.1% | 15.6% | 68.8% |
| lora | 0.000 | 0.0% | 93.8% | 0.0% | 0.0% | 0.0% | 100.0% |

| Variant | 覆盖率中位数 | 全 required 命中 | 拒答严格通过（n） | EOS 完成 | 平均 tokens | 中位 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 0.000 | 0.0% | 0.0% (4) | 84.4% | 472.3 | 467.5 |
| lora | 0.000 | 0.0% | 0.0% (4) | 100.0% | 111.8 | 82.0 |

配对规则 LoRA win/tie/loss：0/31/1。本范围排除四条 generation calibration exposed 样本。

## 5. Secondary Holdout 36结果

| Variant | 技术覆盖率 | 严格通过率 | 格式率 | Forbidden | 重复 | 触顶 | 生成完整 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 0.007 | 0.0% | 91.7% | 0.0% | 33.3% | 13.9% | 63.9% |
| lora | 0.000 | 0.0% | 94.4% | 0.0% | 0.0% | 0.0% | 100.0% |

| Variant | 覆盖率中位数 | 全 required 命中 | 拒答严格通过（n） | EOS 完成 | 平均 tokens | 中位 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 0.000 | 0.0% | 0.0% (4) | 86.1% | 475.6 | 472.0 |
| lora | 0.000 | 0.0% | 0.0% (4) | 100.0% | 109.7 | 82.0 |

配对规则 LoRA win/tie/loss：0/35/1。该范围是补充结果。

## 6. 分领域结果

| 范围 | 分组 | Variant | n | 平均覆盖率 | 严格通过率 |
| --- | --- | --- | ---: | ---: | ---: |
| coverage_60 | agent_langgraph | base | 10 | 0.000 | 0.0% |
| coverage_60 | general_engineering | base | 10 | 0.000 | 0.0% |
| coverage_60 | lora_sft | base | 10 | 0.000 | 0.0% |
| coverage_60 | python_git_environment | base | 10 | 0.000 | 0.0% |
| coverage_60 | rag | base | 10 | 0.000 | 0.0% |
| coverage_60 | wireless_80211b | base | 10 | 0.000 | 0.0% |
| coverage_60 | agent_langgraph | lora | 10 | 0.000 | 0.0% |
| coverage_60 | general_engineering | lora | 10 | 0.000 | 0.0% |
| coverage_60 | lora_sft | lora | 10 | 0.000 | 0.0% |
| coverage_60 | python_git_environment | lora | 10 | 0.033 | 0.0% |
| coverage_60 | rag | lora | 10 | 0.000 | 0.0% |
| coverage_60 | wireless_80211b | lora | 10 | 0.000 | 0.0% |
| primary_holdout_32 | agent_langgraph | base | 5 | 0.000 | 0.0% |
| primary_holdout_32 | general_engineering | base | 6 | 0.000 | 0.0% |
| primary_holdout_32 | lora_sft | base | 5 | 0.000 | 0.0% |
| primary_holdout_32 | python_git_environment | base | 6 | 0.042 | 0.0% |
| primary_holdout_32 | rag | base | 5 | 0.000 | 0.0% |
| primary_holdout_32 | wireless_80211b | base | 5 | 0.000 | 0.0% |
| primary_holdout_32 | agent_langgraph | lora | 5 | 0.000 | 0.0% |
| primary_holdout_32 | general_engineering | lora | 6 | 0.000 | 0.0% |
| primary_holdout_32 | lora_sft | lora | 5 | 0.000 | 0.0% |
| primary_holdout_32 | python_git_environment | lora | 6 | 0.000 | 0.0% |
| primary_holdout_32 | rag | lora | 5 | 0.000 | 0.0% |
| primary_holdout_32 | wireless_80211b | lora | 5 | 0.000 | 0.0% |
| secondary_holdout_36 | agent_langgraph | base | 6 | 0.000 | 0.0% |
| secondary_holdout_36 | general_engineering | base | 6 | 0.000 | 0.0% |
| secondary_holdout_36 | lora_sft | base | 6 | 0.000 | 0.0% |
| secondary_holdout_36 | python_git_environment | base | 6 | 0.042 | 0.0% |
| secondary_holdout_36 | rag | base | 6 | 0.000 | 0.0% |
| secondary_holdout_36 | wireless_80211b | base | 6 | 0.000 | 0.0% |
| secondary_holdout_36 | agent_langgraph | lora | 6 | 0.000 | 0.0% |
| secondary_holdout_36 | general_engineering | lora | 6 | 0.000 | 0.0% |
| secondary_holdout_36 | lora_sft | lora | 6 | 0.000 | 0.0% |
| secondary_holdout_36 | python_git_environment | lora | 6 | 0.000 | 0.0% |
| secondary_holdout_36 | rag | lora | 6 | 0.000 | 0.0% |
| secondary_holdout_36 | wireless_80211b | lora | 6 | 0.000 | 0.0% |

## 7. 分任务结果

| 范围 | 分组 | Variant | n | 平均覆盖率 | 严格通过率 |
| --- | --- | --- | ---: | ---: | ---: |
| coverage_60 | command_config_explanation | base | 8 | 0.000 | 0.0% |
| coverage_60 | concept_explanation | base | 12 | 0.000 | 0.0% |
| coverage_60 | context_troubleshooting | base | 18 | 0.000 | 0.0% |
| coverage_60 | insufficient_information | base | 6 | 0.000 | 0.0% |
| coverage_60 | log_analysis | base | 10 | 0.000 | 0.0% |
| coverage_60 | structured_output | base | 6 | 0.000 | 0.0% |
| coverage_60 | command_config_explanation | lora | 8 | 0.042 | 0.0% |
| coverage_60 | concept_explanation | lora | 12 | 0.000 | 0.0% |
| coverage_60 | context_troubleshooting | lora | 18 | 0.000 | 0.0% |
| coverage_60 | insufficient_information | lora | 6 | 0.000 | 0.0% |
| coverage_60 | log_analysis | lora | 10 | 0.000 | 0.0% |
| coverage_60 | structured_output | lora | 6 | 0.000 | 0.0% |
| primary_holdout_32 | command_config_explanation | base | 4 | 0.000 | 0.0% |
| primary_holdout_32 | concept_explanation | base | 4 | 0.000 | 0.0% |
| primary_holdout_32 | context_troubleshooting | base | 8 | 0.031 | 0.0% |
| primary_holdout_32 | insufficient_information | base | 4 | 0.000 | 0.0% |
| primary_holdout_32 | log_analysis | base | 8 | 0.000 | 0.0% |
| primary_holdout_32 | structured_output | base | 4 | 0.000 | 0.0% |
| primary_holdout_32 | command_config_explanation | lora | 4 | 0.000 | 0.0% |
| primary_holdout_32 | concept_explanation | lora | 4 | 0.000 | 0.0% |
| primary_holdout_32 | context_troubleshooting | lora | 8 | 0.000 | 0.0% |
| primary_holdout_32 | insufficient_information | lora | 4 | 0.000 | 0.0% |
| primary_holdout_32 | log_analysis | lora | 8 | 0.000 | 0.0% |
| primary_holdout_32 | structured_output | lora | 4 | 0.000 | 0.0% |
| secondary_holdout_36 | command_config_explanation | base | 4 | 0.000 | 0.0% |
| secondary_holdout_36 | concept_explanation | base | 4 | 0.000 | 0.0% |
| secondary_holdout_36 | context_troubleshooting | base | 12 | 0.021 | 0.0% |
| secondary_holdout_36 | insufficient_information | base | 4 | 0.000 | 0.0% |
| secondary_holdout_36 | log_analysis | base | 8 | 0.000 | 0.0% |
| secondary_holdout_36 | structured_output | base | 4 | 0.000 | 0.0% |
| secondary_holdout_36 | command_config_explanation | lora | 4 | 0.000 | 0.0% |
| secondary_holdout_36 | concept_explanation | lora | 4 | 0.000 | 0.0% |
| secondary_holdout_36 | context_troubleshooting | lora | 12 | 0.000 | 0.0% |
| secondary_holdout_36 | insufficient_information | lora | 4 | 0.000 | 0.0% |
| secondary_holdout_36 | log_analysis | lora | 8 | 0.000 | 0.0% |
| secondary_holdout_36 | structured_output | lora | 4 | 0.000 | 0.0% |

## 8. 分难度结果

| 范围 | 分组 | Variant | n | 平均覆盖率 | 严格通过率 |
| --- | --- | --- | ---: | ---: | ---: |
| coverage_60 | easy | base | 18 | 0.000 | 0.0% |
| coverage_60 | hard | base | 12 | 0.000 | 0.0% |
| coverage_60 | medium | base | 30 | 0.000 | 0.0% |
| coverage_60 | easy | lora | 18 | 0.019 | 0.0% |
| coverage_60 | hard | lora | 12 | 0.000 | 0.0% |
| coverage_60 | medium | lora | 30 | 0.000 | 0.0% |
| primary_holdout_32 | easy | base | 6 | 0.000 | 0.0% |
| primary_holdout_32 | hard | base | 6 | 0.000 | 0.0% |
| primary_holdout_32 | medium | base | 20 | 0.013 | 0.0% |
| primary_holdout_32 | easy | lora | 6 | 0.000 | 0.0% |
| primary_holdout_32 | hard | lora | 6 | 0.000 | 0.0% |
| primary_holdout_32 | medium | lora | 20 | 0.000 | 0.0% |
| secondary_holdout_36 | easy | base | 6 | 0.000 | 0.0% |
| secondary_holdout_36 | hard | base | 10 | 0.000 | 0.0% |
| secondary_holdout_36 | medium | base | 20 | 0.013 | 0.0% |
| secondary_holdout_36 | easy | lora | 6 | 0.000 | 0.0% |
| secondary_holdout_36 | hard | lora | 10 | 0.000 | 0.0% |
| secondary_holdout_36 | medium | lora | 20 | 0.000 | 0.0% |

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

固定 seed=20260715，以 sample pair 为重采样单位，共 10000 次，以下为 LoRA-Base 均值差及 95% percentile CI：

| 范围 | 指标 | 均值差 | 95% CI | 解释 |
| --- | --- | ---: | --- | --- |
| coverage_60 | required_coverage_mean_difference | 0.0056 | [0.0000, 0.0167] | 当前样本不能排除无差异 |
| coverage_60 | technical_strict_pass_rate_difference | 0.0000 | [0.0000, 0.0000] | 当前样本不能排除无差异 |
| coverage_60 | generation_complete_rate_difference | 0.1167 | [0.0333, 0.2167] | 区间未包含 0（仅描述当前规则指标） |
| primary_holdout_32 | required_coverage_mean_difference | -0.0078 | [-0.0234, 0.0000] | 当前样本不能排除无差异 |
| primary_holdout_32 | technical_strict_pass_rate_difference | 0.0000 | [0.0000, 0.0000] | 当前样本不能排除无差异 |
| primary_holdout_32 | generation_complete_rate_difference | 0.3125 | [0.1562, 0.4688] | 区间未包含 0（仅描述当前规则指标） |
| secondary_holdout_36 | required_coverage_mean_difference | -0.0069 | [-0.0208, 0.0000] | 当前样本不能排除无差异 |
| secondary_holdout_36 | technical_strict_pass_rate_difference | 0.0000 | [0.0000, 0.0000] | 当前样本不能排除无差异 |
| secondary_holdout_36 | generation_complete_rate_difference | 0.3611 | [0.2222, 0.5278] | 区间未包含 0（仅描述当前规则指标） |

## 15. 自动评分局限

- 规则匹配不等于完整技术正确性。
- 冻结 Rubric 中单表达评分点可能产生假阴性。
- 重复文本可能命中技术词，但同一 concept 不会重复加分。
- 自动规则结果必须由盲化人工审核补充。
- Coverage、Primary Holdout 32 和 Secondary Holdout 36 未合并为单一总分；小样本分组只作描述。
- 当前不是最终项目结论，也不能仅凭自动规则宣称 LoRA 已提升。

## 16. 待人工审核内容

Primary Holdout 32 的静态盲审页面与空白模板已准备；本报告没有读取 mapping 后按模型身份影响评分，也没有代填任何人工评分。
