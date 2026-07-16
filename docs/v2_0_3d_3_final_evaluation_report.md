# V2.0.3d-3 Base/LoRA 最终评测报告

## 1. 实验目标

在不重新推理、不修改冻结输出且不再次调用裁判 API 的前提下，对 32 条 Primary Holdout 的冻结多模型盲评结果统一解盲，描述 Base 与 LoRA 在当前样本和当前裁判协议下的偏好、四维评分、重大事实错误与生成行为。

## 2. 冻结输入与公平性

解盲前已验证：multi-judge 状态为 `blind_multi_judge_results_frozen_before_unblinding`，样本 32、分歧 26、still_uncertain 3、API 错误 0；`final_blind_scores` 与 `blind_mapping` 的 SHA-256 分别匹配各自冻结 manifest。32 个 ID 无遗漏、无重复、逐一映射，且不含 4 条 generation calibration exposed 样本。Coverage 与 Holdout 不合并为总分。

## 3. 评测方法

四维冻结分数来自最终盲评聚合：无复裁样本取两裁判均值，有复裁样本取三裁判中位数。偏好严格使用冻结 `final_preference`，不以维度分覆盖。配对 bootstrap 以 32 个 sample pair 为重采样单位，10,000 次，seed=20260715，报告 LoRA−Base 均值差和 95% percentile CI。偏好不是连续伪分数，未做偏好 bootstrap。

## 4. 模型裁判与一致性

前两裁判 preference 完全一致率为 46.875%，Cohen’s kappa=0.234；26/32 进入第三裁判，仍有 3 条 `still_uncertain`。未进行人工复核。第二和第三裁判来自同一 API 提供商的不同模型 ID，可能共享训练偏差、技术盲点和表达偏好；因此裁判一致性较弱，结论强度必须受限。

## 5. Primary Holdout 偏好结果

全部 32 条：Base 4（12.5%）、LoRA 14（43.8%）、tie 11（34.4%）、uncertain 3（9.4%），分母为 32。

仅 29 条已解决样本：Base 13.8%、LoRA 48.3%、tie 37.9%，分母为 29；3 条 uncertain 被排除且未计入 tie。

## 6. 各维度评分

| 维度 | Base 均值 | Base 中位数 | LoRA 均值 | LoRA 中位数 | 范围 |
| --- | --- | --- | --- | --- | --- |
| technical_correctness | 0.21875 | 0.0 | 0.65625 | 1.0 | 0–3 |
| instruction_completion | 0.5 | 0.0 | 0.75 | 1.0 | 0–3 |
| evidence_boundary | 0.15625 | 0.0 | 0.40625 | 0.0 | 0–2 |
| clarity | 0.8125 | 1.0 | 1.0625 | 1.0 | 0–2 |

四维均分别报告；未构造一个可掩盖重大事实错误的唯一综合总分。

## 7. 重大事实错误

Base：24/32（75.0%）；LoRA：14/32（43.8%）。该指标独立于表达长度与生成完整性。

## 8. 配对 Bootstrap

| 指标（LoRA−Base） | 均值差 | 95% percentile CI | 解释 |
| --- | --- | --- | --- |
| technical_correctness | 0.4375 | [0.1875, 0.6875] | 区间未包含 0（仅描述当前样本与协议） |
| instruction_completion | 0.25 | [0.0, 0.5] | 当前样本不能排除无差异 |
| evidence_boundary | 0.25 | [0.03125, 0.46875] | 区间未包含 0（仅描述当前样本与协议） |
| clarity | 0.25 | [0.0, 0.5] | 当前样本不能排除无差异 |
| major_factual_error_rate | -0.3125 | [-0.53125, -0.09375] | 区间未包含 0（仅描述当前样本与协议） |

这里不使用“统计显著”措辞；CI 是否包含 0 只用于限定当前样本中的不确定性。

## 9. 分领域结果

| 分组 | Variant | n | 技术 | 指令 | 证据 | 清晰 | B/L/T/U | 重大错误 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agent_langgraph | base | 5 | 0.2 | 0.4 | 0.4 | 1.0 | 2/2/1/0 | 3 |
| agent_langgraph | lora | 5 | 0.4 | 0.4 | 0.4 | 0.8 | 2/2/1/0 | 3 |
| general_engineering | base | 6 | 0.5 | 0.5 | 0.333333 | 0.833333 | 1/2/3/0 | 4 |
| general_engineering | lora | 6 | 0.666667 | 0.5 | 0.333333 | 1.166667 | 1/2/3/0 | 3 |
| lora_sft | base | 5 | 0.0 | 1.0 | 0.0 | 0.6 | 0/3/1/1 | 5 |
| lora_sft | lora | 5 | 0.8 | 1.4 | 0.4 | 1.2 | 0/3/1/1 | 1 |
| python_git_environment | base | 6 | 0.333333 | 0.333333 | 0.166667 | 0.833333 | 1/3/1/1 | 6 |
| python_git_environment | lora | 6 | 0.666667 | 0.666667 | 0.333333 | 0.833333 | 1/3/1/1 | 2 |
| rag | base | 5 | 0.2 | 0.4 | 0.0 | 1.0 | 0/2/2/1 | 2 |
| rag | lora | 5 | 0.8 | 1.0 | 0.6 | 1.2 | 0/2/2/1 | 3 |
| wireless_80211b | base | 5 | 0.0 | 0.4 | 0.0 | 0.6 | 0/2/3/0 | 4 |
| wireless_80211b | lora | 5 | 0.6 | 0.6 | 0.4 | 1.2 | 0/2/3/0 | 2 |

六领域描述性趋势：lora_sft 技术正确性均值差 +0.800；rag 技术正确性均值差 +0.600；wireless_80211b 技术正确性均值差 +0.600；python_git_environment 技术正确性均值差 +0.333；agent_langgraph 技术正确性均值差 +0.200；general_engineering 技术正确性均值差 +0.167。各领域 n 仅 5–6，不作普遍性结论。

## 10. 分任务结果

| 分组 | Variant | n | 技术 | 指令 | 证据 | 清晰 | B/L/T/U | 重大错误 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| command_config_explanation | base | 4 | 0.25 | 0.5 | 0.0 | 1.0 | 0/1/2/1 | 3 |
| command_config_explanation | lora | 4 | 0.75 | 0.75 | 0.5 | 1.25 | 0/1/2/1 | 3 |
| concept_explanation | base | 4 | 0.0 | 0.25 | 0.0 | 0.5 | 0/2/1/1 | 4 |
| concept_explanation | lora | 4 | 0.75 | 0.75 | 0.25 | 0.75 | 0/2/1/1 | 1 |
| context_troubleshooting | base | 8 | 0.375 | 0.5 | 0.25 | 0.875 | 2/3/3/0 | 5 |
| context_troubleshooting | lora | 8 | 0.5 | 0.5 | 0.375 | 1.125 | 2/3/3/0 | 3 |
| insufficient_information | base | 4 | 0.75 | 0.75 | 0.5 | 0.75 | 1/2/0/1 | 3 |
| insufficient_information | lora | 4 | 1.25 | 1.0 | 0.5 | 1.0 | 1/2/0/1 | 0 |
| log_analysis | base | 8 | 0.0 | 0.125 | 0.125 | 0.75 | 1/4/3/0 | 5 |
| log_analysis | lora | 8 | 0.5 | 0.5 | 0.375 | 1.0 | 1/4/3/0 | 5 |
| structured_output | base | 4 | 0.0 | 1.25 | 0.0 | 1.0 | 0/2/2/0 | 4 |
| structured_output | lora | 4 | 0.5 | 1.5 | 0.5 | 1.25 | 0/2/2/0 | 2 |

各任务组 n 仅 4–8，只作描述。

## 11. 分难度结果

| 分组 | Variant | n | 技术 | 指令 | 证据 | 清晰 | B/L/T/U | 重大错误 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| easy | base | 6 | 0.0 | 0.833333 | 0.0 | 0.833333 | 0/2/4/0 | 6 |
| easy | lora | 6 | 0.5 | 1.166667 | 0.333333 | 1.333333 | 0/2/4/0 | 4 |
| hard | base | 6 | 0.0 | 0.166667 | 0.166667 | 0.833333 | 1/3/2/0 | 5 |
| hard | lora | 6 | 0.5 | 0.5 | 0.5 | 0.833333 | 1/3/2/0 | 3 |
| medium | base | 20 | 0.35 | 0.5 | 0.2 | 0.8 | 3/9/5/3 | 13 |
| medium | lora | 20 | 0.75 | 0.7 | 0.4 | 1.05 | 3/9/5/3 | 7 |

难度分组仍为小样本，不外推。

## 12. 生成行为

| Variant | EOS | 触顶 | 严重重复 | generation_complete | 平均 tokens | 中位 tokens |
| --- | --- | --- | --- | --- | --- | --- |
| base | 84.4% | 15.6% | 28.1% | 68.8% | 472.28125 | 467.5 |
| lora | 100.0% | 0.0% | 0.0% | 100.0% | 111.75 | 82.0 |

生成完整性不等于技术正确性。Base 回答较长不自动代表更好，LoRA 回答较短也不自动代表更好；重复、截断和事实错误是不同维度。

## 13. 自动规则评分为何不作为核心结论

V2.0.3c 的精确表达匹配在 Primary Holdout 上几乎没有区分度，且规则命中不等于完整技术正确性。它适合作为格式、重复、截断和冻结表达覆盖的诊断，不代表真实准确率，因此本报告以冻结盲评维度和偏好为核心，同时保留规则结果作为辅助行为证据。

## 14. Bad Case

`bad_case_analysis.csv` 覆盖 32 条并允许多标签；其中选出 13 条重点案例，满足 LoRA 较好、Base 较好、双方较差、still_uncertain 与“生成行为差异明显但技术接近”等分析角色（若类别客观不足则以实际数量为准）。

| sample_id | 重点类型 | 标签 | 裁判结果 | 生成行为 |
| --- | --- | --- | --- | --- |
| holdout_rag_004 | still_uncertain | uncertain;lora_major_error_only;both_low_technical;evidence_boundary_failure | blind=None; variant=uncertain; method=three_way_preference_disagreement | Base: 429 tokens, eos=True, capped=False, repetition=False; LoRA: 187 tokens, eos=True, capped=False, repetition=False. |
| holdout_rag_005 | lora_clearly_better | lora_preferred;base_major_error_only;base_repetition;base_truncated;base_too_verbose;instruction_failure;evidence_boundary_failure | blind=A; variant=lora; method=two_judge_agreement | Base: 768 tokens, eos=False, capped=True, repetition=True; LoRA: 47 tokens, eos=True, capped=False, repetition=False. |
| holdout_rag_006 | both_poor | tie;both_major_error;both_low_technical;evidence_boundary_failure;format_failure | blind=tie; variant=tie; method=two_judge_preference_agreement_with_adjudicated_scores | Base: 72 tokens, eos=True, capped=False, repetition=False; LoRA: 109 tokens, eos=True, capped=False, repetition=False. |
| holdout_agent_002 | base_clearly_better | base_preferred;lora_too_brief;both_low_technical;instruction_failure;evidence_boundary_failure | blind=A; variant=base; method=adjudicator_preference | Base: 467 tokens, eos=True, capped=False, repetition=False; LoRA: 76 tokens, eos=True, capped=False, repetition=False. |
| holdout_agent_003 | base_clearly_better | base_preferred;both_major_error;lora_too_brief;both_low_technical;instruction_failure;evidence_boundary_failure | blind=A; variant=base; method=two_judge_preference_agreement_with_adjudicated_scores | Base: 265 tokens, eos=True, capped=False, repetition=False; LoRA: 91 tokens, eos=True, capped=False, repetition=False. |
| holdout_agent_006 | both_poor | tie;both_major_error;base_repetition;base_too_verbose;both_low_technical;instruction_failure;evidence_boundary_failure | blind=tie; variant=tie; method=adjudicator_preference | Base: 468 tokens, eos=True, capped=False, repetition=True; LoRA: 68 tokens, eos=True, capped=False, repetition=False. |
| holdout_lora_003 | lora_clearly_better | lora_preferred;base_major_error_only;base_repetition;base_truncated;base_too_verbose;both_low_technical;instruction_failure;evidence_boundary_failure | blind=A; variant=lora; method=two_judge_agreement | Base: 768 tokens, eos=False, capped=True, repetition=True; LoRA: 118 tokens, eos=True, capped=False, repetition=False. |
| holdout_lora_006 | still_uncertain | uncertain;base_major_error_only;base_repetition;base_too_verbose;both_low_technical;evidence_boundary_failure | blind=None; variant=uncertain; method=three_way_preference_disagreement | Base: 608 tokens, eos=True, capped=False, repetition=True; LoRA: 79 tokens, eos=True, capped=False, repetition=False. |
| holdout_pyenv_005 | still_uncertain | uncertain;base_major_error_only;base_repetition;base_truncated;base_too_verbose;both_low_technical;evidence_boundary_failure | blind=None; variant=uncertain; method=three_way_preference_disagreement | Base: 768 tokens, eos=False, capped=True, repetition=True; LoRA: 188 tokens, eos=True, capped=False, repetition=False. |
| holdout_wifi_003 | generation_diff_technical_close | tie;both_major_error;base_truncated;both_low_technical;instruction_failure;evidence_boundary_failure | blind=tie; variant=tie; method=two_judge_preference_agreement_with_adjudicated_scores | Base: 768 tokens, eos=False, capped=True, repetition=False; LoRA: 80 tokens, eos=True, capped=False, repetition=False. |
| holdout_general_002 | generation_diff_technical_close | tie;both_major_error;base_repetition;base_too_verbose;both_low_technical;instruction_failure;evidence_boundary_failure | blind=tie; variant=tie; method=adjudicator_preference | Base: 516 tokens, eos=True, capped=False, repetition=True; LoRA: 89 tokens, eos=True, capped=False, repetition=False. |
| holdout_general_005 | base_clearly_better | base_preferred;lora_too_brief;instruction_failure;evidence_boundary_failure | blind=B; variant=base; method=two_judge_agreement | Base: 344 tokens, eos=True, capped=False, repetition=False; LoRA: 90 tokens, eos=True, capped=False, repetition=False. |
| holdout_general_006 | lora_clearly_better | lora_preferred;base_major_error_only;base_repetition;base_too_verbose;both_low_technical;instruction_failure;evidence_boundary_failure | blind=B; variant=lora; method=two_judge_agreement | Base: 492 tokens, eos=True, capped=False, repetition=True; LoRA: 88 tokens, eos=True, capped=False, repetition=False. |

每条的能力点、Base/LoRA 问题、裁判结果、生成行为和数据/训练/部署启示见 CSV。文本依据冻结裁判 rationale 和冻结生成元数据，不修改原回答。

## 15. 当前可以支持的结论

### 明确支持

- 在当前 32 条 Primary Holdout 与当前模型裁判协议下，可以明确报告实际测得的偏好计数、四维得分、重大错误率和生成行为差异。
- 当前样本中 LoRA 获得更多已解决偏好，并呈现更少严重重复、无触顶和更高 generation_complete；范围仅限当前数据与协议。

### 谨慎支持

- 技术正确性、证据边界与重大事实错误率的配对 CI 未包含 0，且偏好计数方向相同，共同提示 LoRA 在当前样本中的有利趋势；但这仍受 32 条样本和裁判偏差限制。
- 指令完成度与清晰度的 CI 包含 0，当前样本不能排除无差异；同时前两裁判一致性较弱，因此不把趋势升级为广泛能力结论。

## 16. 当前不能支持的结论

- 不能声称 LoRA 全面提升所有能力或结果可推广到所有工程任务。
- 不能声称人工复核已经完成。
- 不能把自动规则分解释为真实准确率。
- 不能把模型裁判结果称为客观证明，也不能声称多个裁判高度一致。

## 17. 项目局限

- 样本仅 32 条，领域和任务子组更小。
- preference 一致率 46.875%、kappa 约 0.234，26/32 需要第三裁判，3 条仍不确定。
- 未进行人工复核；第二与第三裁判虽模型 ID 不同，但来自同一 API 提供商。
- 模型裁判可能共享训练偏差、技术盲点、提示敏感性和表达偏好。
- Bootstrap 描述的是当前 32 对样本，不消除样本选择和裁判偏差。

## 18. 下一步优化建议

优先对 3 条 uncertain 和双方重大错误样本做独立人工复核；扩充各领域独立 Holdout，预注册复核协议；围绕证据边界、指令完成与事实错误补充高质量反例；部署侧分别监控重复、触顶、长度与技术质量，避免用单一生成完整率代替效果判断。
