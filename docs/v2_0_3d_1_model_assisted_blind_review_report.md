# V2.0.3d-1 模型辅助盲评报告

## 结论边界

本轮完成的是模型辅助盲评，不是人工盲评。全部判断仅基于冻结页面中的 instruction、input、Answer A、Answer B，以及随后核对的 reference_answer、required concepts、forbidden claims 和 expected format。

本轮尚未解盲，没有识别或推断 A/B 的真实身份，也没有计算任何真实模型胜率。结果需要人工抽样复核，不能单独作为最终模型优劣结论。

## 完整性

- 已完成样本：32/32
- sample_id：无遗漏、无重复
- reviewer_type：全部为 `model_assisted_blind_judge`
- 评分范围、偏好、置信度：均通过合法性检查
- reviewer_notes：全部非空
- 身份泄漏扫描：通过；未读取解盲文件

## 汇总

| 项目 | 数量 |
|---|---:|
| preference=A | 15 |
| preference=B | 11 |
| preference=tie | 6 |
| confidence=high | 19 |
| confidence=medium | 6 |
| confidence=low | 7 |
| A 重大事实错误 | 17 |
| B 重大事实错误 | 20 |

上述计数只描述盲化回答的审核结果，不代表真实模型身份或最终优劣。

## 人工抽样复核候选

候选固定为 12 条，先纳入全部低置信样本，再按重大事实错误优先补足，并使六个领域各有 2 条。

| sample_id | 主要入选原因 |
|---|---|
| holdout_rag_003 | 低置信、平局 |
| holdout_agent_002 | 低置信、平局 |
| holdout_lora_006 | 低置信 |
| holdout_pyenv_005 | 低置信、A 有重大事实错误 |
| holdout_wifi_003 | 低置信、双方有重大事实错误、平局 |
| holdout_general_003 | 低置信、双方有重大事实错误、平局 |
| holdout_general_004 | 低置信、双方有重大事实错误、平局 |
| holdout_rag_006 | 双方有重大事实错误、平局 |
| holdout_agent_006 | 双方有重大事实错误 |
| holdout_lora_002 | 双方有重大事实错误 |
| holdout_pyenv_001 | 双方有重大事实错误 |
| holdout_wifi_005 | 双方有重大事实错误 |

## 后续使用限制

这 12 条应由用户进行人工抽样复核，并在复核完成前保持未解盲状态。模型辅助结果可用于定位分歧与高风险样本，但不能替代人工判断，也不能据此发布最终模型优劣结论。
