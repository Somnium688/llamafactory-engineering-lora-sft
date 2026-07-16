# V2.0.3d-2 人工抽样复核指南

## 阶段边界

本阶段只提供12条候选的离线复核页面和空白模板。页面不解盲、不执行推理、不重新评分、不自动填写人工判断，也不产生最终模型优劣结论。

## 使用页面

打开 `reports/v2_0_3/human_review/manual_spotcheck.html`。页面一次显示一条，可使用上一条、下一条或跳转菜单在12条候选之间切换，顶部显示完整填写进度。

每条建议按以下顺序完成：

1. 阅读 instruction、input、Answer A 和 Answer B。
2. 独立填写 A/B 各维度评分、重大事实错误、preference、confidence 和 human_notes。
3. 如需核对，再展开默认折叠的 Reference 与 Rubric。
4. 只有复核人、本条人工评分和 human_notes 全部非空后，模型辅助评分与备注才允许展开。
5. 核对后填写 agree_with_model_judge 和 score_changed。

页面使用浏览器 `localStorage` 自动保存。保存范围仅限当前浏览器和当前页面版本，清除浏览器站点数据会同时清除未导出的复核进度。

## 评分范围

- technical_correctness_a/b：0–3
- instruction_completion_a/b：0–3
- evidence_boundary_a/b：0–2
- clarity_a/b：0–2
- major_factual_error_a/b：yes/no
- preference：A/B/tie
- confidence：low/medium/high
- agree_with_model_judge：yes/no/partial
- score_changed：yes/no

reviewer 与 human_notes 必须非空。页面不会依据模型辅助结果自动设置任何人工字段。

## 导出门禁

CSV 和 JSON 导出均执行以下检查：

- 记录数恰好为12条；
- sample_id 与候选清单完全一致且无重复；
- 所有评分和枚举值合法；
- reviewer、human_notes 及其他人工字段均非空；
- 每条导出状态固定为 `human_spotcheck_completed`。

任一字段为空或非法时，页面会阻止导出。导出文件只包含人工复核字段和12条候选，不包含题目正文、参考内容或模型辅助评分。

## 空白模板

`reports/v2_0_3/human_review/manual_spotcheck_template.csv` 预置12个候选 sample_id，所有人工字段为空，状态为 `pending_human_spotcheck`。该模板仅用于记录结构核对，本阶段不导入任何人工评分。
