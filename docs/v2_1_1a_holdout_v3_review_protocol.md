# V2.1.1a Holdout V3 模型辅助技术审查协议

## 审查角色

- 第一独立外部裁判：`deepseek-v4-flash`，固定角色 `independent_external_technical_judge_1`。
- 第二独立外部裁判：`deepseek-v4-pro`，固定角色 `independent_external_technical_judge_2`。
- 分歧复裁：当前 Codex，固定角色 `codex_model_assisted_blind_adjudicator`。

这是一项模型辅助技术审查，不是人工审核或人工认证。两个 DeepSeek 裁判与 Codex 可能共享训练来源、知识盲点或系统性偏差；该流程只用于项目内部评测数据冻结，不属于行业级、合规级或安全级认证。

## 独立性与盲态

两个外部裁判分别审核全部 24 条，输入字节级一致，均不能访问另一裁判的结果、理由或置信度。外部调用使用 JSON mode；原始响应与本地注入固定 `reviewer_type` 后的规范化评分分开保存。非法 JSON 会以相同请求重试，已完成样本通过 JSONL checkpoint 断点续跑，API Key 在任何落盘前脱敏。

Codex 只处理触发复裁的样本。`codex_adjudication_input.jsonl` 仅包含 `id`、领域/任务类型/难度、instruction、input、reference_answer、rubric 和 unique_scenario_note；不含两个外部裁判结论、分歧原因、模型 ID、API 供应商、训练数据近邻、V2 近邻或后续实验信息。

## 复裁触发与决议

以下任一条件触发 Codex 盲态复裁：technical/reference/rubric 不一致；leakage risk 相差两个等级；任一裁判给出 revise、uncertain、high leakage 或 low confidence；任一裁判明确建议修改题目或 reference。

无触发项时直接采用两个外部裁判的一致结论。触发项加入 Codex 结论后按多数决议；三方不能形成可接受多数时设 `still_uncertain=true`。high leakage、revise、uncertain 或 still_uncertain 均阻止正式冻结。revise 样本只能写入独立 reviewed draft，原 draft 不得覆盖，并须重新通过结构、reference/rubric、格式、重复、训练/V2 相似度和泄漏门禁。

## 冻结边界

只有 24 条、六领域各 4 条全部 technical/reference/rubric approved，且 leakage high=0、medium<=8、low>=16、still_uncertain=0、全部哈希与结构检查通过，才能创建正式 V3。正式 manifest 状态为 `frozen_before_v2_1_training_data_generation`。V3 不得用于 checkpoint 选择，只能在 E1/E2 checkpoint 已选定后开启评测。
