# V2.1.1a Holdout V3 冻结报告

## 结论

Holdout V3 已在新版训练数据生成前冻结，共 24 条，SHA-256 为 `dc6ff075a7af595bf507fd5ae22f7e4ffe46376c3a2e1c1766b2f11723886435`。第一、第二独立技术审核分别使用 `deepseek-v4-flash` 与 `deepseek-v4-pro`；分歧样本由 Codex 以 `codex_model_assisted_blind_adjudicator` 身份执行模型辅助盲态复裁。本阶段是模型辅助技术审查，不是人工审核或人工认证；`manual_review_performed=false`。

两个 DeepSeek 裁判与 Codex 可能共享训练来源、知识盲点或系统性偏差。该流程仅用于本项目内部评测数据冻结，不属于行业级、合规级或安全级认证。

## 不可逆边界

- 后续训练结果不得反向修改当前 V3。
- 如发现明确技术错误，必须建立 V3.1 并留下版本与哈希记录，不能静默修改 V3。
- V3 不能用于 checkpoint 选择。
- V3 只能在 E1/E2 checkpoint 已选定后开启评测。
- 本次 review method 为 `two_deepseek_independent_reviews_with_codex_model_assisted_blind_adjudication`，未执行人工审核。

## 审查与泄漏门禁

- 两个独立裁判核心字段完全一致率：0.750000
- 分歧/触发复裁样本：1
- Codex 模型辅助盲态复裁样本：1
- still uncertain：0
- leakage low/medium/high：18/6/0
