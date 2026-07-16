# V2.1.1b 训练数据试制报告

> 状态：等待外部 smoke、120 条生成、独立模型审核、静态验收与边界复核完成后，由 finalizer 写入真实统计。当前文件是报告模板，不代表试制已经执行。

## 1. 目标与边界

本轮目标是生成并验收 120 条候选。全过程属于模型生成、独立模型审核与 Codex 模型边界复核，不是人工审核、人工认证或安全认证。120 条只是候选，不是最终训练集。

## 2. V3与哈希门禁

记录 V3 freeze status、训练数据生成门禁、E1/E2 gate、注册表复算结果和受保护 Git 路径状态。

## 3. 试制配额

记录领域、主类别、难度、非空 input、日志/配置/状态/实验、多因素、拒答、结构化和 family 分布。

## 4. 生成方式

记录 JSON mode、temperature、max tokens、单条调用、重试、断点续跑、flush/fsync、raw 脱敏与固定元数据注入边界。

## 5. Schema与Provenance

记录 schema 通过率、source_type/source_locator/synthetic_design_note/license_note 完整性与失败原因。

## 6. Smoke Test

记录六个单领域的 6/6 JSON、schema、rubric 自检、泄漏、模板重复和独立审核可用性。

## 7. 静态质量检查

记录 24 类静态检查结果及 hard failure/review flag 分布。

## 8. 技术模型审核

记录独立审核状态分布与置信度。审核模型不接触生成 raw rationale、V2/V3 reference、自动近邻正文或其他候选审核结果。

## 9. Codex边界复核

仅记录被触发候选的 accept/reject/review_required；不得改写候选。

## 10. Accepted/Rejected/Review Required

等待 finalization 写入真实数量和总通过率。

## 11. 各领域通过率

等待 finalization 写入。

## 12. 各类别通过率

等待 finalization 写入。

## 13. 泄漏与重复

等待写入 high/medium similarity、exact/normalized duplicate 和拒绝率。

## 14. 模板化问题

等待写入高频开头/结尾、n-gram、同 family 近重复和模板风险率。

## 15. 技术问题

等待写入技术错误、格式失败、危险命令、无来源断言与 provenance 问题。

## 16. 是否适合扩展

等待按 accepted 数量判定 `stable_for_scaled_generation`、`needs_targeted_revision` 或 `failed_pilot_quality_gate`。该判定只描述生成策略，不代表模型训练效果。

## 17. 正式数据规模建议

只有真实质量门禁支持时才建议扩展至 400～500 条，不因目标数量降低门槛。

## 18. 下一步计划

accepted 数据尚未与 `data/engineering_train.json` 合并；尚未划分最终 train/validation；尚未训练 E1/E2。不能根据 accepted 数量推断微调效果。
