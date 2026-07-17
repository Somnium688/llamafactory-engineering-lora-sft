# Data Quality V2 分类修复报告

## 1. 原审计为什么不能直接进入构造

原表虽有 285 个唯一 `sample_id` 和稳定动作数量，但缺少 `source_index`、`reason_code`、`reason_summary`；DROP 有 3 条疑似误杀；KEEP 抽查暴露局部系统性领域错分；REWRITE 没有模型建议修改类型与依据状态；39 条 blocked Blueprint 混在原 55 条目标中。新的 `engineering_train_review_v2.csv` 已确定性覆盖 285 条，但不修改原分类。

## 2. 三条疑似 DROP 的 model_recommendation

| sample_id | model_recommendation | 说明 |
| --- | --- | --- |
| TRAIN-0092 | REWRITE | 隐藏节点有独立技术价值，无直接重复；补真实现象与验证。 |
| TRAIN-0099 | REWRITE | SFT output 质量主题有价值；从字段定义改为可操作门禁。 |
| TRAIN-0189 | REWRITE | 保留路径 quoting 价值，删除路径命名的绝对化建议。 |

三条仍保持原 DROP，等待用户确认。

## 3. KEEP 定向回扫

- 220 条中触发 67 条；未触发 153 条。
- 规则分布：VS Code 领域错分 4、短回答 31、缺少最小验证 35、task type 疑似错标 5、绝对化边界 2（多标签）。
- model_recommendation：relabel_only 8、rewrite 35、keep 24。
- 结论：第一次 KEEP 分类存在局部系统性问题，尤其 VS Code family；67 条是高召回候选，不等于 67 条均错误。先处理候选即可，不需要本轮人工重审全部 220 条。

## 4. 40 条 REWRITE 可修复性

- 明确 source basis：40；unavailable：0。
- 高技术风险：4 条；其余可在受控构造中按建议类型处理。
- 修改类型（多标签）：add_nonempty_input 39、add_context 39、add_evidence_boundary 15、remove_absolute_claim 13、correct_technical_content 11、add_verification_steps 8、expand_short_answer 6。
- 本阶段只记录修改类型，没有生成任何新版 output。

## 5. ready Blueprint 冻结范围

- 当前保留 ready_now：16 条。
- 领域分布：LoRA/SFT 7、RAG 3、通用工程 3、Python/Git/环境 2、Agent/LangGraph 1。
- 本轮没有构造这些样本，只冻结允许范围。

## 6. blocked Blueprint 延期

原 blocked 的 39 条全部标记为 `deferred_for_future_iteration`，`included_in_current_iteration=false`。本轮不再收集 fixture，也不把它们作为 0.5B 简化实验的数量目标。

## 7. 新的数据规模估算

| 估算 | 候选总量 | 约 10% validation | 约 90% train | 口径 |
| --- | ---: | ---: | ---: | --- |
| conservative | 205 | 21 | 184 | 153 条未触发 KEEP + 36 条非高风险 REWRITE + 16 条 ready Blueprint。 |
| recommended | 270～275 | 27～28 | 243～247 | 处理 KEEP 候选、接受 3 条 DROP 改写建议、排除 4 条高风险 REWRITE；5 条 task type 候选决定区间上下界。 |
| maximum | 279 | 28 | 251 | 220 KEEP + 40 REWRITE + 3 条疑似 DROP 修复 + 16 ready Blueprint。 |

最终训练集不需要与旧版 285 条严格等量；不得为保持数量保留低质量样本。validation 按约 10% 且按 scenario family 隔离。数据数量变化必须作为实验变量限制写入最终报告。

## 8. 仍需用户确认的少量优先项

- 3 条疑似 DROP 的最终去向。
- 4 条高风险 REWRITE（TRAIN-0152、0178、0181、0183）。
- 4 条 VS Code 领域标签修复；KEEP 候选中共有 10 条标记需要用户确认，REWRITE 中共有 13 条标记需要用户确认，其余可由后续技术复核流程处理。

## 9. 受控数据构造门禁

**条件满足，可以在用户明确授权后进入受控数据构造。** 已完成：审计表字段补齐；3 条 DROP 有 model recommendation；220 KEEP 已确定性定向回扫；40 REWRITE 均有修改类型与依据状态；16 ready Blueprint 已冻结；39 blocked 已延期；核心资产哈希检查为 PASS。

受控构造必须排除尚需用户确认的项目，不得批量生成，且继续禁止修改 V1、Holdout V3、manifest 和 Adapter。
