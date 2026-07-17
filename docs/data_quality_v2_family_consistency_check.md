# Data Quality V2 Family 一致性检查

## 结论

273 个 scenario family **合理，保持不变**。277 条数据主要是不同的原子工程问题；当前采用保守 family 粒度，避免把仅属同一大领域、但证据和任务不同的问题任意合并。本次没有修改 candidate 正文、family ID 或 249/28 split。

## 统计

- family 总数：273
- 单样本 family：269
- 多样本 family：4
- family 大小分布：1 条 × 269，2 条 × 4
- 完全重复组：0
- instruction 相似度 ≥ 0.78 的候选：4 组，均已在同一 family
- 近重复跨 family：0
- rewritten 与 legacy 的高相似候选：1 组，已在同一 family
- 高风险 train/validation 候选：0
- train/validation family 交集：0

跨 split 的最高 instruction 相似候选为 `TRAIN-0139` / `TRAIN-0242`，相似度 0.703；两者分别是 LangGraph 错误恢复与条件路由测试，不属于同一案例或近重复。

## 多样本 Family

当前 4 个双样本 family 分别覆盖：RAG chunk 过大/过小、LoRA rank/alpha、802.11b 检测门限过低/过高、LoRA target_modules 概念/找不到模块故障。它们是明确对照或同一技术场景，整组留在同一 split 是保守且安全的处理。

## 最终判断

没有发现明确应合并却被拆分的已有重复组、近重复组或高相似候选。因此不执行允许范围之外的任意合并，也不重新划分数据。
