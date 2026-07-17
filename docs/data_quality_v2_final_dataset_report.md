# Data Quality V2 最终数据集报告

## 最终结论

候选集共 277 条，按 scenario family 冻结为 train 249 条、内部 validation 28 条。family 交集为 0；Holdout V3 继续完全独立，不参与 checkpoint 选择。

## 为什么没有使用全部 315 条

315 是早期结构目标，不是质量配额。本轮只接纳 16 条已有明确依据的 ready_now Blueprint，39 条因 fixture 或一手依据不足延期；同时保留 22 条确认 DROP，并排除 2 条没有真实项目证据的高技术风险样本。没有为达到数量目标复制、同义改写或放行 blocked Blueprint。

## 原 285 条处理

- legacy_keep：177 条，instruction/input/output 正文不变。
- metadata_relabel：8 条，只修正标签与 family。
- rewritten：76 条，包含原 40 条中的 38 条、KEEP 回扫的 35 条和 3 条疑似 DROP；只做一次主题内最小修订。
- 最终排除：24 条，其中确认 DROP 22 条，高风险证据不足 2 条。

## Blueprint 选择

仅构造 scope 中标记 ready_now 的 16 条：RAG 3、Agent/LangGraph 1、LoRA/SFT 7、Python/Git/环境 2、通用工程 3、802.11b 0。项目事实来自已登记本地文档、配置、代码或结果；BPV2-055 只使用稳定通用知识。39 条 deferred_for_future_iteration 本轮完全排除，原因保存在 final_drop_and_deferred_log.csv。

## 数据规模与划分

- candidate：277
- train：249
- validation：28
- scenario family：273
- family 隔离：通过
- 非空 input：21/277（7.58%）

validation 约占 10%，按 family 整组划分并尽量覆盖六领域和日志、配置、证据边界、结构化输出等任务。validation 只用于训练过程观察；最终结论仍由冻结 Holdout V3 给出。

## 相比 V1 的变化

V2 为每条样本增加稳定 ID、领域、任务类型、scenario family、变换类型和简要来源边界；修复过短、缺少验证、绝对化与证据不足问题；新增 16 条真实 fixture 驱动的配置、日志、命令输出和结构化任务。确定性检查中完全重复、高风险近重复、危险命令、绝对化承诺、V3 高相似命中和 V2 历史评测直接复制均为 0。

## 局限

旧 KEEP 仍是 legacy_unverified，不为 285 条补造逐条 provenance；非空 input 比例仍较低；部分领域尤其 802.11b 没有满足 ready_now 的新增真实 fixture。相似度检查是字符级启发式，不能替代未来独立人工抽查。训练过程 validation 也不能替代 Holdout V3。

## 下一步训练入口

LLaMA-Factory 数据登记已新增 `engineering_train_v2` 与 `engineering_validation_v2`。下一阶段如获授权，应在新配置中分别引用两者，先核对 manifest 哈希，再启动训练；本轮未训练、未推理，也未修改任何冻结评测资产。
