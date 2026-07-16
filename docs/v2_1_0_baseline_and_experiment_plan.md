# V2.1.0 基线归档与实验计划

## 1. 本阶段结论

当前 Adapter 正式命名为 `baseline_adapter_v1`。其身份由 `reports/v2_1/baseline_registry.json` 中的权重路径、字节数、权重 SHA-256 `466056998603a6da5c4a7d0aa8209ad3ddd1c1ca3c4e6ee32e41cd889bf60261` 和 adapter_config SHA-256 共同锁定。归档采用内容寻址的只读引用：不移动、不覆盖原 Adapter，也不把被 Git 忽略的权重伪装成已提交的二进制归档。

V2.1 的 E0～E3 已登记；E0 只读，E1/E2 均被 V3 正式冻结和新版数据生成门禁阻塞，E3 只保留占位。本阶段没有生成新版训练数据、没有开始训练、没有重新推理，也没有调用裁判 API。

24 条 Holdout V3 候选已写入 `data/evaluation/engineering_eval_holdout_v3_draft.json`。按要求每条状态仍为 `draft_for_review`，因此它是“冻结前候选内容”，不是已获批准的正式 frozen evaluation。必须完成人工技术/泄漏复核并生成独立 frozen 文件与 manifest 后，才允许生成新版训练数据；这一顺序解决了“先设计并冻结”与“候选状态先设为 draft_for_review”的阶段差异。

## 2. baseline_adapter_v1 归档摘要

| 项目 | 归档值 |
| --- | --- |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` |
| 训练配置 revision | 未显式设置（`null`，默认 revision 解析） |
| 归档时本机可解析 snapshot | `7ae557604adf67be50417f59c2c2f167def9a775` |
| revision 边界 | 现存 V1 产物不能证明该 snapshot 就是训练时精确 revision |
| Adapter SHA-256 | `466056998603a6da5c4a7d0aa8209ad3ddd1c1ca3c4e6ee32e41cd889bf60261` |
| 训练集 | 285 条，SHA-256 `b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d` |
| 训练配置 SHA-256 | `0caa87d47e16d173401cfb354572605f5d5687b9ad77b500ad55a9f6a78b435d` |
| SFT/LoRA | rank 8，alpha 16，dropout 0.05，targets=`q/k/v/o_proj` |
| 训练 | seed 42，cutoff 512，batch 1，grad accumulation 8，LR 2e-4，2 epoch，72 steps |
| 旧验证 | 未执行；eval loss、best checkpoint 与 early stopping 均无 |
| V2 final manifest | `reports/v2_0_3/final/final_evaluation_manifest.json`，状态 `final_evaluation_frozen` |

V2 Primary Holdout 的偏好为 Base/LoRA/tie/uncertain=`4/14/11/3`。四维均值为：Base technical/instruction/evidence/clarity=`0.21875/0.5/0.15625/0.8125`；LoRA=`0.65625/0.75/0.40625/1.0625`。重大事实错误 Base 24/32（75.0%），LoRA 14/32（43.75%）。

生成行为方面，Base 的 EOS/触顶/严重重复/generation_complete 为 84.375%/15.625%/28.125%/68.75%，平均 472.28125 tokens；LoRA 为 100%/0%/0%/100%，平均 111.75 tokens。`generation_complete` 只表示非错误、非空、未触顶且无严重重复，不表示技术正确。

## 3. 当前 LoRA 具体改善了什么

在冻结的 32 条 V2 Primary Holdout 和当前模型裁判协议范围内，LoRA 得到更多 preference（14 对 4），技术正确性和证据边界均值更高，重大事实错误更少。它最明确的行为改善是消除了当前样本中的触顶与严重重复，输出明显更短且全部满足 generation_complete。配对 bootstrap 中 technical correctness、evidence boundary 和 major factual error rate 的区间未包含 0，但这只描述当前样本与协议。

## 4. 当前 LoRA 仍然差在哪里

LoRA 的绝对技术正确性均值仍只有 0.65625/3，重大事实错误仍有 14/32；`both_low_technical`、instruction failure 和 evidence-boundary failure 在 Bad Case 中仍普遍出现。部分回答过短，遗漏诊断链、关键条件或格式要求。instruction completion 与 clarity 的配对区间包含 0，不能排除无差异；前两裁判 preference 一致率仅 46.875%，26/32 进入复裁，3 条仍 uncertain，且没有人工复核。

## 5. 为什么下一步优先改数据

旧训练集只有 285 条，主要是短 instruction/output，几乎没有独立 validation；V2 错误模式集中在多因素证据整合、日志/配置定位、最小验证、拒绝过度归因和结构化遵循，而不只是生成长度。先在相同 0.5B 容量和相近 LoRA 参数下改进数据，E1 才能隔离“数据设计”这一主要变量。直接先调 rank/LR/targets 会把数据、优化器和容量效应混在一起。

新版数据只依据抽象能力目标设计，禁止把 V2 Bad Case 的题面、reference 或裁判 rationale 写入训练集，也禁止对 V2 具体题目换词造题。详细配额、来源和门禁见 `docs/v2_1_training_data_spec.md`。

## 6. 为什么保留 0.5B 实验

E1 与 E0 使用同一模型家族和规模，并尽量保持 rank=8、alpha=16、dropout=0.05、q/k/v/o targets、seed 和 template 一致。它提供成本较低且解释性最强的数据消融：若 E1 改善，可优先归因于新版数据、独立 validation 与固定 checkpoint 规则，而不是参数规模。0.5B 也是资源受限部署的现实候选，不能因增加 1.5B 就跳过。

## 7. 为什么增加 1.5B 实验

E2 与 E1 使用完全相同的数据行、split manifest、seed、LoRA 参数、checkpoint 选择和评测协议，只改变 base model size/revision。若 1.5B 在多因素组合、证据冲突和不过度简略方面持续优于 0.5B，才有证据把剩余瓶颈的一部分归于容量。若 E1/E2 接近，则应优先继续查数据和评测噪声，而不是默认更大模型必胜。

## 8. 必须控制的变量

- E1/E2 使用相同训练/validation 行和 `scenario_family_id` 分组划分，family 改写不得跨 split。
- 固定 seed=42、template=qwen、LoRA rank/alpha/dropout/targets、训练轮数上限、有效 batch、LR（除非 E3 预注册后单独研究）、scheduler、cutoff 与 packing 策略。
- base revision 在训练前显式 pin；记录 tokenizer/chat template hash、数据 hash、split manifest hash、代码 commit 和环境。
- 同时记录 train loss/eval loss；保存 best checkpoint。默认按最小 eval loss 选择，patience=3 次评估、min_delta=0.001，不得看 V3 后改 checkpoint。
- Base/LoRA 公平评测固定 prompt builder、generation config、样本顺序、最大输出、盲化映射和裁判/人工复核协议；行为指标与技术质量分开报告。
- V2 只作历史基准，不用于调参、选 checkpoint 或修补训练答案；V3 是正式冻结后的新版主要泛化测试。

## 9. 为什么 V3 必须在新数据生成前冻结

如果先看到训练样本或训练结果再写 V3，出题者会无意中围绕已知答案、模板和失败样式调整测试，造成选择偏差与泄漏；模型开发也可能反向把 V3 的具体证据链写入训练。先冻结题面、reference、rubric、泄漏等级和 manifest hash，能让新版数据设计与主要泛化测试保持方向独立，并把任何后续变更变成可审计事件。V3 正式开启还必须晚于 checkpoint 选择，避免把它变成 validation。

## 10. V3 draft 设计与验证概况

V3 候选覆盖六领域各 4 条，共 24 条；24 条 input 均非空，日志/配置类 10 条，信息不足 4 条，结构化输出 4 条。leakage 预标为 low 18、medium 6、high 0。题目重点覆盖多因素组合、证据冲突、最小验证与结论边界，不从 V2 具体题目换词。

当前 draft SHA-256 为 `7ec03984c5ad4776bc6ceff7e71b9d1ff93967f0a81fb39475fddbe73bf6bf4f`。验证入口 `scripts/validate_holdout_v3.py` 直接复用现有 V2 validator 的 schema、reference/rubric、score component、内部重复和训练集相似度函数，并额外检查 V2 Coverage/Holdout 近重复、真实训练近邻/V2 ID、技术 reference 自检元数据、V3 配额与状态。当前自动检查 schema/reference/format/rubric/score component 错误均为 0，训练集和 V2 的 ≥0.85 高相似与 0.70～0.85 复核项均为 0，详见 `reports/v2_1/holdout_v3_validation.json` 和 `holdout_v3_similarity_review.csv`。自动相似度只能作为门禁和人工复核线索，不能证明语义独立；正式 freeze 前仍须逐条人工技术与泄漏复核。

## 11. 训练与验证规划

完整数据通过质量门禁后，先按 `scenario_family_id` 分组，再做约 90/10 train/validation 分层划分；同一故障案例的任何改写、正反例或格式变体只能位于一个 split。E1/E2 共用同一 manifest。

训练期每次评估同时保存 train loss、eval loss、global step、LR 和 checkpoint hash，保存 best checkpoint，并用预注册 early stopping/选择规则。最终 Base/LoRA 对比在相同生成条件下运行；V2 只报告历史可比结果，V3 才是 V2.1 主要泛化测试。任何 E3 的 rank、learning rate 或 target modules 实验必须等 E1/E2 完成后再选一个变量族预注册。

## 12. 推荐实施顺序

1. 保持本次 `baseline_adapter_v1` 注册表、旧训练集、V2 数据和 Adapter 只读，并复核归档 hash。
2. 对 24 条 V3 draft 逐条做独立技术复核、自动/人工泄漏复核和格式复核；修订仍在 draft 文件中留痕。
3. 审批 V3 后生成正式 `engineering_eval_holdout_v3.json` 与 freeze manifest，记录 SHA-256；从此禁止按训练结果修改。
4. 按数据规范生成 700～900 条候选，执行 provenance、family 去重、技术双检与 V2/V3 泄漏门禁。
5. 冻结数据和 group split manifest；确认 E1/E2 行级一致，显式 pin 两个 base revision。
6. 先执行 E1，按 eval loss/early stopping 选择 checkpoint；不查看 V3 结果来改训练。
7. 再执行 E2，保持数据、split、LoRA 和评测协议一致，只比较容量。
8. 完成 Base/LoRA 公平盲评，V2 历史报告与 V3 主要结果分开；人工复核 uncertain/重大错误。
9. 只有 E1/E2 结果明确后，才为 E3 选择 rank、learning rate 或 target modules 中一个变量族并重新预注册。

## 13. 当前结论边界

本计划没有证明新版数据会改善模型，也没有证明 1.5B 优于 0.5B。V2 结论只适用于其冻结 32 条 Primary Holdout、生成配置和裁判协议；裁判一致性较弱、无人工复核、子组样本很小。V3 当前仍为 draft_for_review，不能用于报告模型泛化分数。正式 freeze、数据生成、训练、推理和裁判调用都属于后续独立授权阶段。
