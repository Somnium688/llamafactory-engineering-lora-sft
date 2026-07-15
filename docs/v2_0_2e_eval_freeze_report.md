# V2.0.2e 双层评测集冻结报告

## 1. 冻结范围

本次冻结范围包括 `engineering_eval_coverage_v2.json`、`engineering_eval_holdout_v2.json`、两份对应 Manifest、最终人工审核表及评测政策。项目所有者已将 43 条最终审核记录统一批准为 `approved_for_v2_0_3`，两份 Manifest 状态统一为 `frozen_for_v2_0_3_evaluation`。

冻结时间为 `2026-07-15T19:24:08+08:00`。本次没有修改两份评测集、训练集、题目 instruction/input、reference_answer、Rubric 或 leakage 分类，也没有执行训练、模型推理或依赖下载。

## 2. Coverage 定位

Coverage 共 60 条，六个领域各 10 条，仅用于训练领域内知识、排障路径和表达能力诊断。其 leakage 分布为 low=3、medium=34、high=23；其中 high 是该诊断集允许的设计属性，因此 Coverage 不能用于证明未见场景泛化。

## 3. Holdout 定位

Holdout 共 36 条，六个领域各 6 条，是 V2.0.3 Base/LoRA 主要泛化对比集。它在任何 V2.0.3 模型推理前已经冻结，leakage 分布保持 low=24、medium=12、high=0。经复核的 12 条 medium 样本保留 medium 风险，不降级为 low。

## 4. 数据规模与分布

| 数据集 | 样本数 | 领域分布 | 任务分布 | 难度分布 |
| --- | ---: | --- | --- | --- |
| Coverage | 60 | 六领域各 10 | command/config=8，concept=12，context=18，insufficient=6，log=10，structured=6 | easy=18，medium=30，hard=12 |
| Holdout | 36 | 六领域各 6 | command/config=4，concept=4，context=12，insufficient=4，log=8，structured=4 | easy=6，medium=20，hard=10 |

## 5. 泄漏风险

Coverage 的 low/medium/high 为 3/34/23，只能支撑领域内诊断结论。Holdout 的 low/medium/high 为 24/12/0，满足 high=0、medium≤12、low≥24 的冻结门槛。泄漏分类本阶段没有改动。

## 6. 技术审核过程

V2.0.2c 已完成 7 条技术修订：`rag_context_005` 以及 `holdout_rag_004`、`holdout_pyenv_001`、`holdout_pyenv_006`、`holdout_wifi_001`、`holdout_wifi_003`、`holdout_general_005`。最终审核表覆盖这 7 条技术修订和完整 36 条 Holdout，共 43 条，现已全部批准用于 V2.0.3。

本批准不表示数据集是行业标准或完全无误；它表示当前版本经过项目内技术审核并可作为本项目的固定对照输入。

## 7. Rubric 校准过程

Coverage 与 Holdout 合计 382 个 required concepts 已原子化。V2.0.2d 对 37 个 concept 新增 74 条真正同义表达；21 个正例全部命中，21 个反例误命中率为 0。格式解析、reference 自检、forbidden claim 优先级和同义改写规则均已纳入单元测试。

本阶段没有修改任何 Rubric。

## 8. 评分与人工复核政策

- Coverage 与 Holdout 的结果不能合并成一个总分，必须分别报告。
- 自动规则分不是最终效果结论，必须与盲化人工评分和 Bad Case 分析结合。
- Manifest 明确记录 `combine_scores=false`、`rule_score_is_sufficient_alone=false`、`requires_blind_human_review=true`。
- Base 与 LoRA 必须使用相同 Prompt、模板和生成参数，保证对照公平。
- 自动评测报告必须保留格式分与技术内容分的分项结果。

## 9. 最终 SHA-256

| 对象 | SHA-256 |
| --- | --- |
| Coverage 数据 | `4d5e2b810f81d6e338de4bc7b873f53d76cc1d7c73f533b98d3d8ebcfcde6f72` |
| Holdout 数据 | `d27d3408962540204c1b17db17785b82c928276136da838b26966d07b289ed18` |
| Training 数据 | `b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d` |
| Coverage Manifest | `0ab88cc859e018f8624e8ee130bc5728fa0202ae677e4e807ff8f2a498e9dd2c` |
| Holdout Manifest | `079e70c8dcac8147869ddeccebfa12bc5d2b35a09677734310c6467a22264906` |

- 当前 Git commit：`09be5e85f0b44da11781fe4635224a294317505d`
- LLaMA-Factory submodule commit：`cabe59a343c89e343dd731798ea21f6fdf9989ca`

以上 Manifest 哈希是在写入最终状态、批准标识、冻结时间、评测政策和仓库提交记录后计算的。Manifest 不记录自身哈希，以避免递归自引用；最终值固定记录在本报告中。

## 10. 版本变更规则

当前冻结版本不得静默修改。发现明确技术错误时可以建立新的数据版本，并保留变更原因、审核记录和新旧 SHA-256。推理结果不得用于修改当前测试集或 Rubric；如果确需基于结果调整评测集或评分规则，必须创建新的评测数据版本，不能覆盖本冻结版本。

## 11. V2.0.3 输入约束

V2.0.3 只能把本报告所列哈希对应的数据作为评测输入。Base/LoRA 必须共用固定样本顺序、统一 Prompt 构造、相同模板、相同生成参数及相同评分程序。Holdout 已在推理前冻结，任何模型输出都不能反向改变当前测试题、reference_answer、Rubric 或 leakage 分类。

最终验证结果：`python scripts/validate_dual_eval_sets.py` 通过；`python -m unittest` 共 44 项测试全部通过；`python scripts/check_project_structure.py` 为 29/29 通过；`git diff --check` 退出码为 0（仅提示现有 Windows 行尾转换）；`git status --short` 已执行并保留最终工作区清单。

## 12. 当前不包含的能力

本阶段不包含 Base/LoRA 推理结果、模型效果结论、模型训练、权重修改、评测集扩题、跨行业标准认证或单一综合分数。冻结只确认数据版本、审核状态、评分政策和可追溯哈希，不代表任何模型已经优于基座模型。
