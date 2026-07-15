# Evaluation datasets

本目录保存历史评测基线与 V2 固定测试集的说明。测试数据不得参与训练、超参数选择、提示词调优或其他会造成测试集污染的过程。

## V1 历史基线

- `../engineering_eval.json` 是 V1 历史评测集，SHA-256 为 `271d5a403c8b4b0c2b56e56472cedade38ac1f58ff89e439d110829eae0d5795`。
- `../engineering_eval_with_keywords.json` 是同一批 50 条样本的关键词增强视图，SHA-256 为 `e47206e9050756b871ba7bcf1db7c6e3b04a709134434a1b7b5c2bddb8c9120e`。
- 两个文件的 `instruction/input/output` 逐条相同，不能计为两套独立测试集。
- V1 存在语义近重复、上下文不足和关键词规则未校准等问题，仅作为历史基线保留；两个原文件保持不变。

## V2 固定测试集

- `engineering_test_v2.json`：包含 rubric 的 60 条金标准数据。
- `engineering_test_v2_alpaca.json`：仅用于兼容推理接口的简化视图，`output` 来自 `reference_answer`。
- `engineering_test_v2_manifest.json`：记录版本、分布、状态和文件哈希。

V2 用于后续 Base/LoRA 在相同提示词、模型版本和生成参数下的固定对照。当前状态是 `draft_for_manual_review`，在逐条人工审核完成前不得用于产生最终评测结论。
