# V2.0.3b-2 最终生成配置与完整推理报告

## 1. 为什么采用 768 和 1.05

最终批准配置以 768 tokens 为完整回答保留空间，并使用 1.05 的轻微 repetition penalty 约束先前诊断出的重复模式。未增加 system prompt、采样参数、`no_repeat_ngram_size` 或其他生成约束。

## 2. EOS/PAD 配置

EOS=`<|im_end|>`/`151645`，PAD=`<|endoftext|>`/`151643`；两者均在生成调用中显式传入。

## 3. 为什么不再使用 Holdout 调参

4 条已用于 Smoke/长度诊断的 Holdout 已记录为 generation calibration exposed。最终门禁改用 Coverage 确定性样本；主要 Holdout 政策排除这 4 条，补充政策仍报告全部 36 条。

## 4. 六条 Coverage 校准样本

- `rag_log_006`
- `agent_log_006`
- `lora_log_006`
- `pyenv_log_006`
- `wifi_log_006`
- `general_log_006`

## 5. 十二条门禁结果

最终校准门禁 `final_calibration_20260715T145525Z` 通过；Base/LoRA 各 6 条全部成功，错误与空响应均为 0，Prompt SHA 和公平性检查通过。冻结生成配置 SHA-256 为 `0998c5070dfa04cf60da370d8e20a1e154b1233672cdb7a450dfb8127ffd0352`。

## 6. EOS/max token/重复统计

门禁 Base/LoRA：`{'eos': 6, 'max_new_tokens': 0, 'error': 0}` / `{'eos': 6, 'max_new_tokens': 0, 'error': 0}`，重复检测为 `[]`。
完整推理 Base：`{'eos': 91, 'max_new_tokens': 5, 'error': 0}`；LoRA：`{'eos': 95, 'max_new_tokens': 1, 'error': 0}`。
冻结后只读重复检测数量：`{'base_coverage': 8, 'base_holdout': 12, 'lora_coverage': 1, 'lora_holdout': 0}`。触顶分类：`{'base_holdout': [{'sample_id': 'holdout_rag_005', 'classification': 'repetitive_generation'}, {'sample_id': 'holdout_lora_003', 'classification': 'repetitive_generation'}, {'sample_id': 'holdout_pyenv_003', 'classification': 'repetitive_generation'}, {'sample_id': 'holdout_pyenv_005', 'classification': 'repetitive_generation'}, {'sample_id': 'holdout_wifi_003', 'classification': 'coherent_but_truncated'}], 'lora_coverage': [{'sample_id': 'pyenv_context_004', 'classification': 'repetitive_generation'}]}`。该统计描述生成行为，不是效果评分。

## 7. 完整 192 条推理完整性

Base Coverage/Holdout 为 60/36，LoRA Coverage/Holdout 为 60/36，共 192 条；Base 成功/错误=96/0，LoRA=96/0，空响应 0。完整推理墙钟耗时 1175.512 秒，峰值 CUDA 已分配显存 1033617408 bytes。

## 8. 公平性检查

Coverage 与 Holdout 均通过；样本数量/顺序、Prompt SHA、生成配置、tokenizer/template、dtype/device、离线合同与 Adapter 加载边界一致。未执行效果比较。

## 9. 四个结果文件 SHA-256

- `base_coverage.jsonl`：`1be4edd1b1614e3364ceb68588e035e968fd124be4c7e969c99122eea795809e`
- `base_holdout.jsonl`：`acbd2a100b236885b5d73431247b84077a6f678cb983f2a3e807c9dfe291468c`
- `lora_coverage.jsonl`：`b0e0936bf943c752ed57da82508438f747080410d0a2b059ba9795158fcb953e`
- `lora_holdout.jsonl`：`21de0926f391a6d11f88d327003a8e67389c7cd96ba4549b64fb2d7965ba7ffc`

## 10. 原始结果冻结状态

状态为 `raw_outputs_frozen_before_scoring`。盲化文件与 mapping 已生成；mapping 独立保存。Manifest 冻结时间为 `2026-07-15T15:19:24.347274+00:00`。

## 11. Holdout 32 条主要指标与 36 条补充指标政策

`primary_holdout_policy=untouched_32_samples`：排除 `['holdout_rag_001', 'holdout_agent_001', 'holdout_lora_001', 'holdout_wifi_001']` 后的 32 条；`secondary_holdout_policy=all_36_samples`：全部 36 条。暴露样本仍可生成和评分，但不能单独支撑主要泛化结论。

## 12. 是否可进入 V2.0.3c

原始输出已按 `raw_outputs_frozen_before_scoring` 冻结，可以进入 V2.0.3c 的规则评分与盲化人工评分。本报告不包含效果判断、技术得分、胜率或提升结论。
