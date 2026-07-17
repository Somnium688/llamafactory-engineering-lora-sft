# Data Quality V2 Holdout V3 三方推理公平性报告

结论：`fail`。本报告只验证三方推理条件和输入一致性，不判断技术正确性。

## 评测身份

| model_role | Base | revision | Adapter |
|---|---|---|---|
| `base` | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | `none` |
| `baseline_adapter_v1` | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | `outputs/qwen25_05b_lora` |
| `data_quality_v2_adapter` | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | `outputs/qwen25_05b_lora_data_v2` |

## 公平性检查

| 检查 | 结果 |
|---|---|
| `each_role_has_24_rows` | `True` |
| `evaluation_id_order_matches_frozen_holdout` | `True` |
| `no_duplicate_evaluation_ids` | `True` |
| `prompt_hashes_match_across_roles` | `True` |
| `prompt_hashes_recompute_from_instruction_and_input` | `True` |
| `generation_config_files_identical` | `True` |
| `generation_protocol_hashes_identical` | `True` |
| `base_model_and_revision_identical` | `True` |
| `tokenizer_and_chat_template_identical` | `True` |
| `dtype_device_batch_identical` | `True` |
| `independent_process_ids` | `True` |
| `only_expected_adapter_identity_differs` | `True` |
| `new_adapter_root_is_primary_entry` | `True` |
| `reference_and_rubric_absent_from_raw_schema` | `False` |
| `all_24_holdout_samples_used_without_validation_selection` | `True` |
| `prompt_uses_only_instruction_and_input` | `True` |
| `frozen_asset_hashes_match` | `True` |

## 统一协议

- Generation config SHA-256：`5d3428b847dbf674c492afcb0a2a25e0cad920fe97824eba33bd31adc04c3b62`
- Prompt builder：`src.evaluation.prompt_builder.build_prompt`
- System prompt：无；消息角色仅为 user。
- Prompt 只来自 `instruction` 和 `input`；reference、rubric、leakage review 等字段未进入 prompt 或 raw result schema。
- 生成：`do_sample=False`，`max_new_tokens=768`，`repetition_penalty=1.05`，seed 42。
- temperature/top_p/top_k 未设置，因为冻结协议 `do_sample=false`，三方均不应用采样参数。
- 三方均为 batch size 1、float16、CUDA:0，并使用独立进程。
- 新 Adapter 主入口为根目录；checkpoint-64 只做权重一致性核验，未作为主推理入口。

Holdout V3 全部 24 条按冻结文件原顺序进入三方推理；未使用 validation 选择题目，未修改 Holdout，也未注入训练数据。
