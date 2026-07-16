# Project File Index

本索引只列最终 LoRA/SFT 主线的保留入口。历史正式证据仍保存在仓库中，但不在这里展开全部中间产物。

## 1. 核心训练数据

- `data/engineering_train.json`：实际用于 V1 LoRA/SFT 的 285 条训练记录。
- `data/dataset_info.json`：LLaMA-Factory 数据集注册与字段映射。
- `data/raw/README.md`：原始 JSONL 的本地放置格式与安全边界。

## 2. 冻结评测数据

- `data/evaluation/engineering_eval_holdout_v2.json`：V2 历史正式 Holdout。
- `data/evaluation/engineering_eval_holdout_v2_manifest.json`：V2 Holdout 身份记录。
- `data/evaluation/engineering_eval_holdout_v3.json`：24 条冻结 Holdout V3。
- `data/evaluation/engineering_eval_holdout_v3_manifest.json`：V3 冻结 manifest。
- `reports/v2_1/evaluation_hash_registry.json`：V3 及关联冻结资产哈希注册表。

## 3. 训练配置和训练入口

- `configs/qwen25_05b_lora_sft.yaml`：Qwen2.5-0.5B-Instruct 的 LoRA/SFT 实际配置。
- `configs/experiments/v2_1_experiments.yaml`：只读实验登记；E1/E2 training gate 保持 closed。
- `scripts/convert_dataset.py`：原始 JSONL 到 LLaMA-Factory JSON 的转换入口。
- `reports/baseline_v1/`：V1 训练配置副本、trainer 状态与结果证据。

## 4. 推理与 Adapter 加载

- `configs/qwen25_05b_lora_infer.yaml`：通过 `adapter_name_or_path` 加载本地 Adapter。
- `scripts/run_model_inference.py`：Base/LoRA 共用推理底层。
- `scripts/run_full_inference_v2_0_3.py`：V2 冻结对照推理入口。
- `reports/v2_1/baseline_registry.json`：`baseline_adapter_v1` 身份和受保护资产登记。

## 5. 评测代码和正式报告

- `src/evaluation/`：prompt、推理契约、规则评分、长度诊断和校准策略。
- `scripts/score_frozen_outputs.py`、`scripts/build_final_evaluation.py`：冻结结果评分与最终聚合。
- `scripts/holdout_v3_review.py`、`scripts/validate_holdout_v3.py`：V3 审核冻结与离线校验。
- `docs/v2_0_3d_3_final_evaluation_report.md`：Base/LoRA 正式结论和局限。
- `reports/v2_0_3/final/final_evaluation_manifest.json`：V2 最终评测 manifest。
- `docs/v2_1_1a_holdout_v3_freeze_report.md`：Holdout V3 冻结结论与边界。

## 6. 核心测试

- `tests/test_inference_v2_0_3.py`：统一推理契约。
- `tests/test_rule_scoring_v2_0_3c.py`：冻结规则评分。
- `tests/test_multi_judge_v2_0_3d_2.py`、`tests/test_final_evaluation_v2_0_3d_3.py`：多裁判与最终聚合。
- `tests/test_holdout_v3.py`、`tests/test_holdout_v3_multi_model_review.py`：V3 校验、审核与冻结边界。
- `tests/test_v2_1_registry.py`：冻结资产注册表一致性。

## 7. README 与截图

- `README.md`：最终项目主线、复现入口、真实结论和局限。
- `docs/images/training_loss.png`：训练 loss 曲线。
- `docs/images/lora_cli_infer.png`：Adapter CLI 加载与推理截图。
- `docs/environment.md`、`docs/lora_interview_technical_note.md`：环境和面试技术说明。

## 8. LLaMA-Factory 固定版本

- `.gitmodules`：子模块地址。
- `LLaMA-Factory/`：固定为 gitlink `cabe59a343c89e343dd731798ea21f6fdf9989ca`。

## 9. 明确不提交的本地文件

- `outputs/`：Adapter 权重、checkpoint、tokenizer、优化器状态与训练日志。
- `runs/`：本地推理运行产物。
- `.venv/`、`.venv-gpu/`：本地 Python 环境。
- `__pycache__/`、`.pytest_cache/`、模型缓存和临时文件。
- API 密钥、原始 API response、外部下载模型与其他敏感或大体积文件。
