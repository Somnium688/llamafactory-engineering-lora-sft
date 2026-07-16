# Project File Index

## 当前正式资产

- V1 正式训练数据：`data/engineering_train.json`（285 条，只读）。
- 历史 Adapter：`outputs/qwen25_05b_lora`，身份名 `baseline_adapter_v1`；以 `reports/v2_1/baseline_registry.json` 为准。
- V2 历史最终评测：`docs/v2_0_3d_3_final_evaluation_report.md` 与 `reports/v2_0_3/final/final_evaluation_manifest.json`。
- V3 冻结评测集：`data/evaluation/engineering_eval_holdout_v3.json` 与同目录 manifest；哈希登记于 `reports/v2_1/evaluation_hash_registry.json`。
- V2.1 简化路线：`docs/v2_1_0_baseline_and_experiment_plan.md`、`docs/v2_1_training_data_spec.md`。

## 状态边界

- `reports/v2_0_3/`、`reports/eval_v2*`、`reports/baseline_v1/` 和 `runs/v2_0_3/` 属于历史证据。
- `data/v2_1/pilot/`、`reports/v2_1/pilot/`、`docs/v2_1_1b_training_data_pilot_report.md` 及对应 `scripts/*training_pilot*` 仅保留代码、blueprint、准备审计或模板；120 条 pilot 未在本审计中执行。
- 仓库盘点和整理建议见 `docs/v2_1_2_repository_inventory_and_cleanup_plan.md` 与 `reports/v2_1/repository_cleanup/`。
- 后续简化主线是：清洗现有训练数据、执行一次 0.5B LoRA/SFT 训练，并对冻结 V3 做三方评测；每一步均需另行明确授权。

## 后续主要入口

- 数据转换/基础重复统计：`scripts/convert_dataset.py`
- 评测 schema 与相似度工具：`scripts/validate_eval_dataset.py`
- V3 泄漏/完整性校验：`scripts/validate_holdout_v3.py`
- Base/LoRA 统一推理底层：`scripts/run_model_inference.py`
- 当前审计复现：`scripts/audit_repository_v2_1.py`

在得到新授权前，不运行 pilot、数据生成、训练或外部裁判入口。
