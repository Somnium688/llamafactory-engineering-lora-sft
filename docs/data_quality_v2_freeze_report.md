# Data Quality V2 数据冻结报告

## 冻结结论

Data Quality V2 已冻结为 candidate 277 条、train 249 条、内部 validation 28 条。277 条是质量审查后的最终结果，不再为了早期 270～275 建议范围删除合格样本。scenario family 完全隔离，Holdout V3 高相似泄漏为 0。

## 数据用途边界

- train 用于 LoRA/SFT 参数更新。
- validation 只用于训练过程观察、eval loss 和 best checkpoint 选择，不进入训练。
- Holdout V3 不参与训练、调参或 checkpoint 选择，只保留为最终独立评测资产。
- 本次没有执行训练、推理或外部 API 调用。

## 冻结哈希

- candidate：`537fec23217b35dedffe33a9b75d6a8d57157023e93703db76e335227ed476b6`
- train：`d10ed9c9525abbb28954312e85707828b3f4ad4d10a5abf5dfe4838427573be7`
- validation：`0ca6614fef3688a361bcad11dea589c43046dad78cb008a122b724afc0bf2fa2`
- 原 V1：`b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d`
- Holdout V3：`dc6ff075a7af595bf507fd5ae22f7e4ffe46376c3a2e1c1766b2f11723886435`

## 公开路径脱敏附记

冻结后的公开仓库整理仅替换 `source_reference` 与构造期 provenance 中的个人绝对路径；`instruction`、`input`、`output`、sample ID、scenario family 和 249/28 split 均未改变，也没有重新训练或评测。旧/新文件哈希和替换规则登记在 `reports/data_quality_v2/path_sanitization_manifest.json`。上表 candidate/train/validation 已更新为脱敏后的文件级 SHA-256；原始冻结哈希仍保留在该脱敏 manifest 中。

## 不可静默修改声明

冻结后不得静默修改任何样本正文、元数据、scenario family 或 split。任何变化都必须产生新的数据版本、重新执行泄漏与隔离检查，并生成新的 manifest；不得覆盖本次冻结记录。

## Git 冻结建议

- 当前分支：`exp/data-quality-v2`
- 当前 HEAD：`5a738575eb183aa33157a22087b7ed7e1b67a2a0`
- `git diff --check`：通过
- submodule：`cabe59a343c89e343dd731798ea21f6fdf9989ca LLaMA-Factory (v0.9.5-8-gcabe59a3)`
- 推荐 commit message：`feat: freeze data quality v2 train validation split`

建议只按白名单逐项暂存，不使用 `git add .`。核心冻结文件：

- `configs/qwen25_05b_lora_sft_v2.yaml`
- `data/dataset_info.json`
- `data/v2_1/engineering_train_v2_candidate.json`
- `data/v2_1/engineering_train_v2.json`
- `data/v2_1/engineering_validation_v2.json`
- `docs/data_quality_v2_final_dataset_report.md`
- `docs/data_quality_v2_family_consistency_check.md`
- `docs/data_quality_v2_freeze_report.md`
- `docs/data_quality_v2_training_plan.md`
- `reports/data_quality_v2/data_construction_change_log.csv`
- `reports/data_quality_v2/data_v2_manifest.json`
- `reports/data_quality_v2/data_v2_freeze_manifest.json`
- `reports/data_quality_v2/family_consistency_check.json`
- `reports/data_quality_v2/final_candidate_validation.json`
- `reports/data_quality_v2/final_candidate_validation.md`
- `reports/data_quality_v2/final_drop_and_deferred_log.csv`
- `reports/data_quality_v2/high_risk_exclusion_log.csv`
- `reports/data_quality_v2/training_config_diff.json`
- `scripts/build_data_quality_v2_final.py`
- `scripts/freeze_data_quality_v2.py`
- `tests/test_data_quality_v2_final.py`

以下是同一 Data Quality V2 工作链的前置审计追溯文件，可在复核后与冻结提交一起纳入，或单独提交；它们不是 pilot、训练输出或仓库整理文件：

- `docs/DATASET_CARD.md`
- `docs/data_quality_v2_classification_repair_report.md`
- `docs/data_quality_v2_construction_gate_report.md`
- `docs/data_quality_v2_keep_recheck_report.md`
- `reports/data_quality_v2/blueprint_evidence_requirements.csv`
- `reports/data_quality_v2/blueprint_scope_v2.csv`
- `reports/data_quality_v2/drop_review_pack.csv`
- `reports/data_quality_v2/drop_suspect_review.md`
- `reports/data_quality_v2/engineering_train_review.csv`
- `reports/data_quality_v2/engineering_train_review_v2.csv`
- `reports/data_quality_v2/keep_recheck_candidates.csv`
- `reports/data_quality_v2/keep_spotcheck_pack.csv`
- `reports/data_quality_v2/rewrite_review_pack.csv`
- `scripts/build_data_quality_v2_gate_packs.py`

本阶段没有执行 `git add`、commit、tag 或 push。
