# Data Quality V2 数据冻结报告

## 冻结结论

Data Quality V2 已冻结为 candidate 277 条、train 249 条、内部 validation 28 条。277 条是质量审查后的最终结果，不再为了早期 270～275 建议范围删除合格样本。scenario family 完全隔离，Holdout V3 高相似泄漏为 0。

## 数据用途边界

- train 用于 LoRA/SFT 参数更新。
- validation 只用于训练过程观察、eval loss 和 best checkpoint 选择，不进入训练。
- Holdout V3 不参与训练、调参或 checkpoint 选择，只保留为最终独立评测资产。
- 本次没有执行训练、推理或外部 API 调用。

## 冻结哈希

- candidate：`f9aa868efedd9bbb7d75ab18cdf6154be1882ed1ba40aa15400d618164bcfc48`
- train：`24bb0a5d566b55fd189bc1ab2f568203d2dd775532ec8fb7f57dd0e085dbfa48`
- validation：`e8f8d882b6905111453785a5b2c2e890409b7b6e9069a1b05d36e5c97384fce3`
- 原 V1：`b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d`
- Holdout V3：`dc6ff075a7af595bf507fd5ae22f7e4ffe46376c3a2e1c1766b2f11723886435`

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
