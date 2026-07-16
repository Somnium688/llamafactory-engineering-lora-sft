# V2.1.2 仓库盘点与非破坏性整理计划

## 1. 当前仓库总体状态

本次按非破坏模式盘点了 **326** 个关键条目（279 个文件、47 个目录）。审计排除了 `.git`、虚拟环境、第三方 submodule 普通源码和缓存内部文件，但把缓存目录本身列为候选。当前 HEAD 为 `625fc74dd44406cf5bf78f939d3f765316c88cc3`。

审计开始前已有 25 个文件/目录级工作树变更条目，主要是 V2.1.1b pilot 文件与 `tests/test_holdout_v3_multi_model_review.py` 的既存修改；本次没有覆盖它们。分类计数为：`frozen_core` 73、`active_simplified_path` 43、`historical_evidence` 140、`unused_pipeline_or_template` 55、`redundant_or_superseded` 7、`generated_cache_or_temporary` 5、`unknown_review_required` 3。

## 2. 目录结构概览

- `configs/`：正式实验/LoRA 配置，以及未执行 pilot schema。
- `data/`：只读 V1 训练集、V2/V3 评测资产、历史派生文件和 pilot blueprint。
- `docs/`：阶段报告、V2.1 计划与本审计报告。
- `reports/`：V1/V2/V3 真实证据、冻结 manifest、注册表和 pilot 准备产物。
- `scripts/`、`src/`、`tests/`：可复用核心、历史流水线和未执行 pilot 代码并存。
- `outputs/qwen25_05b_lora/`：受保护 `baseline_adapter_v1`，包含最终 Adapter 与旧 checkpoints。
- `runs/v2_0_3/`：被 Git 忽略但由 manifest 引用的历史原始推理证据。
- `LLaMA-Factory/`：gitlink；普通第三方源码未纳入文件级盘点。

## 3. frozen_core

| 路径 | 类型 | Git | 建议 |
| --- | --- | --- | --- |
| `configs/experiments/v2_1_experiments.yaml` | yaml | tracked | `keep_in_place` |
| `configs/qwen25_05b_lora_infer.yaml` | yaml | tracked | `keep_in_place` |
| `configs/qwen25_05b_lora_sft.yaml` | yaml | tracked | `keep_in_place` |
| `data/engineering_train.json` | json | tracked | `keep_in_place` |
| `data/evaluation/engineering_eval_coverage_v2.json` | json | tracked | `keep_in_place` |
| `data/evaluation/engineering_eval_coverage_v2_manifest.json` | json | tracked | `keep_in_place` |
| `data/evaluation/engineering_eval_holdout_v2.json` | json | tracked | `keep_in_place` |
| `data/evaluation/engineering_eval_holdout_v2_manifest.json` | json | tracked | `keep_in_place` |
| `data/evaluation/engineering_eval_holdout_v3.json` | json | tracked | `keep_in_place` |
| `data/evaluation/engineering_eval_holdout_v3_manifest.json` | json | tracked | `keep_in_place` |
| `docs/v2_0_3d_3_final_evaluation_report.md` | md | tracked | `keep_in_place` |
| `outputs` | directory | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora` | directory | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/adapter_config.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/adapter_model.safetensors` | safetensors | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/added_tokens.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/all_results.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/chat_template.jinja` | jinja | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-50` | directory | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-50/adapter_config.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-50/adapter_model.safetensors` | safetensors | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-50/added_tokens.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-50/chat_template.jinja` | jinja | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-50/merges.txt` | txt | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-50/optimizer.pt` | pt | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-50/README.md` | md | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-50/rng_state.pth` | pth | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-50/scaler.pt` | pt | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-50/scheduler.pt` | pt | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-50/special_tokens_map.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-50/tokenizer.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-50/tokenizer_config.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-50/trainer_state.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-50/training_args.bin` | bin | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-50/vocab.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-72` | directory | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-72/adapter_config.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-72/adapter_model.safetensors` | safetensors | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-72/added_tokens.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-72/chat_template.jinja` | jinja | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-72/merges.txt` | txt | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-72/optimizer.pt` | pt | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-72/README.md` | md | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-72/rng_state.pth` | pth | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-72/scaler.pt` | pt | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-72/scheduler.pt` | pt | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-72/special_tokens_map.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-72/tokenizer.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-72/tokenizer_config.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-72/trainer_state.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-72/training_args.bin` | bin | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/checkpoint-72/vocab.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/merges.txt` | txt | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/README.md` | md | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/special_tokens_map.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/tokenizer.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/tokenizer_config.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/train_results.json` | json | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/trainer_log.jsonl` | jsonl | ignored | `keep_in_place` |
| `outputs/qwen25_05b_lora/trainer_state.json` | json | ignored | `keep_in_place` |
| …另 13 项 | 详见机器清单 | — | — |

V1 训练集、V3 数据、V2 final manifest 与 Adapter 权重均通过注册哈希复算：`all_match=true`。输出目录中的字节重复不能据此授权删除，因为用户明确保护整个 `outputs/qwen25_05b_lora`。

## 4. active_simplified_path

| 路径 | 类型 | Git | 建议 |
| --- | --- | --- | --- |
| `.gitignore` | file | tracked | `keep_in_place` |
| `.gitmodules` | file | tracked | `keep_in_place` |
| `configs` | directory | contains_untracked | `keep_in_place` |
| `configs/data` | directory | contains_untracked | `keep_in_place` |
| `configs/evaluation` | directory | tracked_directory | `keep_in_place` |
| `configs/experiments` | directory | tracked_directory | `keep_in_place` |
| `data` | directory | contains_untracked | `keep_in_place` |
| `data/dataset_info.json` | json | tracked | `keep_in_place` |
| `data/evaluation` | directory | tracked_directory | `keep_in_place` |
| `data/v2_1` | directory | contains_untracked | `keep_in_place` |
| `docs` | directory | contains_untracked | `keep_in_place` |
| `docs/images` | directory | tracked_directory | `keep_in_place` |
| `docs/v2_1_0_baseline_and_experiment_plan.md` | md | tracked | `keep_in_place` |
| `docs/v2_1_training_data_spec.md` | md | tracked | `keep_in_place` |
| `LLaMA-Factory` | directory | tracked_gitlink | `keep_in_place` |
| `README.md` | md | tracked | `keep_in_place` |
| `reports` | directory | contains_untracked | `keep_in_place` |
| `runs` | directory | ignored | `keep_in_place` |
| `scripts` | directory | contains_untracked | `keep_in_place` |
| `scripts/audit_repository_v2_1.py` | py | untracked | `keep_in_place` |
| `scripts/check_project_structure.py` | py | tracked | `keep_in_place` |
| `scripts/convert_dataset.py` | py | tracked | `keep_in_place` |
| `scripts/run_model_inference.py` | py | tracked | `keep_in_place` |
| `scripts/validate_eval_dataset.py` | py | tracked | `keep_in_place` |
| `scripts/validate_holdout_v3.py` | py | tracked | `keep_in_place` |
| `src` | directory | tracked_directory | `keep_in_place` |
| `src/__init__.py` | py | tracked | `keep_in_place` |
| `src/evaluation` | directory | tracked_directory | `keep_in_place` |
| `src/evaluation/__init__.py` | py | tracked | `keep_in_place` |
| `src/evaluation/calibration_policy.py` | py | tracked | `keep_in_place` |
| `src/evaluation/inference_contract.py` | py | tracked | `keep_in_place` |
| `src/evaluation/length_diagnostics.py` | py | tracked | `keep_in_place` |
| `src/evaluation/prompt_builder.py` | py | tracked | `keep_in_place` |
| `src/evaluation/rule_scorer.py` | py | tracked | `keep_in_place` |
| `tests` | directory | contains_untracked | `keep_in_place` |
| `tests/__init__.py` | py | tracked | `keep_in_place` |
| `tests/fixtures` | directory | tracked_directory | `keep_in_place` |
| `tests/fixtures/rubric_paraphrase_cases.json` | json | tracked | `keep_in_place` |
| `tests/test_holdout_v3.py` | py | tracked | `keep_in_place` |
| `tests/test_inference_v2_0_3.py` | py | tracked | `keep_in_place` |
| `tests/test_length_diagnostics.py` | py | tracked | `keep_in_place` |
| `tests/test_rule_scoring_v2_0_3c.py` | py | tracked | `keep_in_place` |
| `tests/test_v2_1_registry.py` | py | tracked | `keep_in_place` |

后续建议把 `scripts/run_model_inference.py` 作为 Base/旧 LoRA/新 LoRA 的统一底层入口；数据转换、评测 schema/泄漏检查分别以 `convert_dataset.py`、`validate_eval_dataset.py` 和 `validate_holdout_v3.py` 为主。

## 5. historical_evidence

| 路径 | 类型 | Git | 建议 |
| --- | --- | --- | --- |
| `data/evaluation/engineering_eval_holdout_v3_draft.json` | json | tracked | `archive_later` |
| `data/evaluation/README.md` | md | tracked | `archive_later` |
| `docs/environment.md` | md | tracked | `archive_later` |
| `docs/eval_v2_final_review.md` | md | tracked | `archive_later` |
| `docs/eval_v2_manual_review.md` | md | tracked | `archive_later` |
| `docs/images/lora_cli_infer.png` | png | tracked | `archive_later` |
| `docs/images/training_loss.png` | png | tracked | `archive_later` |
| `docs/lora_interview_technical_note.md` | md | tracked | `archive_later` |
| `docs/v2_0_1_reproducibility_report.md` | md | tracked | `archive_later` |
| `docs/v2_0_2_eval_dataset_report.md` | md | tracked | `archive_later` |
| `docs/v2_0_2a_technical_review_report.md` | md | tracked | `archive_later` |
| `docs/v2_0_2c_final_review_report.md` | md | tracked | `archive_later` |
| `docs/v2_0_2d_scoring_calibration_report.md` | md | tracked | `archive_later` |
| `docs/v2_0_2e_eval_freeze_report.md` | md | tracked | `archive_later` |
| `docs/v2_0_3a_inference_preflight_report.md` | md | tracked | `archive_later` |
| `docs/v2_0_3b_1_length_diagnostics.md` | md | tracked | `archive_later` |
| `docs/v2_0_3b_2_final_generation_and_inference_report.md` | md | tracked | `archive_later` |
| `docs/v2_0_3b_length_gate_report.md` | md | tracked | `archive_later` |
| `docs/v2_0_3c_human_review_guide.md` | md | tracked | `archive_later` |
| `docs/v2_0_3c_rule_scoring_report.md` | md | tracked | `archive_later` |
| `docs/v2_0_3d_1_model_assisted_blind_review_report.md` | md | tracked | `archive_later` |
| `docs/v2_0_3d_2_manual_spotcheck_guide.md` | md | tracked | `archive_later` |
| `docs/v2_0_3d_2_multi_judge_protocol.md` | md | tracked | `archive_later` |
| `docs/v2_0_3d_2_multi_judge_review_report.md` | md | tracked | `archive_later` |
| `docs/v2_1_1a_holdout_v3_freeze_report.md` | md | tracked | `archive_later` |
| `docs/v2_1_1a_holdout_v3_review_protocol.md` | md | tracked | `archive_later` |
| `docs/v2_baseline_audit.md` | md | tracked | `archive_later` |
| `reports/baseline_v1` | directory | tracked_directory | `archive_later` |
| `reports/baseline_v1/adapter_config.json` | json | tracked | `archive_later` |
| `reports/baseline_v1/all_results.json` | json | tracked | `archive_later` |
| `reports/baseline_v1/environment.json` | json | tracked | `archive_later` |
| `reports/baseline_v1/README.md` | md | tracked | `archive_later` |
| `reports/baseline_v1/train_results.json` | json | tracked | `archive_later` |
| `reports/baseline_v1/trainer_log.jsonl` | jsonl | tracked | `archive_later` |
| `reports/baseline_v1/trainer_state.json` | json | tracked | `archive_later` |
| `reports/eval_v2` | directory | tracked_directory | `archive_later` |
| `reports/eval_v2/dataset_audit.json` | json | tracked | `archive_later` |
| `reports/eval_v2/dataset_audit.md` | md | tracked | `archive_later` |
| `reports/eval_v2/revision_log.csv` | csv | tracked | `archive_later` |
| `reports/eval_v2/similarity_review.csv` | csv | tracked | `archive_later` |
| `reports/eval_v2/technical_review.csv` | csv | tracked | `archive_later` |
| `reports/eval_v2_final` | directory | tracked_directory | `archive_later` |
| `reports/eval_v2_final/coverage_audit.json` | json | tracked | `archive_later` |
| `reports/eval_v2_final/dual_eval_summary.md` | md | tracked | `archive_later` |
| `reports/eval_v2_final/holdout_audit.json` | json | tracked | `archive_later` |
| `reports/eval_v2_final/holdout_similarity_review.csv` | csv | tracked | `archive_later` |
| `reports/eval_v2_final/single_expression_concepts.csv` | csv | tracked | `archive_later` |
| `reports/eval_v2_reviewed` | directory | tracked_directory | `archive_later` |
| `reports/eval_v2_reviewed/dataset_audit.json` | json | tracked | `archive_later` |
| `reports/eval_v2_reviewed/dataset_audit.md` | md | tracked | `archive_later` |
| `reports/v2_0_3` | directory | tracked_directory | `archive_later` |
| `reports/v2_0_3/final` | directory | tracked_directory | `archive_later` |
| `reports/v2_0_3/human_review` | directory | tracked_directory | `archive_later` |
| `reports/v2_0_3/human_review/blind_primary_holdout.html` | html | tracked | `archive_later` |
| `reports/v2_0_3/human_review/manual_spotcheck.html` | html | tracked | `archive_later` |
| `reports/v2_0_3/human_review/manual_spotcheck_candidates.csv` | csv | tracked | `archive_later` |
| `reports/v2_0_3/human_review/manual_spotcheck_template.csv` | csv | tracked | `archive_later` |
| `reports/v2_0_3/human_review/model_assisted_blind_review.csv` | csv | tracked | `archive_later` |
| `reports/v2_0_3/human_review/model_assisted_blind_review.json` | json | tracked | `archive_later` |
| `reports/v2_0_3/human_review/review_template.csv` | csv | tracked | `archive_later` |
| …另 80 项 | 详见机器清单 | — | — |

这些内容不应按“未继续执行”直接删除。`runs/v2_0_3` 虽被 `.gitignore` 忽略，仍由冻结 raw manifest 引用，应原地保留或先做受控离线归档与哈希核验。

## 6. 未执行 pipeline 和模板

| 路径 | 类型 | Git | 建议 |
| --- | --- | --- | --- |
| `configs/data/v2_1_pilot_candidate.schema.json` | json | untracked | `mark_as_not_executed` |
| `configs/evaluation/external_judges.example.json` | json | tracked | `mark_as_not_executed` |
| `configs/evaluation/generation_v2_0_3.json` | json | tracked | `mark_as_not_executed` |
| `configs/evaluation/holdout_v3_judges.example.json` | json | tracked | `mark_as_not_executed` |
| `data/v2_1/pilot` | directory | contains_untracked | `mark_as_not_executed` |
| `data/v2_1/pilot/pilot_generation_blueprint.json` | json | untracked | `mark_as_not_executed` |
| `docs/v2_1_1b_training_data_pilot_report.md` | md | untracked | `mark_as_not_executed` |
| `reports/v2_1/pilot` | directory | contains_untracked | `mark_as_not_executed` |
| `reports/v2_1/pilot/generation_input_audit.json` | json | untracked | `mark_as_not_executed` |
| `scripts/build_blind_pairs.py` | py | tracked | `keep_as_optional_code` |
| `scripts/build_blind_review_app.py` | py | tracked | `keep_as_optional_code` |
| `scripts/build_codex_review_input_v2_1.py` | py | untracked | `keep_as_optional_code` |
| `scripts/build_dual_eval_sets.py` | py | tracked | `keep_as_optional_code` |
| `scripts/build_eval_dataset.py` | py | tracked | `keep_as_optional_code` |
| `scripts/build_eval_view.py` | py | tracked | `keep_as_optional_code` |
| `scripts/build_external_judge_input.py` | py | tracked | `keep_as_optional_code` |
| `scripts/build_final_evaluation.py` | py | tracked | `keep_as_optional_code` |
| `scripts/build_manual_spotcheck_page.py` | py | tracked | `keep_as_optional_code` |
| `scripts/build_v2_0_2a_review.py` | py | tracked | `keep_as_optional_code` |
| `scripts/check_inference_fairness.py` | py | tracked | `keep_as_optional_code` |
| `scripts/collect_environment.py` | py | tracked | `keep_as_optional_code` |
| `scripts/compare_blind_judges.py` | py | tracked | `keep_as_optional_code` |
| `scripts/compare_rule_scores.py` | py | tracked | `keep_as_optional_code` |
| `scripts/diagnose_full_inference_repetition.py` | py | tracked | `keep_as_optional_code` |
| `scripts/diagnose_length_gate.py` | py | tracked | `keep_as_optional_code` |
| `scripts/finalize_training_pilot_v2_1.py` | py | untracked | `keep_as_optional_code` |
| `scripts/freeze_raw_inference.py` | py | tracked | `keep_as_optional_code` |
| `scripts/holdout_v3_review.py` | py | tracked | `keep_as_optional_code` |
| `scripts/import_human_review.py` | py | tracked | `keep_as_optional_code` |
| `scripts/multi_judge_common.py` | py | tracked | `keep_as_optional_code` |
| `scripts/preflight_v2_0_3.py` | py | tracked | `keep_as_optional_code` |
| `scripts/prepare_training_pilot_v2_1.py` | py | untracked | `keep_as_optional_code` |
| `scripts/resolve_multi_judge_results.py` | py | tracked | `keep_as_optional_code` |
| `scripts/run_blind_adjudication.py` | py | tracked | `keep_as_optional_code` |
| `scripts/run_external_blind_judge.py` | py | tracked | `keep_as_optional_code` |
| `scripts/run_external_judge_smoke.py` | py | tracked | `keep_as_optional_code` |
| `scripts/run_final_calibration_gate_v2_0_3.py` | py | tracked | `keep_as_optional_code` |
| `scripts/run_full_inference_v2_0_3.py` | py | tracked | `keep_as_optional_code` |
| `scripts/run_length_gate_v2_0_3.py` | py | tracked | `keep_as_optional_code` |
| `scripts/run_smoke_test_v2_0_3.py` | py | tracked | `keep_as_optional_code` |
| `scripts/run_training_pilot_generation_v2_1.py` | py | untracked | `keep_as_optional_code` |
| `scripts/run_training_pilot_reviewer_v2_1.py` | py | untracked | `keep_as_optional_code` |
| `scripts/run_training_pilot_smoke_v2_1.py` | py | untracked | `keep_as_optional_code` |
| `scripts/score_frozen_outputs.py` | py | tracked | `keep_as_optional_code` |
| `scripts/training_pilot_common_v2_1.py` | py | untracked | `keep_as_optional_code` |
| `scripts/unblind_multi_judge_results.py` | py | tracked | `keep_as_optional_code` |
| `scripts/validate_dual_eval_sets.py` | py | tracked | `keep_as_optional_code` |
| `scripts/validate_training_pilot_v2_1.py` | py | untracked | `keep_as_optional_code` |
| `tests/test_dual_eval_sets.py` | py | tracked | `mark_as_not_executed` |
| `tests/test_eval_dataset.py` | py | tracked | `mark_as_not_executed` |
| `tests/test_final_calibration_v2_0_3.py` | py | tracked | `mark_as_not_executed` |
| `tests/test_final_evaluation_v2_0_3d_3.py` | py | tracked | `mark_as_not_executed` |
| `tests/test_holdout_v3_multi_model_review.py` | py | tracked | `mark_as_not_executed` |
| `tests/test_multi_judge_v2_0_3d_2.py` | py | tracked | `mark_as_not_executed` |
| `tests/test_training_pilot_v2_1.py` | py | untracked | `mark_as_not_executed` |

V2.1.1b 的 schema、blueprint、准备审计、生成/审核/finalizer 代码和报告模板存在，但报告首段明确声明尚未完成外部 smoke、120 条生成、审核和 finalization。本次没有运行这些入口，也没有把 template/blueprint 解释为真实训练数据。

## 7. 重复或已被替代文件

共发现 17 组精确 SHA-256 重复和 7 个 superseded 条目。重复主要来自 Adapter/checkpoint tokenizer/config、`reports/baseline_v1` 的小型证据副本、两份历史 similarity CSV，以及裁判输入的有意同源副本。受保护 Adapter 组只记录、不建议删除；真正可整理项必须逐组核对引用后由用户确认。

文件名含 `final` 的报告不止一个，但当前权威结论唯一指向 `docs/v2_0_3d_3_final_evaluation_report.md` 和 `reports/v2_0_3/final/final_evaluation_manifest.json`；较早的 `eval_v2_final`、`v2_0_2c_final` 等是阶段证据。

## 8. 可安全清理的缓存和临时文件

发现 5 个目录级候选：`runs/v2_0_3/smoke_20260715T133612Z`, `scripts/__pycache__`, `src/__pycache__`, `src/evaluation/__pycache__`, `tests/__pycache__`。它们总是“确认后可删”，本次没有删除。`runs/v2_0_3` 的非空推理目录不是缓存候选。

## 9. 状态不明确的文件

| 路径 | 类型 | Git | 建议 |
| --- | --- | --- | --- |
| `.agents` | directory | untracked_or_local | `manual_review_required` |
| `data/raw` | directory | tracked_directory | `manual_review_required` |
| `data/raw/README.md` | md | tracked | `manual_review_required` |

`data/raw/README.md` 仅描述预留来源目录；`.agents` 是空的本地元数据目录。二者均缺少当前执行链引用，建议人工确认归属，不自动删除。

## 10. Git 与 submodule 检查

- `git status --short`：审计前存在既存修改/未跟踪 pilot 文件；本审计新增产物另计。
- `git diff --check`：审计前通过（仅有 Git 的 LF→CRLF 提示，不是 whitespace error）。
- 被 Git 跟踪的 ≥1 MB 普通文件：0 个；被跟踪的 `outputs`/checkpoint/模型权重：0 个。
- `outputs/`、`runs/`、权重后缀已被 `.gitignore` 覆盖；关键小型 registries/manifests 当前受 Git 跟踪。
- LLaMA-Factory：期望 `cabe59a343c89e343dd731798ea21f6fdf9989ca`，实际 `cabe59a343c89e343dd731798ea21f6fdf9989ca`，状态 `normal`。父仓库 gitlink 匹配，直接 worktree 检查结果 clean=true。
- 未发现除 LLaMA-Factory 外的嵌套 `.git`/gitlink。

## 11. 绝对路径与失效引用

自动文本扫描得到 3 个绝对路径字面量和 27 个不存在的仓库相对路径字面量。绝对路径来自训练/评测题面、测试夹具、脱敏环境示例或历史 HTML，不构成运行默认值；详见候选 JSON 的 `absolute_path_literals`。所有当前核心脚本默认路径都从 `Path(__file__)` 推导项目根，未发现绑定当前旧电脑的运行配置。

不存在路径中包含历史文档中的旧规划、未来 split manifest、可选 raw 输入、评测题面和模型输出中的示例；它们不等同于当前活动执行链的失效依赖。逐项分类记录在 `missing_path_references`，后续改执行入口前仍应复核。

## 12. 推荐的最终目录结构

```text
configs/
  experiments/
data/
  evaluation/
  v2_1/
docs/
reports/
  v2_0_3/
  v2_1/
scripts/
src/
tests/
outputs/
```

保持现有主结构即可，不建议批量迁移。历史内容可等确认后在原阶段目录增加 README/INDEX；pilot 文件宜标记 `NOT_EXECUTED`，而不是移动伪装成结果。

## 13. 推荐的实际整理操作清单

1. 经确认后仅清除 Python cache 与空的中断 smoke 目录。
2. 给 V2.1 pilot 目录增加“代码保留、默认不执行、报告为模板”的醒目标记。
3. 在 README/项目索引明确权威 V2 final、冻结 V3、旧 Adapter 和简化入口。
4. 对 superseded 数据派生文件和重复 CSV 做逐项引用确认，再决定原地保留、阶段归档或删除。
5. 保持 `runs/v2_0_3` 与 frozen manifest 的引用一致；如归档，先生成归档 manifest 和复算哈希。
6. 不触碰 `data/engineering_train.json`、V2/V3 frozen assets 或 `outputs/qwen25_05b_lora`。

## 14. 需要用户确认的操作

删除任何 cache/temp、删除或归档 superseded/duplicate、移动历史报告、压缩/迁移 raw inference runs、精简旧 checkpoints、修改 `.gitignore`、重命名带 `final` 的历史报告，均需用户明确确认。尤其不能因 checkpoint 文件字节重复而绕过整个 Adapter 目录的保护约束。

## 15. 非破坏性声明

本阶段只新增审计生成器、三份机器清单、本报告和项目索引；没有删除、移动、重命名或覆盖任何既有关键文件，没有修改 285 条训练集、LoRA 配置或 V2/V3 题目，没有生成新增训练数据，没有运行模型训练/推理/pilot，也没有调用外部 API。实际整理在此停止，等待下一步指令。
