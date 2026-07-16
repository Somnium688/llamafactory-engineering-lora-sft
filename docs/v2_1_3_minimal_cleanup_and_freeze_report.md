# V2.1.3 最小整理与冻结建议

## 1. 执行范围与结论

本次只清理已确认无长期价值的 Python 缓存、增加 V2.1.1b pilot 的 `NOT_EXECUTED` 说明、补齐项目索引中的后续简化主线，并检查冻结完整性。没有运行数据清洗、数据生成、外部 API、模型训练、推理或评测，也没有执行 Git 暂存、提交、分支创建或切换。

当前内容完整性适合进入“人工检查白名单并提交”的冻结准备阶段，但工作树仍包含未跟踪文件和一个既存测试修改，因此**不建议直接从当前 dirty worktree 创建 `v2.1-simplified-final` 分支**。应先由用户确认白名单和 gate 语义、完成一次明确提交，再创建该分支。

## 2. 实际删除的缓存

删除前逐个递归检查，四个目录只包含 `.pyc`，未发现源码、配置、数据或其他非缓存文件。

| 目录 | 文件数 | 字节数 | 结果 |
| --- | ---: | ---: | --- |
| `scripts/__pycache__` | 45 | 1,181,518 | 已删除 |
| `src/__pycache__` | 1 | 210 | 已删除 |
| `src/evaluation/__pycache__` | 6 | 46,138 | 已删除 |
| `tests/__pycache__` | 13 | 233,695 | 已删除 |
| **合计** | **65** | **1,461,561** | **已删除** |

这些目录受 `.gitignore` 覆盖，删除没有产生待提交的 Git 文件变更。

## 3. 中断 smoke 目录

`runs/v2_0_3/smoke_20260715T133612Z` 当前为空，且不是 frozen raw inference manifest 所登记的正式非空推理目录。但它仍被以下审计资产明确引用：

- `scripts/audit_repository_v2_1.py`：将其列为 cache/temp 候选；
- `reports/v2_1/repository_cleanup/repository_inventory.json`；
- `reports/v2_1/repository_cleanup/redundant_and_cleanup_candidates.json`；
- `docs/v2_1_2_repository_inventory_and_cleanup_plan.md`。

因此它没有同时满足“未被任何脚本或正式报告引用”的删除条件，本次**保留未删除**。它仍是空目录、位于被 Git 忽略的 `runs/` 下，不属于推荐提交内容。

## 4. Pilot 状态说明

新增：

- `data/v2_1/pilot/README.md`
- `reports/v2_1/pilot/README.md`

两份 README 均明确声明：V2.1.1b 的 Schema、Blueprint、生成器、Reviewer、Finalizer 和测试代码已搭建；真实外部 API smoke、120 条候选生成、Reviewer 审核和 Finalization 未执行；不存在可用于训练的 120 条正式 pilot 数据；模板报告、blueprint 和准备审计不能解释为真实结果；恢复路线必须重新获得用户授权。

`docs/v2_1_1b_training_data_pilot_report.md` 原顶部已经明确说明“等待外部 smoke、120 条生成、独立模型审核、静态验收与边界复核”和“当前文件是报告模板，不代表试制已经执行”，语义等价且足够醒目，因此没有重复添加第二段状态块。

`docs/PROJECT_FILE_INDEX.md` 原有只读 V1、受保护 Adapter、历史 V2、冻结 V3 和未执行 pilot 说明；本次只补充后续主线为“清洗现有训练数据、一次 0.5B LoRA/SFT 训练、冻结 V3 三方评测”，并注明每一步均需另行授权。

## 5. 明确未处理的历史资产

以下内容完全未处理：

- 140 项 `historical_evidence`；
- 17 组精确重复文件；
- `outputs/qwen25_05b_lora` 及其旧 checkpoints；
- `runs/v2_0_3` 中所有非空正式推理、校准与 smoke 证据；
- 55 项 `unused_pipeline_or_template` 中的代码；
- 原 285 条训练数据、V2/V3 评测数据、冻结 manifest/registry；
- LLaMA-Factory submodule 和历史评测脚本。

审计清单和 V2.1.2 报告保留为“实际整理前”的快照，没有为了反映缓存删除而重写历史盘点结论。

## 6. 冻结完整性复核

| 资产 | 整理前 SHA-256 | 整理后 SHA-256 | 结果 |
| --- | --- | --- | --- |
| `data/engineering_train.json` | `b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d` | `b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d` | 不变 |
| `data/evaluation/engineering_eval_holdout_v3.json` | `dc6ff075a7af595bf507fd5ae22f7e4ffe46376c3a2e1c1766b2f11723886435` | `dc6ff075a7af595bf507fd5ae22f7e4ffe46376c3a2e1c1766b2f11723886435` | 不变 |
| `data/evaluation/engineering_eval_holdout_v3_manifest.json` | `9d268692ff40317d9d0289e8f26218ff2e8ff4c0eaad4c79d67ef2a421ad56ba` | `9d268692ff40317d9d0289e8f26218ff2e8ff4c0eaad4c79d67ef2a421ad56ba` | 不变 |
| `reports/v2_0_3/final/final_evaluation_manifest.json` | `103ac43a3e20cf7ae3b2585e03765d462198637ef3e56ca685709e6478ec0db9` | `103ac43a3e20cf7ae3b2585e03765d462198637ef3e56ca685709e6478ec0db9` | 不变 |
| `outputs/qwen25_05b_lora/adapter_model.safetensors` | `466056998603a6da5c4a7d0aa8209ad3ddd1c1ca3c4e6ee32e41cd889bf60261` | `466056998603a6da5c4a7d0aa8209ad3ddd1c1ca3c4e6ee32e41cd889bf60261` | 不变 |

LLaMA-Factory 整理前后均为 `cabe59a343c89e343dd731798ea21f6fdf9989ca`，与父仓库 gitlink 一致。

## 7. 当前 Git 变更分类

整理完成时的 `git status --short --untracked-files=all`：

```text
 M tests/test_holdout_v3_multi_model_review.py
?? configs/data/v2_1_pilot_candidate.schema.json
?? data/v2_1/pilot/README.md
?? data/v2_1/pilot/pilot_generation_blueprint.json
?? docs/PROJECT_FILE_INDEX.md
?? docs/v2_1_1b_training_data_pilot_report.md
?? docs/v2_1_2_repository_inventory_and_cleanup_plan.md
?? docs/v2_1_3_minimal_cleanup_and_freeze_report.md
?? reports/v2_1/pilot/README.md
?? reports/v2_1/pilot/generation_input_audit.json
?? reports/v2_1/repository_cleanup/core_assets_registry.json
?? reports/v2_1/repository_cleanup/redundant_and_cleanup_candidates.json
?? reports/v2_1/repository_cleanup/repository_inventory.json
?? scripts/audit_repository_v2_1.py
?? scripts/build_codex_review_input_v2_1.py
?? scripts/finalize_training_pilot_v2_1.py
?? scripts/prepare_training_pilot_v2_1.py
?? scripts/run_training_pilot_generation_v2_1.py
?? scripts/run_training_pilot_reviewer_v2_1.py
?? scripts/run_training_pilot_smoke_v2_1.py
?? scripts/training_pilot_common_v2_1.py
?? scripts/validate_training_pilot_v2_1.py
?? tests/test_training_pilot_v2_1.py
```

`git diff --check` 通过；只有既存测试文件的 LF→CRLF 提示，没有 whitespace error。

### 7.1 V2.1 规划与 V3 冻结文件

V2.1 计划、V3 数据、manifest 和 registries 当前均为 tracked-clean，没有待提交内容。现有 tracked 修改 `tests/test_holdout_v3_multi_model_review.py` 属于整理前已有的 V3/pilot gate 测试调整：它将当前 pilot generation gate 的预期从 closed 改为 open，同时保持 E1/E2 training gates closed。本次没有修改该文件；提交前应确认这是预期的“代码可用但默认不执行”语义。

### 7.2 V2.1.1b pilot 代码、测试、Schema、Blueprint 和模板

- `configs/data/v2_1_pilot_candidate.schema.json`
- `data/v2_1/pilot/pilot_generation_blueprint.json`
- `docs/v2_1_1b_training_data_pilot_report.md`
- `reports/v2_1/pilot/generation_input_audit.json`
- `scripts/build_codex_review_input_v2_1.py`
- `scripts/finalize_training_pilot_v2_1.py`
- `scripts/prepare_training_pilot_v2_1.py`
- `scripts/run_training_pilot_generation_v2_1.py`
- `scripts/run_training_pilot_reviewer_v2_1.py`
- `scripts/run_training_pilot_smoke_v2_1.py`
- `scripts/training_pilot_common_v2_1.py`
- `scripts/validate_training_pilot_v2_1.py`
- `tests/test_training_pilot_v2_1.py`

以上是未跟踪的代码、模板或准备产物，不包含真实 120 条 API 输出。

### 7.3 本次仓库审计文件

- `docs/PROJECT_FILE_INDEX.md`
- `docs/v2_1_2_repository_inventory_and_cleanup_plan.md`
- `reports/v2_1/repository_cleanup/core_assets_registry.json`
- `reports/v2_1/repository_cleanup/redundant_and_cleanup_candidates.json`
- `reports/v2_1/repository_cleanup/repository_inventory.json`
- `scripts/audit_repository_v2_1.py`
- `docs/v2_1_3_minimal_cleanup_and_freeze_report.md`

### 7.4 本次新增的 NOT_EXECUTED 说明

- `data/v2_1/pilot/README.md`
- `reports/v2_1/pilot/README.md`
- `docs/PROJECT_FILE_INDEX.md` 中新增的后续主线说明。

### 7.5 其他无法确定来源的修改

没有未分类文件。唯一非本次新增的 tracked 修改是前述 `tests/test_holdout_v3_multi_model_review.py`，其差异和来源边界已单独记录。

## 8. 敏感信息、大文件与残留检查

- 没有发现真实 API Key、token、密码或隐私信息。
- 两处 `sk-...` 命中均为单元测试假值：`sk-test-secret-value` 和 `sk-secret-value-123456`。
- 唯一 Windows/Linux 绝对路径命中是 `validate_training_pilot_v2_1.py` 用来检测路径泄漏的正则；审计 JSON 中还保留了评测夹具的通用 `C:\\conda\\envs\\gpu\\python.exe` 发现，不是本机项目路径或运行默认值。
- 待提交变更中没有 ≥1 MB 文件、训练权重、checkpoint 或模型二进制；最大文件是约 239 KB 的 repository inventory。
- `data/v2_1/pilot/` 只有 blueprint 与状态 README；`reports/v2_1/pilot/` 只有准备审计与状态 README。没有 raw API response、generated candidates、reviewer scores 或 finalized dataset。
- 空的中断 smoke 目录仍存在，但被 Git 忽略且不推荐提交；其他正式 `runs/v2_0_3` 证据未改变。
- 使用 `PYTHONDONTWRITEBYTECODE=1` 运行 `tests.test_training_pilot_v2_1` 与 `tests.test_holdout_v3_multi_model_review`，共 40 项测试通过；测试后四个缓存目录仍不存在。

## 9. 推荐提交白名单

在人工确认 `tests/test_holdout_v3_multi_model_review.py` 的 gate 修改后，建议显式逐文件暂存以下集合，不使用 `git add .`：

1. 第 7.2 节列出的 pilot Schema、Blueprint、代码、测试和模板；
2. 第 7.3 节列出的审计、索引与本冻结报告；
3. 第 7.4 节列出的两个 `NOT_EXECUTED` README；
4. 经确认后单独加入 `tests/test_holdout_v3_multi_model_review.py`。

其中 `generation_input_audit.json` 可以提交，因为它是小型准备门禁证据，且 README 已明确它不代表真实生成结果。

## 10. 不推荐提交的内容

- `.venv/`、`.venv-gpu/` 和任何重新生成的 `__pycache__/`、`.pytest_cache/`；
- `outputs/`、旧 checkpoints、权重、optimizer state；
- `runs/` 下 raw inference、校准、smoke 和空中断目录；
- 未来可能产生的 pilot raw response、candidate、reviewer raw/scores、finalized dataset；
- 任何本地 `.env`、API credential 或用户绝对路径文件；
- 未经人工确认 gate 语义的 `tests/test_holdout_v3_multi_model_review.py`。

## 11. 推荐提交信息与分支建议

推荐 commit message：

```text
chore: freeze v2.1 assets and mark pilot as not executed
```

当前建议为：**内容检查通过，但 dirty worktree 下暂不创建 `v2.1-simplified-final`**。用户确认白名单和 pilot gate 后，先做一次显式提交，再创建该分支更清晰。本文只给出建议，没有执行 `git add`、`git commit`、`git checkout` 或分支创建。
