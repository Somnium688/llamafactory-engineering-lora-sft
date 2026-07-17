# Data Quality V2：工程领域 LoRA/SFT 完整闭环

基于 `Qwen2.5-0.5B-Instruct` 与 LLaMA-Factory 的小规模工程领域 SFT/LoRA 项目。项目从一个“只有 train loss 和 CLI 截图”的初版，演进为包含数据审计、独立 validation、best checkpoint 选择、冻结 Holdout、三方统一推理、匿名裁判与 Bad Case 分析的完整训练与评测闭环。

最终结论不是“新 LoRA 全面胜出”：数据治理带来了局部改善，但没有形成全面、稳定优势。本仓库保留了有利结果、不利结果和结论边界，适合作为 GitHub 项目展示、简历项目说明和面试复盘材料。

## 1. 项目简介

项目围绕 RAG、Agent/LangGraph、LoRA/SFT、Python/Git/环境、802.11b 与通用工程问题构建领域问答数据，并比较三个系统：

- `Base`：`Qwen/Qwen2.5-0.5B-Instruct`
- `baseline_adapter_v1`：旧版 285 条数据训练得到的 LoRA
- `data_quality_v2_adapter`：Data Quality V2 数据与 validation 机制下训练的新 LoRA

核心问题不是“训练能否跑通”，而是：在冻结评测协议下，经过数据治理的新 Adapter 是否表现出可复核的能力改善，以及这种改善的边界在哪里。

## 2. 为什么要做领域 SFT/LoRA

小参数 Base 模型对工程排障任务常出现关键证据遗漏、指令未完成、回答过度泛化和生成重复。LoRA 可以冻结 Base 权重，仅训练目标线性层旁的低秩增量，在较低训练与存储成本下验证领域行为是否可改善。

旧版项目虽然完成了训练和 Adapter 加载，但证据链不足：

| 旧版问题 | 带来的风险 | Data Quality V2 的处理 |
|---|---|---|
| 只有 train loss | 无法观察独立数据上的训练走势 | 新增 28 条 validation，并按 `eval_loss` 选择 checkpoint |
| 没有独立 validation | 最后一步权重不等于经过验证的最佳权重 | 启用 `load_best_model_at_end`，确认 `checkpoint-64` |
| 仅有 CLI 回答截图 | 无法进行同题、同协议的系统比较 | 冻结 Holdout V3，执行三方统一推理 |
| 短回答、模板化、证据边界不足 | loss 下降不代表回答质量改善 | 审计 285 条旧数据，重写、删除并补充高价值样本 |
| 缺少独立评测闭环 | 无法证明微调有效 | 分离行为分析、匿名裁判与 Bad Case 分析 |

## 3. 项目技术栈

- Base model：Qwen2.5-0.5B-Instruct
- 训练框架：LLaMA-Factory
- 训练方式：Supervised Fine-Tuning（SFT）+ PEFT/LoRA
- 核心库：Python 3.11、PyTorch、Transformers、PEFT
- 配置与数据：YAML、JSON、JSONL
- 评测：冻结 Holdout、统一生成协议、确定性行为诊断、固定单模型匿名裁判
- 可追溯性：数据/模型/配置哈希、冻结 manifest、推理 manifest

## 4. 整体流程

![Data Quality V2 pipeline](docs/images/data_quality_v2_pipeline.png)

1. 审计旧版 285 条训练数据，定位短回答、模板化、验证步骤不足和证据边界问题。
2. 经过原始 REWRITE 处理、KEEP 定向回扫和疑似 DROP 恢复，最终受控重写 76 条；另删除 24 条、新增 16 条高价值样本，形成 277 条 V2 candidate。
3. 按 scenario family 整组切分为 Train 249 / Validation 28。
4. 运行 2 epoch SFT + LoRA，以 `eval_loss` 选择 best checkpoint。
5. 冻结 Holdout V3 的 24 道题和统一生成协议。
6. 隔离运行 Base、旧 LoRA、新 LoRA，分别报告确定性行为和裁判质量。
7. 对改善、退化和 uncertain 样本做 Bad Case 分析，明确不能外推的部分。

## 5. 数据治理

V1 数据审计后的实际变换如下：

经过原始 REWRITE 处理、KEEP 定向回扫和疑似 DROP 恢复后，最终共有 76 条样本进行受控重写；这不是最初审计直接得到的 REWRITE 数量。

| 项目 | 数量 | 说明 |
|---|---:|---|
| V1 原始数据 | 285 | 旧版领域 instruction 数据 |
| 原文保留 | 177 | 保留 instruction/input/output 正文 |
| 元数据重标 | 8 | 修正标签与 scenario family |
| 重写 | 76 | 最终受控重写，补任务约束、验证步骤或证据边界 |
| 删除 | 24 | 排除低质量、重复或依据不足样本 |
| 新增 | 16 | 基于已登记 fixture/配置/日志的高价值任务 |
| V2 candidate | 277 | `177 + 8 + 76 + 16` |

最终 candidate 包含 273 个 scenario family；同一 family 不跨 Train/Validation，二者 family 交集为 0。Holdout V3 高相似泄漏命中为 0，历史 V2 评测直接复制为 0。冻结数据和检查结果见 [Data Quality V2 数据集报告](docs/data_quality_v2_final_dataset_report.md) 与 [数据 manifest](reports/data_quality_v2/data_v2_manifest.json)。

数据治理也有明确局限：非空 `input` 只有 21/277（7.58%）；旧版原文保留样本仍标记为 `legacy_unverified`；字符级相似度门禁不能替代独立人工事实复核。

## 6. LoRA 训练配置

正式配置为 [`configs/qwen25_05b_lora_sft_v2.yaml`](configs/qwen25_05b_lora_sft_v2.yaml)：

| 配置项 | 值 |
|---|---|
| Base | `Qwen/Qwen2.5-0.5B-Instruct` |
| stage / method | `sft` / `lora` |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| target modules | `q_proj,k_proj,v_proj,o_proj` |
| epoch | 2 |
| cutoff length | 512 |
| batch / gradient accumulation | 1 / 8 |
| learning rate | `2.0e-4` |
| precision | fp16 |
| Train / Validation | 249 / 28 |
| checkpoint metric | `eval_loss`，越低越好 |
| 新 Adapter 推理入口 | `outputs/qwen25_05b_lora_data_v2` |

## 7. Train/Validation 与 best checkpoint

旧项目只有 train loss；V2 正式训练首次将独立 validation 纳入训练过程。两个 epoch 的实际记录为：

| epoch | global step | eval loss | checkpoint |
|---:|---:|---:|---|
| 1 | 32 | 3.4522 | `checkpoint-32` |
| 2 | 64 | **3.3763** | `checkpoint-64`（best） |

训练共 64 个 optimizer step，未提前中断。`checkpoint-64` 被 Trainer 登记为 best checkpoint；根目录 Adapter 权重与该 checkpoint 一致，因此推理使用根入口 `outputs/qwen25_05b_lora_data_v2`，checkpoint 子目录仅保留作恢复与审计。详见 [正式训练结果报告](docs/data_quality_v2_training_result_report.md) 与 [训练结果 manifest](reports/data_quality_v2/training_result_manifest.json)。

这里的 eval loss 只用于 checkpoint 选择。28 条 validation 和两个 evaluation 点不足以单独证明泛化能力，更不能代替冻结 Holdout 的三方比较。

## 8. Base/旧 LoRA/新 LoRA 评测设计

| role | 系统 | 推理入口 |
|---|---|---|
| `base` | Base | 不加载 Adapter |
| `baseline_adapter_v1` | 旧 LoRA | `outputs/qwen25_05b_lora` |
| `data_quality_v2_adapter` | 新 LoRA | `outputs/qwen25_05b_lora_data_v2` |

评测使用冻结 Holdout V3 的全部 24 题，不参与训练、validation 或 checkpoint 选择。三方固定相同 Base revision、prompt builder、生成配置、样本顺序和长度预算，并在相互隔离的进程中推理；公平性检查状态为 `pass`。

评测证据分为两层：

- 确定性行为：是否正常完成、是否严重重复、是否达到最大生成长度。这些指标不代表技术正确性。
- 固定单模型匿名裁判：`technical correctness` 与 `instruction completion` 的评分范围均为 0～3，`evidence boundary` 与 `clarity/actionability` 的评分范围均为 0～2；同时保留 `major factual error`、`answer complete`、`excessive repetition` 等布尔标签。它不是人工真值。

冻结协议与结果分别见 [行为报告](docs/data_quality_v2_holdout_v3_behavior_report.md)、[最终评测报告](docs/data_quality_v2_holdout_v3_final_evaluation_report.md) 和 [最终评测 manifest](reports/data_quality_v2/holdout_v3_final_evaluation_manifest.json)。

## 9. 最终结果

### 9.1 生成行为

![Behavior comparison](docs/images/data_quality_v2_behavior_comparison.png)

| 系统 | generation complete | 严重重复 | 触顶 |
|---|---:|---:|---:|
| Base | 18/24 | 5/24 | 3/24 |
| 旧 LoRA | 24/24 | 0/24 | 0/24 |
| 新 LoRA | 23/24 | 1/24 | 1/24 |

旧 LoRA 的行为稳定性最好；新 LoRA 明显好于 Base，但相对旧 LoRA 出现 1 条严重重复并触顶的退化样本。

### 9.2 固定单模型匿名裁判

![Judge comparison](docs/images/data_quality_v2_judge_comparison.png)

| 系统 | 单独第一 | technical | instruction | evidence | clarity | major error |
|---|---:|---:|---:|---:|---:|---:|
| Base | 1 | 0.042 | 0.125 | 0.042 | 0.250 | 75.0% |
| 旧 LoRA | 2 | 0.292 | 0.292 | 0.083 | 0.292 | 29.2% |
| 新 LoRA | 4 | 0.417 | 0.417 | 0.167 | 0.333 | 41.7% |

裁判给出的 preference 分布为：新 LoRA 单独第一 4 题、旧 LoRA 2 题、Base 1 题、`tie=5`、`uncertain=12`。按每题四维合计分比较，新 LoRA 相对旧 LoRA提升 7 题、持平 14 题、退化 3 题。

四维均值全部提高与重大事实错误率从旧 LoRA 的 29.2% 上升到新 LoRA 的 41.7% 同时成立。前者说明部分题目出现改善，后者说明改善没有转化为稳定的整体优势；12/24 为 uncertain 也意味着 preference 证据较弱。

## 10. Bad Case

Bad Case 不只挑选成功案例，而是同时保留改善、退化和无法判断的样本。完整记录见 [`holdout_v3_bad_cases.json`](reports/data_quality_v2/holdout_v3_bad_cases.json)。

- 改善样本 `v3_rag_004`：新 LoRA 在信息不足场景中更完整地表达结论边界，四维合计相对旧 LoRA `+4`；但三个系统仍都没有列全最小补充证据，不能视为完全正确。
- 改善样本 `v3_pyenv_002`：新 LoRA 相对旧 LoRA `+4`；但仍未正确识别 134-byte Git LFS pointer，说明局部相对优势不等于关键事实正确。
- 退化样本 `v3_wifi_002`：新 LoRA 相对旧 LoRA `-3`，同时发生严重重复和长度触顶，是技术质量与生成稳定性共同退化的代表。
- 退化样本 `v3_agent_002`：新 LoRA 相对旧 LoRA `-4`，未覆盖 plan hash 与审批 token 绑定等关键安全约束。
- uncertain 样本 `v3_rag_001`：三方均未正确识别 dense/lexical snapshot epoch 不一致，也没有给出合格的单变量验证，裁判无法择优。

这些案例支持“Bad Case 驱动分析”，但不能从单题表现反向归因到某一条训练样本或某一种数据变换。

## 11. 结论与局限

> 数据治理与validation机制使新LoRA在部分任务的技术正确性、任务完成度和证据边界上出现改善，但这种改善并不稳定。新LoRA重大事实错误率仍高于旧LoRA，并出现一条生成重复和长度触顶，因此结果只支持局部改善，而不能证明全面优势。

结论适用范围仅为当前冻结数据、24 题 Holdout、统一推理协议和固定裁判。主要局限包括：

- Holdout 只有 24 题，细分 domain/task type 后样本更少。
- 固定单模型裁判不是人工真值，可能存在知识盲点、提示敏感性与表达偏好。
- 12 题为 `uncertain`，占 Holdout 的一半。
- 0.5B 模型容量有限，复杂工程事实与长链路排障能力受限。
- V2 非空 `input` 比例较低，仅 21/277（7.58%）。
- 新旧实验并非严格单变量：数据数量、数据内容、validation 与 checkpoint 选择机制均发生变化。
- 新 LoRA 重大事实错误率仍为 41.7%，高于旧 LoRA 的 29.2%。
- 样本量与裁判条件不支持显著性推断，本项目不报告置信区间或统计显著性结论。

实验阶段到此冻结：不再新增数据、不再训练、不再增加裁判、不再修改 Holdout。

## 12. 项目结构

```text
configs/          训练、推理与评测配置
data/             V1/V2 数据、数据登记与冻结 Holdout
docs/             最终报告、项目说明与 README 图片
outputs/          本地 Adapter/checkpoint 产物，不进入 Git
reports/          冻结 manifest、哈希登记与评测结果
scripts/          数据校验、训练后评测与结果绘图入口
src/              可复用的推理/评测公共模块
tests/            离线单元测试与冻结约束测试
LLaMA-Factory/    固定版本的上游子模块
```

历史复杂评测脚本属于实验过程，不作为主入口。展示层优先从 `configs/`、`reports/data_quality_v2/`、三份最终报告和本 README 进入。`outputs/` 与 `runs/` 仅在本地保存，不纳入普通 Git 提交。

## 13. 环境与复现

以下流程不会要求提交 API Key。精确复现还需要兼容的 CUDA/PyTorch 环境、已准备的 Base 模型缓存；三方对照还需要本地保留的旧 Adapter。

### 13.1 环境与数据登记

```bash
git clone --recurse-submodules <repository-url>
cd llamafactory_lora_project
python3.11 -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e "./LLaMA-Factory[torch,metrics]"
```

准备 `Qwen/Qwen2.5-0.5B-Instruct` 的本地缓存后，确认 [`data/dataset_info.json`](data/dataset_info.json) 已登记 `engineering_train_v2` 和 `engineering_validation_v2`。不要在配置或 README 中写入个人绝对路径。

### 13.2 训练与根 Adapter 推理

```bash
llamafactory-cli train configs/qwen25_05b_lora_sft_v2.yaml

llamafactory-cli chat \
  --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
  --adapter_name_or_path outputs/qwen25_05b_lora_data_v2 \
  --template qwen \
  --finetuning_type lora
```

训练后以根目录 `outputs/qwen25_05b_lora_data_v2` 作为推理入口，不把 `checkpoint-64` 子目录作为主入口。

### 13.3 冻结 Holdout 三方推理与行为分析

```bash
python scripts/run_data_quality_v2_holdout_v3.py infer \
  --model-role base \
  --output-dir runs/data_quality_v2_holdout_v3/base

python scripts/run_data_quality_v2_holdout_v3.py infer \
  --model-role baseline_adapter_v1 \
  --output-dir runs/data_quality_v2_holdout_v3/baseline_adapter_v1

python scripts/run_data_quality_v2_holdout_v3.py infer \
  --model-role data_quality_v2_adapter \
  --output-dir runs/data_quality_v2_holdout_v3/data_quality_v2_adapter

python scripts/run_data_quality_v2_holdout_v3.py finalize \
  --run-root runs/data_quality_v2_holdout_v3
```

`finalize` 只生成确定性行为报告，不调用外部裁判。外部裁判是可选步骤，复现训练、三方推理和行为分析均不需要 API Key；如只复核仓库结论，可直接检查已冻结的 [三方裁判结果](reports/data_quality_v2/holdout_v3_three_way_results.json) 和 manifest，无需再次调用外部服务。

三张 README 图可由以下命令重复生成：

```bash
python scripts/plot_data_quality_v2_results.py
```

## 14. 面试要点

- 为什么重做：旧版“训练跑通 + CLI 截图”无法证明微调有效，必须补齐独立 validation 和冻结评测。
- 数据工作：不是盲目扩量，而是审计 285 条数据，经原始 REWRITE、KEEP 定向回扫和疑似 DROP 恢复后受控重写 76 条，另删除 24 条、新增 16 条，并把 scenario family 作为隔离单元。
- checkpoint 选择：使用 eval loss，而不是默认采用最后一步；本次 best 恰好为 `checkpoint-64`，且根 Adapter 权重与其一致。
- 公平比较：Base、旧 LoRA、新 LoRA 使用同一 Base revision、prompt、生成配置、样本顺序与长度预算，并隔离运行。
- 指标分层：行为完成度不等于技术正确；确定性指标、裁判维度、preference 与 Bad Case 分开解释。
- 结果解读：新 LoRA 四维均值更高，但 major error 也更高，且存在重复触顶，因此只能说局部改善。
- 结论边界：24 题、单裁判、12 题 uncertain、非严格单变量，不做显著性推断。
- 工程价值：完整训练与评测闭环、冻结 manifest、哈希校验、统一推理协议和可复现图表，比单一最好分数更重要。
