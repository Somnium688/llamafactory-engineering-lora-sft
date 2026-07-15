# LLaMA-Factory Engineering LoRA/SFT

本项目是一个基于 LLaMA-Factory 和 `Qwen/Qwen2.5-0.5B-Instruct` 的工程领域 instruction LoRA/SFT 微调实验。项目围绕 RAG、Agent、LoRA、工程调试等问答场景，完成了从旧项目 JSONL 数据迁移到 LLaMA-Factory 配置化训练的流程整理。

当前项目已经跑通完整闭环：数据转换、数据集注册、训练配置、推理配置、LoRA adapter 保存，以及通过 `llamafactory-cli chat` 加载 adapter 进行 CLI 推理验证。本文只记录已完成的训练日志、loss 曲线和推理截图，不宣称模型效果已经显著提升或达到生产可用。

## 项目背景

工程领域 instruction 微调的目标，是让通用指令模型在特定工程问答场景中更熟悉常见术语、排查步骤和结构化回答方式。本项目的数据规模较小，更适合作为 LoRA/SFT 流程验证和工程化实践记录，而不是完整效果评测项目。

选择 LLaMA-Factory 的原因：

- 复用成熟的 SFT/LoRA 训练、保存和推理流程，减少手写训练循环。
- 使用 YAML 管理模型、数据、模板、LoRA 超参数和输出目录。
- 便于继续扩展到评估、导出、合并权重、Web UI 或 API 推理服务。

本项目与旧版手写 PEFT 项目的关系：

- 手写 PEFT 版用于理解 LoRA/SFT 的底层流程，例如数据 tokenize、PEFT adapter 注入、训练循环和保存逻辑。
- LLaMA-Factory 版用于工程化、配置化训练和后续扩展，更适合整理成可复现的项目展示。

## 技术栈

- Python
- PyTorch
- Transformers
- PEFT / LoRA
- LLaMA-Factory
- Qwen2.5-0.5B-Instruct
- SFT
- JSON / JSONL instruction data

## 项目结构

```text
.
├── .gitmodules
├── configs/
│   ├── qwen25_05b_lora_sft.yaml
│   └── qwen25_05b_lora_infer.yaml
├── data/
│   ├── dataset_info.json
│   ├── engineering_train.json
│   ├── engineering_eval.json
│   ├── engineering_eval_with_keywords.json
│   ├── evaluation/
│   │   ├── README.md
│   │   ├── engineering_test_v2.json
│   │   ├── engineering_test_v2_alpaca.json
│   │   └── engineering_test_v2_manifest.json
│   └── raw/
│       └── README.md
├── docs/
│   ├── environment.md
│   ├── lora_interview_technical_note.md
│   ├── eval_v2_manual_review.md
│   ├── v2_baseline_audit.md
│   ├── v2_0_1_reproducibility_report.md
│   ├── v2_0_2_eval_dataset_report.md
│   └── images/
│       ├── training_loss.png
│       └── lora_cli_infer.png
├── LLaMA-Factory/                # 固定 commit 的 Git submodule
├── outputs/
│   └── qwen25_05b_lora/          # 本地训练产物，默认不进入 Git
├── reports/
│   ├── baseline_v1/              # V1 小型基线证据
│   └── eval_v2/                  # V2 数据审计与相似度复核
├── scripts/
│   ├── build_eval_dataset.py
│   ├── build_eval_view.py
│   ├── check_project_structure.py
│   ├── collect_environment.py
│   ├── convert_dataset.py
│   └── validate_eval_dataset.py
├── tests/
│   └── test_eval_dataset.py
├── .gitignore
└── README.md
```

说明：`LLaMA-Factory/` 是固定版本的 Git submodule，不是本项目作者编写的源码。`outputs/` 是本地训练产物目录，包含 LoRA 权重、checkpoint、优化器状态、tokenizer 和日志，现已整体从普通 Git 跟踪中排除；Adapter 和 checkpoint 仍保留在本地。适合版本控制的小型 V1 证据复制到 `reports/baseline_v1/`，README 展示图片保留在 `docs/images/`。如果需要公开 Adapter 权重，应使用 Git LFS、Release 或 Hugging Face Hub 等独立方式。

## 数据转换流程

转换脚本：

```text
scripts/convert_dataset.py
```

旧版原始 JSONL 当前不在仓库中。用户需要自行提供以下默认输入文件：

```text
data/raw/train.jsonl
data/raw/eval.jsonl
```

格式与数据安全要求见 `data/raw/README.md`。转换脚本默认禁止覆盖已有工程数据，只有显式传入 `--force` 才允许覆盖。

输出为 LLaMA-Factory 可读取的 JSON 数组格式：

```text
data/engineering_train.json
data/engineering_eval.json
data/engineering_eval_with_keywords.json
```

当前数据规模：

- 训练集：285 条
- 验证集：50 条

`engineering_eval_with_keywords.json` 在 `instruction/input/output` 之外保留了 `keywords` 字段，用于后续做关键词命中、回答覆盖度等轻量评估。

V1 的两个 eval 文件是同一批样本的两个视图，不是两套独立测试集。V2 固定测试集位于 `data/evaluation/`，包含 60 条带 rubric 的样本、Alpaca 兼容视图和 manifest；自动审计位于 `reports/eval_v2/`。其当前状态为 `draft_for_manual_review`，尚未用于产生 Base/LoRA 最终对比结论，也不得参与训练或调参。

数据集注册文件为 `data/dataset_info.json`，当前注册了 `engineering_train`，将字段映射到 LLaMA-Factory 所需格式：

```json
{
  "prompt": "instruction",
  "query": "input",
  "response": "output"
}
```

## 训练配置说明

训练配置文件：

```text
configs/qwen25_05b_lora_sft.yaml
```

核心配置说明：

| 配置项 | 当前值 | 说明 |
| --- | --- | --- |
| `model_name_or_path` | `Qwen/Qwen2.5-0.5B-Instruct` | base model |
| `stage` | `sft` | 使用 supervised fine-tuning |
| `finetuning_type` | `lora` | 使用 LoRA 进行轻量微调 |
| `template` | `qwen` | 使用 Qwen 对话模板 |
| `dataset` | `engineering_train` | 使用注册后的工程 instruction 训练集 |
| `dataset_dir` | `data` | 数据目录 |
| `output_dir` | `outputs/qwen25_05b_lora` | 训练输出目录 |
| `cutoff_len` | `512` | 最大截断长度 |
| `per_device_train_batch_size` | `1` | 单设备 batch size |
| `gradient_accumulation_steps` | `8` | 梯度累积步数 |
| `learning_rate` | `2.0e-4` | 学习率 |
| `num_train_epochs` | `2` | 训练轮数 |
| `lora_rank` | `8` | LoRA rank |
| `lora_alpha` | `16` | LoRA alpha |
| `lora_dropout` | `0.05` | LoRA dropout |
| `lora_target` | `q_proj,k_proj,v_proj,o_proj` | 注入 LoRA 的目标模块 |
| `fp16` | `true` | 使用 FP16 训练 |
| `plot_loss` | `true` | 生成训练 loss 曲线 |

## 推理配置说明

推理配置文件：

```text
configs/qwen25_05b_lora_infer.yaml
```

该文件专门用于 `llamafactory-cli chat`，与训练配置拆分保存。这样可以避免 chat 推理时读取 `do_train`、`learning_rate`、`num_train_epochs`、`save_steps` 等训练参数，导致 `HfArgumentParser` 报未使用字段错误。

推理配置只保留模型路径、adapter 路径、template、推理后端和生成参数：

```yaml
model_name_or_path: Qwen/Qwen2.5-0.5B-Instruct
adapter_name_or_path: outputs/qwen25_05b_lora
template: qwen
finetuning_type: lora
infer_backend: huggingface
max_new_tokens: 256
temperature: 0.7
top_p: 0.9
repetition_penalty: 1.05
```

## Quick Start

推荐在克隆时同时初始化固定版本的 LLaMA-Factory submodule：

```powershell
git clone --recurse-submodules <repository-url>
cd llamafactory_lora_project
```

如果已经执行普通 clone，则补充初始化：

```powershell
git submodule update --init --recursive
```

创建并激活 Python 3.11 虚拟环境：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

安装当前固定 submodule 版本的 LLaMA-Factory：

```powershell
python -m pip install --upgrade pip
python -m pip install -e ".\LLaMA-Factory[torch,metrics]"
```

根据实际硬件选择兼容的 PyTorch CPU/CUDA 安装方式，并参考 `docs/environment.md` 核对环境。采集当前环境：

```powershell
python scripts/collect_environment.py --output reports/baseline_v1/environment.json
```

查看数据转换参数：

```powershell
python scripts/convert_dataset.py --help
```

使用默认 `data/raw/*.jsonl` 输入和 `data/` 输出进行转换：

```powershell
python scripts/convert_dataset.py
```

也可以显式指定路径；除非明确要覆盖现有工程数据，否则不要传 `--force`：

```powershell
python scripts/convert_dataset.py `
  --train-source data/raw/train.jsonl `
  --eval-source data/raw/eval.jsonl `
  --output-dir data
```

训练：

```powershell
llamafactory-cli train configs/qwen25_05b_lora_sft.yaml
```

推理：

```powershell
llamafactory-cli chat configs/qwen25_05b_lora_infer.yaml
```

## 实验结果

loss 整体呈下降趋势，说明训练流程正常完成。CLI 推理截图证明 LoRA adapter 可以正常加载，并能对工程领域问题进行回答。当前项目尚未完成严格的 base model 与 LoRA model 对比评估，因此不夸大描述模型效果。

V1 小型训练证据位于 `reports/baseline_v1/`。该目录包含 Adapter 配置、训练结果和 trainer 日志/状态；大型 Adapter 权重与 checkpoint 只保存在本地 `outputs/`。这些证据仍不能证明微调效果优于 Base。

### 训练 loss 曲线

![training loss](docs/images/training_loss.png)

### LoRA Adapter CLI 推理效果

![LoRA CLI inference](docs/images/lora_cli_infer.png)

## 当前训练结果

- base model：`Qwen/Qwen2.5-0.5B-Instruct`
- 微调方式：LoRA / SFT
- epoch：2
- train loss：3.46
- train runtime：约 1 分 27 秒
- output dir：`outputs/qwen25_05b_lora`
- loss 曲线：`docs/images/training_loss.png`
- adapter 配置：`outputs/qwen25_05b_lora/adapter_config.json`
- adapter 权重生成路径：`outputs/qwen25_05b_lora/adapter_model.safetensors`

## 项目亮点

- 使用 LLaMA-Factory 替代手写训练流程，降低训练脚本维护成本。
- 完成旧项目 JSONL instruction 数据到 LLaMA-Factory JSON 格式的迁移。
- 完成 `dataset_info.json` 数据集注册，明确字段映射关系。
- 拆分训练配置和推理配置，避免 CLI chat 读取训练参数时报错。
- 使用 LoRA 实现低成本轻量微调，适合个人设备快速实验。
- 保留训练 loss 曲线和 LoRA CLI 推理截图，方便面试时说明实验闭环。
- 为后续 keywords 轻量评估、模型导出、LoRA 合并和服务化部署预留扩展空间。

## 面试可讲点

- LoRA/SFT 的基本流程：准备 instruction 数据、注册数据集、加载 base model、注入 LoRA adapter、SFT 训练、保存 adapter、加载 adapter 推理。
- 为什么使用 LLaMA-Factory：把数据、模板、训练参数、LoRA 配置和推理命令统一到成熟框架中，减少重复造轮子。
- 数据集格式如何转换：旧项目使用 JSONL，本项目通过 `scripts/convert_dataset.py` 转成 LLaMA-Factory 可读取的 JSON 数组。
- `dataset_info.json` 的作用：告诉 LLaMA-Factory 数据集文件名，以及 `instruction/input/output` 分别对应 prompt、query、response。
- 为什么训练配置和推理配置要拆开：训练参数和 chat 推理参数不是同一套解析入口，混用容易触发未使用字段错误。
- 如何判断一次微调实验是否跑通：看训练是否结束、loss 曲线是否生成、adapter 是否保存、`train_results.json` 是否记录结果、CLI 是否能加载 adapter 回答问题。
- 当前项目不足：数据量较小，评估方式还比较轻量，尚未形成严格的 base/LoRA 对照评估。

## 后续优化方向

- 扩充工程领域 instruction 数据，覆盖更多真实排查场景和复杂问答。
- 增加 base model 与 LoRA model 的同题对比评估。
- 基于 `engineering_eval_with_keywords.json` 中的 `keywords` 做轻量自动评估。
- 尝试不同 LoRA rank、learning rate、epoch，并记录对 loss 和回答质量的影响。
- 使用 LLaMA-Factory 导出或合并 LoRA 权重，便于迁移和部署。
- 接入 Web UI 或 API 推理服务，把 CLI 验证流程扩展为可演示应用。

## GitHub 提交说明

建议提交代码、配置、当前工程数据、README、小型基线证据和展示截图。`outputs/`、虚拟环境、缓存、checkpoint、优化器状态、HuggingFace cache、大模型权重和 LoRA 权重文件不进入普通 Git 跟踪。

当前 `adapter_model.safetensors` 训练后会自动生成，路径为：

```text
outputs/qwen25_05b_lora/adapter_model.safetensors
```

该权重和两个 checkpoint 仍保留在本地，但不再由 Git 跟踪。如果需要公开权重，建议使用 Git LFS、GitHub Release 或 HuggingFace Hub 单独管理。旧提交中的训练产物历史本阶段没有重写。
