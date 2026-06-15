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
├── configs/
│   ├── qwen25_05b_lora_sft.yaml
│   └── qwen25_05b_lora_infer.yaml
├── data/
│   ├── dataset_info.json
│   ├── engineering_train.json
│   ├── engineering_eval.json
│   └── engineering_eval_with_keywords.json
├── docs/
│   └── images/
│       ├── training_loss.png
│       └── lora_cli_infer.png
├── LLaMA-Factory/
├── outputs/
│   └── qwen25_05b_lora/      # 训练后生成结果；GitHub 可只保留必要小文件
│       ├── adapter_config.json
│       ├── train_results.json
│       └── training_loss.png
├── scripts/
│   └── convert_dataset.py
├── .gitignore
└── README.md
```

说明：`outputs/` 主要是训练后生成结果目录，可能包含 LoRA 权重、checkpoint、优化器状态、tokenizer 文件和训练日志。GitHub 展示时可以只保留必要的小文件和展示图片，例如 `adapter_config.json`、`train_results.json`、`training_loss.png`；`adapter_model.safetensors`、checkpoint 和优化器状态建议本地保留，或使用 Git LFS / Release / HuggingFace Hub 单独管理。

## 数据转换流程

转换脚本：

```text
scripts/convert_dataset.py
```

输入来自旧项目中的 JSONL 数据：

```text
C:\Users\Dream\Desktop\llm_lora_finetune_project\data\train.jsonl
C:\Users\Dream\Desktop\llm_lora_finetune_project\data\eval.jsonl
```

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

进入项目根目录后，激活虚拟环境：

```powershell
.\.venv\Scripts\activate
```

如需安装 LLaMA-Factory：

```powershell
cd LLaMA-Factory
pip install -e ".[torch,metrics]"
cd ..
```

数据转换：

```powershell
python scripts/convert_dataset.py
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

建议提交代码、配置、小规模数据样例、README、训练记录和展示截图。虚拟环境、缓存、checkpoint、优化器状态、HuggingFace cache、大模型权重和 LoRA 权重文件不建议直接作为普通 Git 文件提交。

当前 `adapter_model.safetensors` 训练后会自动生成，路径为：

```text
outputs/qwen25_05b_lora/adapter_model.safetensors
```

如果需要公开权重，建议使用 Git LFS、GitHub Release 或 HuggingFace Hub 单独管理。
