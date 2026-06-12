# LLaMA-Factory Engineering LoRA/SFT

这是一个基于 LLaMA-Factory 的工程领域 LoRA/SFT 微调实验项目。项目使用 `Qwen/Qwen2.5-0.5B-Instruct` 作为 base model，基于已有的工程领域 instruction 数据集完成数据转换、数据集注册、LoRA/SFT 训练和 adapter 推理验证。

当前增强版流程已经完整跑通：

- 数据转换成功
- LLaMA-Factory LoRA/SFT 训练成功
- LoRA adapter 加载推理成功
- CLI chat 可以正常回答工程领域问题

## 项目背景

本项目面向工程领域问答和指令响应场景，目标是用较小规模的 instruction 数据对通用指令模型进行轻量化适配，让模型在工程术语、步骤化说明、问题分析和规范化回答上更贴近已有业务数据。

选择 LLaMA-Factory 的原因：

- 复用成熟的 SFT/LoRA 训练流程
- 减少手写训练脚本中的样板代码
- 统一管理数据集注册、模板、LoRA 参数和训练输出
- 方便后续扩展到评估、导出、合并权重和 Web/API 推理

## 与手写 PEFT 版项目的关系

本项目承接已有的手写 PEFT 版 LoRA 微调项目。

旧项目负责沉淀原始工程领域 instruction 数据，数据路径为：

```text
C:\Users\Dream\Desktop\llm_lora_finetune_project\data\train.jsonl
C:\Users\Dream\Desktop\llm_lora_finetune_project\data\eval.jsonl
```

当前 LLaMA-Factory 增强版项目不再手写完整训练循环，而是将旧项目数据转换为 LLaMA-Factory 支持的数据格式，再通过标准配置文件完成训练和推理。

两者关系可以理解为：

- 手写 PEFT 版：便于理解 LoRA/SFT 底层流程和训练细节
- LLaMA-Factory 版：便于工程化复用、配置化训练和后续扩展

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
├── outputs/
│   └── qwen25_05b_lora/
│       ├── adapter_config.json
│       ├── adapter_model.safetensors
│       └── training_loss.png
└── scripts/
    └── convert_dataset.py
```

## 数据转换流程

转换脚本位于：

```text
scripts/convert_dataset.py
```

执行命令：

```powershell
python scripts/convert_dataset.py
```

脚本会读取旧项目中的 JSONL 数据：

```text
C:\Users\Dream\Desktop\llm_lora_finetune_project\data\train.jsonl
C:\Users\Dream\Desktop\llm_lora_finetune_project\data\eval.jsonl
```

并生成 LLaMA-Factory 可用的 JSON 数组格式：

```text
data/engineering_train.json
data/engineering_eval.json
data/engineering_eval_with_keywords.json
```

当前转换结果：

- `engineering_train.json`：285 条
- `engineering_eval.json`：50 条
- `engineering_eval_with_keywords.json`：50 条

其中训练和验证数据保留：

- `instruction`
- `input`
- `output`

`engineering_eval_with_keywords.json` 额外保留 `keywords` 字段，用于后续自定义评估。

## 训练配置说明

训练配置文件：

```text
configs/qwen25_05b_lora_sft.yaml
```

核心配置：

```yaml
model_name_or_path: Qwen/Qwen2.5-0.5B-Instruct
stage: sft
do_train: true
finetuning_type: lora
template: qwen
dataset: engineering_train
dataset_dir: data
output_dir: outputs/qwen25_05b_lora
cutoff_len: 512
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 2.0e-4
num_train_epochs: 2
lora_rank: 8
lora_alpha: 16
lora_dropout: 0.05
lora_target: q_proj,k_proj,v_proj,o_proj
fp16: true
logging_steps: 5
save_steps: 50
plot_loss: true
```

数据集注册文件：

```text
data/dataset_info.json
```

字段映射：

```json
{
  "prompt": "instruction",
  "query": "input",
  "response": "output"
}
```

## 训练命令

```powershell
llamafactory-cli train configs/qwen25_05b_lora_sft.yaml
```

训练输出目录：

```text
outputs/qwen25_05b_lora
```

## 推理配置说明

推理配置文件：

```text
configs/qwen25_05b_lora_infer.yaml
```

该配置专门用于 `llamafactory-cli chat`，只保留推理所需参数，避免训练配置中的 `do_train`、`learning_rate`、`num_train_epochs`、`save_steps` 等参数触发 `HfArgumentParser` 未使用字段报错。

核心配置：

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

## 推理命令

```powershell
llamafactory-cli chat configs/qwen25_05b_lora_infer.yaml
```

当前已验证：

- 成功加载 `Qwen/Qwen2.5-0.5B-Instruct`
- 成功加载 `outputs/qwen25_05b_lora` LoRA adapter
- CLI chat 可以正常回答问题

## 当前训练结果

本轮训练结果：

- base model：`Qwen/Qwen2.5-0.5B-Instruct`
- 微调方式：LoRA/SFT
- epoch：2
- train loss：3.46
- train runtime：约 1 分 27 秒
- output dir：`outputs/qwen25_05b_lora`
- loss 曲线：`outputs/qwen25_05b_lora/training_loss.png`

训练已经成功完成，adapter 文件已保存到输出目录，可直接用于 chat 推理或后续评估。

## 项目亮点

- 使用 LLaMA-Factory 替代手写训练流程，项目更配置化、工程化
- 保留旧项目 instruction 数据资产，并完成格式迁移
- 单独拆分训练配置和推理配置，避免 chat 模式读取训练参数报错
- 使用 LoRA 进行轻量微调，训练成本低，适合快速实验
- 保留 eval 数据中的 `keywords` 字段，为后续领域评估预留入口
- 训练输出包含 loss 曲线，便于快速观察收敛趋势
- 当前已经完成从数据转换到 CLI 推理的闭环验证

## 后续优化方向

1. 增强评估流程

   基于 `engineering_eval_with_keywords.json` 编写自动评估脚本，统计关键词命中率、回答完整性、格式稳定性和人工评分结果。

2. 扩充工程领域数据

   当前训练集为 285 条，数据量较小。后续可以继续扩充高质量 instruction 数据，覆盖更多工程场景、异常处理、规范解释和复杂推理问题。

3. 调整训练超参数

   可以尝试更多 epoch、更长 `cutoff_len`、不同 LoRA rank、不同 learning rate，并对比 loss 和实际回答质量。

4. 增加对照实验

   将 base model、手写 PEFT 版 LoRA、LLaMA-Factory LoRA 的输出放在同一批 eval 问题上对比，形成可复现实验记录。

5. 导出或合并模型

   在 adapter 效果稳定后，可以使用 LLaMA-Factory 的导出能力合并 LoRA 权重，便于独立部署。

6. 部署推理服务

   后续可以接入 Web UI、API 服务或本地批量推理脚本，把当前 CLI 验证流程升级为可用的工程问答服务。
