# 轻量微调 / LoRA 后训练项目面试准备用技术说明

## 0. 先给面试定位

这个项目最稳妥的定位是：一个基于 LLaMA-Factory 的 LoRA/SFT 轻量后训练实践项目。它证明你理解从 instruction 数据准备、数据集注册、训练配置、LoRA adapter 保存，到 CLI 加载 adapter 推理验证的完整闭环；但它不是生产级后训练平台，也没有证明模型效果已经显著超过基座模型。

一句话介绍：

> 我用 LLaMA-Factory 和 Qwen2.5-0.5B-Instruct 做了一个工程问答场景的 LoRA/SFT 微调实验，把旧项目 JSONL 数据转换成 LLaMA-Factory 可读格式，完成数据注册、配置化训练、adapter 保存和 CLI 推理验证，重点是跑通轻量后训练流程并分析训练效果边界。

建议在简历和面试中把它作为 RAG、Agent 项目之后的补充项目：RAG 体现知识检索与问答落地，Agent 体现工具调用和流程编排，LoRA 项目体现你了解模型后训练流程。

## 1. 项目整体背景和目标

### 1.1 解决什么问题

当前项目围绕 RAG、Agent、LoRA、工程调试、无线链路排障等工程问答场景，尝试让一个通用小型指令模型更熟悉这类问题的回答风格：先给结论，再给排查步骤、关键参数和注意事项。

项目真实文件依据：

- [README.md](../README.md) 明确写到项目基于 LLaMA-Factory 和 `Qwen/Qwen2.5-0.5B-Instruct`，面向工程领域 instruction LoRA/SFT。
- [data/engineering_train.json](../data/engineering_train.json) 包含 285 条训练样本。
- [data/engineering_eval.json](../data/engineering_eval.json) 包含 50 条验证/评测样本。
- [configs/qwen25_05b_lora_sft.yaml](../configs/qwen25_05b_lora_sft.yaml) 是实际训练配置。
- [outputs/qwen25_05b_lora/train_results.json](../outputs/qwen25_05b_lora/train_results.json) 记录训练完成结果。

### 1.2 为什么做 LoRA / SFT

SFT 适合让模型学习“给定指令应该如何回答”。本项目的数据是 instruction-input-output 格式，天然适合监督微调。LoRA 则冻结基座模型，只训练少量低秩增量参数，适合个人设备和小数据实验。

这个选择比较务实：项目重点不是训练一个最强模型，而是验证后训练工程流程，包括数据格式、训练配置、adapter 保存与推理加载。

### 1.3 和 RAG、Agent 的区别

RAG 不改模型参数，重点是把外部文档检索出来，作为上下文交给模型回答。Agent 重点是让模型调用工具、规划步骤、处理外部系统反馈。LoRA/SFT 会改变模型的增量参数，重点是让模型学习特定回答风格、术语表达和任务格式。

本项目更适合回答：“我了解如何做轻量后训练”，而不是替代 RAG 或 Agent。

### 1.4 为什么不用 RLHF、PPO、DPO 或全量微调

当前数据是普通 instruction QA，没有偏好对、奖励模型数据，也没有人工偏好标注流程，因此不适合声称做了 RLHF/PPO/DPO。全量微调需要训练全部参数，对显存、数据量和过拟合控制要求更高，不适合这个本地小规模实践。

面试中可以这样说：

> 第一版我选择 LoRA/SFT，是因为它和现有 instruction 数据最匹配，工程成本低，也能完整走通后训练流程。RLHF/PPO 更适合有成体系偏好数据和奖励模型的阶段，全量微调对资源和数据质量要求更高，所以这个项目没有贸然做。

### 1.5 适用场景

适合：

- 小规模领域问答风格学习。
- 个人设备验证 SFT/LoRA 流程。
- 工程面试展示后训练理解。
- 作为 RAG/Agent 之外的补充能力证明。

不适合直接宣称：

- 生产级模型训练平台。
- 大规模后训练经验。
- 显著提升复杂推理能力。
- 完整自动评测和服务化部署。

## 2. 项目目录结构和核心文件

项目自有核心结构如下，`LLaMA-Factory/` 是内嵌框架源码，不应把其中大量 examples/tests 都算作本项目业务实现。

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
│   ├── lora_interview_technical_note.md
│   └── images/
│       ├── training_loss.png
│       └── lora_cli_infer.png
├── LLaMA-Factory/
├── outputs/
│   └── qwen25_05b_lora/
├── scripts/
│   └── convert_dataset.py
├── .gitignore
└── README.md
```

核心文件作用：

| 文件/目录 | 真实作用 | 面试说明 |
| --- | --- | --- |
| `scripts/convert_dataset.py` | 数据转换脚本，包含 `read_jsonl`、`to_llamafactory_record`、`write_json_array`、`convert` | 把旧项目 JSONL 转成 LLaMA-Factory 可读 JSON 数组 |
| `data/engineering_train.json` | 训练集，285 条 | instruction-input-output 格式 |
| `data/engineering_eval.json` | 验证/评测样本，50 条 | 当前没有被训练配置显式用于 eval |
| `data/engineering_eval_with_keywords.json` | 50 条，额外带 `keywords` | 为后续关键词命中率评测预留 |
| `data/dataset_info.json` | LLaMA-Factory 数据集注册 | 注册 `engineering_train`，映射 `prompt/query/response` |
| `configs/qwen25_05b_lora_sft.yaml` | 训练配置 | 指定基座模型、数据集、LoRA 参数、输出目录 |
| `configs/qwen25_05b_lora_infer.yaml` | 推理配置 | 用 `llamafactory-cli chat` 加载 base model + adapter |
| `outputs/qwen25_05b_lora/adapter_config.json` | LoRA adapter 配置 | 记录 base model、rank、alpha、target modules |
| `outputs/qwen25_05b_lora/adapter_model.safetensors` | LoRA adapter 权重 | 本地存在，但 `.gitignore` 不建议普通提交 |
| `outputs/qwen25_05b_lora/trainer_log.jsonl` | 训练过程日志 | 记录 step、loss、lr、epoch |
| `outputs/qwen25_05b_lora/trainer_state.json` | Trainer 状态 | 记录 global step、log history、save/eval 状态 |
| `outputs/qwen25_05b_lora/train_results.json` | 训练结果摘要 | 记录 train loss、runtime、samples/s |
| `docs/images/training_loss.png` | loss 曲线截图 | 证明训练流程完成并生成曲线 |
| `docs/images/lora_cli_infer.png` | CLI 推理截图 | 证明 adapter 可加载并进行交互式推理 |
| `.gitignore` | 忽略虚拟环境、模型权重、checkpoint 等 | 防止把大模型权重和训练缓存误提交 |
| `README.md` | 项目说明 | 已较克制地描述闭环，不夸大效果 |

需要注意的文件：

- `outputs/qwen25_05b_lora/checkpoint-50` 和 `checkpoint-72` 是训练过程 checkpoint，包含 optimizer、scheduler、scaler、rng state 等，属于训练产物，不适合普通 Git 提交。
- `outputs/qwen25_05b_lora/adapter_model.safetensors` 本地存在，大小约 4.35 MB，是 adapter 权重；公开时建议 Git LFS、Release 或 HuggingFace Hub。
- 当前仓库没有独立的 `requirements.txt`，依赖主要来自 `LLaMA-Factory/pyproject.toml` 和当前虚拟环境。
- 当前仓库没有 Web UI、API 服务、notebook、模型合并脚本、自动评测脚本。

## 3. 从数据准备到模型推理的完整流程

### 3.1 原始数据

`scripts/convert_dataset.py` 默认从仓库内的 `data/raw/` 读取，也支持通过命令行参数指定外部 JSONL：

```python
TRAIN_SOURCE = Path("data/raw/train.jsonl")
EVAL_SOURCE = Path("data/raw/eval.jsonl")
```

当前仓库没有保存这两个原始 JSONL 文件，只保存了转换后的 JSON 文件和 `data/raw/README.md`。因此面试中应说“原始数据来自旧版手写 PEFT 项目的 JSONL，本仓库保留可配置的迁移脚本和转换结果”，不要说原始文件也在本仓库内。

### 3.2 数据转换

脚本：[scripts/convert_dataset.py](../scripts/convert_dataset.py)

关键函数：

- `read_jsonl(path)`：逐行读取 JSONL，跳过空行，JSON 解析失败会抛出带行号的错误。
- `to_llamafactory_record(record, keep_keywords=False)`：抽取 `instruction/input/output`，可选保留 `keywords`。
- `write_json_array(path, records)`：写出 UTF-8 JSON 数组。
- `convert()`：读取 train/eval，生成三个目标文件。

输入：

- 旧项目 `train.jsonl`
- 旧项目 `eval.jsonl`

输出：

- `data/engineering_train.json`
- `data/engineering_eval.json`
- `data/engineering_eval_with_keywords.json`

### 3.3 数据集注册

[data/dataset_info.json](../data/dataset_info.json) 注册了一个数据集：

```json
{
  "engineering_train": {
    "file_name": "engineering_train.json",
    "columns": {
      "prompt": "instruction",
      "query": "input",
      "response": "output"
    }
  }
}
```

这里告诉 LLaMA-Factory：`instruction` 是 prompt，`input` 是 query，`output` 是 response。

### 3.4 训练配置

训练命令来自 README：

```powershell
llamafactory-cli train configs/qwen25_05b_lora_sft.yaml
```

训练配置文件是 [configs/qwen25_05b_lora_sft.yaml](../configs/qwen25_05b_lora_sft.yaml)。核心配置：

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

输出：

- `outputs/qwen25_05b_lora/adapter_model.safetensors`
- `outputs/qwen25_05b_lora/adapter_config.json`
- `outputs/qwen25_05b_lora/trainer_log.jsonl`
- `outputs/qwen25_05b_lora/trainer_state.json`
- `outputs/qwen25_05b_lora/train_results.json`
- `outputs/qwen25_05b_lora/training_loss.png`
- `outputs/qwen25_05b_lora/checkpoint-50`
- `outputs/qwen25_05b_lora/checkpoint-72`

### 3.5 推理验证

推理命令来自 README：

```powershell
llamafactory-cli chat configs/qwen25_05b_lora_infer.yaml
```

推理配置 [configs/qwen25_05b_lora_infer.yaml](../configs/qwen25_05b_lora_infer.yaml)：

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

这说明推理时使用 base model + adapter，而不是一个已经合并后的完整模型。当前没有模型合并记录。

### 3.6 训练前后对比

当前项目有 CLI 推理截图 [docs/images/lora_cli_infer.png](images/lora_cli_infer.png)，但没有保存同题 base model 输出和 LoRA 输出的对比表，也没有自动量化指标。因此只能说“完成 adapter 加载和推理验证”，不能说“严格证明效果提升”。

## 4. 数据集与数据构造

### 4.1 数据规模

当前转换后数据：

- 训练集：285 条。
- 验证/评测集：50 条。
- 带关键词评测集：50 条。
- 训练集 `instruction` 唯一数：285，无重复 instruction。
- 训练集 `input` 为空的样本：280 条。
- 验证集 `input` 为空的样本：47 条。
- 训练集平均输出长度约 107 个字符。
- 验证集平均输出长度约 92 个字符。
- `engineering_eval_with_keywords.json` 每条都有 `keywords`，平均约 5.7 个关键词。

### 4.2 数据格式

格式是 Alpaca 风格的 instruction-input-output JSON 数组：

```json
{
  "instruction": "什么是 RAG 系统？",
  "input": "",
  "output": "RAG 是检索增强生成，核心结论是先查资料再让大模型回答..."
}
```

没有 system prompt 字段。没有多轮 messages 字段。不是 ShareGPT 格式。

### 4.3 典型样本

样本 1：RAG 概念

```json
{
  "instruction": "什么是 RAG 系统？",
  "input": "",
  "output": "RAG 是检索增强生成，核心结论是先查资料再让大模型回答..."
}
```

希望模型学习：回答 RAG 问题时先定义概念，再讲文档解析、切分、embedding、向量库、检索、rerank、prompt 拼接。

样本 2：LoRA 小显存优势

```json
{
  "instruction": "LoRA 微调为什么适合小显存环境？",
  "input": "",
  "output": "LoRA 冻结基础模型，只训练少量 adapter 参数，因此显存和存储开销远小于全量微调..."
}
```

希望模型学习：解释 LoRA 时强调冻结基座、训练 adapter、节省显存与存储。

样本 3：带 input 的 RAG 排查

```json
{
  "instruction": "RAG PDF 解析后检索不到内容，应该如何排查？",
  "input": "文档是扫描版设备手册。",
  "output": "先确认解析文本是否为空；扫描版 PDF 需要 OCR，普通文本提取通常无效..."
}
```

希望模型学习：结合输入条件回答，而不是只给泛泛建议。

样本 4：工程无线链路问题

```json
{
  "instruction": "802.11b 测试中 PER 和 BER 有什么区别？",
  "input": "",
  "output": "BER 统计比特错误比例，PER 统计包错误比例..."
}
```

希望模型学习：工程术语解释和测试报告表达。

### 4.4 数据质量判断

优点：

- 字段统一，适合 LLaMA-Factory 训练。
- 样本主题集中在 RAG、Agent、LoRA、工程调试。
- 输出偏工程化，包含排查顺序、参数、注意事项。
- `engineering_eval_with_keywords.json` 为轻量关键词评估预留了数据。

不足：

- 规模很小，285 条训练样本不足以带来稳定能力提升。
- 大部分 `input` 为空，模型更偏学习短问答格式，而不是复杂上下文理解。
- 没有 system prompt，没有多轮对话数据。
- 验证集没有接入训练配置中的 eval 流程。
- 当前只看到简单去字段转换，没有复杂清洗逻辑，如异常输出过滤、长度分布过滤、语义去重。

面试表达：

> 数据集质量能支撑流程验证和风格学习，但不能支撑我宣称模型能力大幅提升。后续我会优先扩大高质量样本、增加多轮和带输入上下文样本，并把 eval 集真正接入自动评测。

## 5. 基座模型选择

当前基座模型是 `Qwen/Qwen2.5-0.5B-Instruct`，配置文件和 adapter 配置都记录了这一点。

选择原因：

- 参数规模小，适合本地快速验证。
- 是 Instruct 模型，已经具备基础指令遵循能力。
- Qwen 模型生态对中文较友好。
- 训练耗时短，本项目实际训练 runtime 为 87.7164 秒。

限制：

- 0.5B 模型能力上限有限，不适合期待复杂推理能力显著提升。
- 小数据 LoRA 更可能学习回答风格和术语分布，而不是获得新能力。
- 对长文本、多轮对话、复杂工具规划的能力有限。

如果换成 Qwen2.5-1.5B 或 7B：

- 1.5B 通常会有更好的语言表达和基础知识，但训练和推理显存增加。
- 7B 能力上限更高，效果可能更好，但对 8GB 级别显存更吃紧，可能需要 QLoRA、低 batch、gradient checkpointing 或云 GPU。
- 更大模型不自动等于效果更好，数据质量和评测设计仍是关键。

面试回答：

> 当前重点是证明训练流程和工程闭环，所以选了 0.5B 小模型降低本地实验成本。如果要追求效果，会优先扩大数据并换更强基座模型，比如 1.5B 或 7B，同时配合 QLoRA 和更严格评测。

## 6. SFT、LoRA、QLoRA 原理与项目实现

SFT 是 supervised fine-tuning，用标准答案监督模型在给定指令下生成期望输出。本项目的数据正是 `instruction/input/output`，训练配置 `stage: sft`。

LoRA 是 low-rank adaptation。它冻结基座模型，在部分线性层旁边插入低秩矩阵，只训练这些增量参数。当前项目真实使用 LoRA，配置为：

- `finetuning_type: lora`
- `lora_rank: 8`
- `lora_alpha: 16`
- `lora_dropout: 0.05`
- `lora_target: q_proj,k_proj,v_proj,o_proj`

adapter 配置 [outputs/qwen25_05b_lora/adapter_config.json](../outputs/qwen25_05b_lora/adapter_config.json) 记录：

- `peft_type: LORA`
- `r: 8`
- `lora_alpha: 16`
- `lora_dropout: 0.05`
- `target_modules: ["q_proj", "o_proj", "v_proj", "k_proj"]`
- `base_model_name_or_path: Qwen/Qwen2.5-0.5B-Instruct`
- `use_qalora: false`

QLoRA 是在量化基座模型的基础上训练 LoRA adapter，常见是 4-bit 量化，用于进一步节省显存。当前项目没有配置 `quantization_bit`，adapter 配置也显示 `use_qalora: false`，所以不能说已经使用 QLoRA。它只能作为后续优化方向。

参数解释：

- `lora_rank/r=8`：低秩矩阵的秩，越大表达能力越强，但参数和显存开销增加。
- `lora_alpha=16`：LoRA 缩放因子，影响 adapter 更新幅度。
- `lora_dropout=0.05`：对 LoRA 分支做 dropout，有助于小数据场景下减少过拟合。
- `target_modules`：当前只作用在注意力投影层 `q_proj/k_proj/v_proj/o_proj`，没有作用到 `gate_proj/up_proj/down_proj`。

为什么推理需要 base model + adapter：

adapter 只保存增量权重，不是完整模型。推理时必须先加载 `Qwen/Qwen2.5-0.5B-Instruct`，再应用 `outputs/qwen25_05b_lora` 中的 adapter。

## 7. 训练配置与关键参数

| 参数 | 当前值 | 控制内容 | 面试回答要点 |
| --- | --- | --- | --- |
| `learning_rate` | `2.0e-4` | 参数更新步长 | LoRA 常用较高学习率；小数据下过高可能过拟合或输出不稳 |
| `num_train_epochs` | `2` | 数据训练轮数 | 训练较短，适合流程验证；不能证明最优 |
| `per_device_train_batch_size` | `1` | 单设备 batch | 降低显存占用，但吞吐较低 |
| `gradient_accumulation_steps` | `8` | 梯度累积 | 等效 batch size 约 8，缓解小显存 batch 小的问题 |
| `cutoff_len` | `512` | 最大序列长度 | 样本较短，512 足够；长文能力未验证 |
| `warmup_ratio` | 未显式配置 | 预热比例 | 当前配置没写，使用框架默认行为，不应编造 |
| `lr_scheduler_type` | 未在 YAML 显式写；训练模型卡记录为 `linear` | 学习率调度 | 日志显示 lr 从约 1.89e-4 线性下降到 8.33e-6 |
| `save_steps` | `50` | 保存间隔 | 产生了 `checkpoint-50` 和最终 `checkpoint-72` |
| `logging_steps` | `5` | 日志间隔 | `trainer_log.jsonl` 每 5 step 记录 loss |
| `fp16` | `true` | 混合精度 | 训练记录显示 Native AMP；节省显存、加速 |
| `bf16` | 未配置 | bf16 混合精度 | 当前没用 bf16 |
| `quantization_bit` | 未配置 | 量化位数 | 当前不是 QLoRA |
| `lora_rank` | `8` | adapter 容量 | 小规模实验的保守选择 |
| `lora_alpha` | `16` | LoRA 缩放 | 与 rank 形成常见 2 倍关系 |
| `lora_dropout` | `0.05` | 正则化 | 小数据下有助于稳定 |
| `lora_target` | `q_proj,k_proj,v_proj,o_proj` | 注入模块 | 只训练注意力投影相关增量 |
| `output_dir` | `outputs/qwen25_05b_lora` | 输出目录 | 保存 adapter、日志、曲线和 checkpoint |
| gradient checkpointing | 未配置 | 显存优化 | 当前没显式启用 |
| flash attention | 未配置 | 注意力加速 | 当前没显式启用 |
| eval | 未启用 | 训练中评估 | `trainer_state.json` 里 `should_evaluate: false`，没有 eval loss |

## 8. 训练过程与运行环境

训练结果来自 [outputs/qwen25_05b_lora/train_results.json](../outputs/qwen25_05b_lora/train_results.json)：

```json
{
  "epoch": 2.0,
  "train_loss": 3.460006362862057,
  "train_runtime": 87.7164,
  "train_samples_per_second": 6.498,
  "train_steps_per_second": 0.821
}
```

训练日志：

- 总步数：72。
- 日志间隔：5 step。
- loss 从前段约 3.86/3.89 降到后段约 3.21-3.30。
- 第 65 step 有轻微回升到 3.2961，属于小数据训练中的正常波动。
- 没有 eval loss、BLEU、ROUGE、accuracy 等记录。

训练产物模型卡 [outputs/qwen25_05b_lora/README.md](../outputs/qwen25_05b_lora/README.md) 记录训练时框架版本：

- PEFT 0.18.0
- Transformers 4.56.2
- Pytorch 2.11.0+cu128
- Datasets 3.6.0
- Tokenizers 0.22.2

当前本机检测结果：

- 当前虚拟环境 Python：3.11.9。
- 当前 `.venv` 中 PyTorch：2.12.0+cpu。
- 当前 `.venv` 中 `torch.cuda.is_available()` 为 False。
- `nvidia-smi` 能看到 NVIDIA GeForce RTX 5060 Laptop GPU，显存约 8151 MiB，驱动 591.86。

这说明当前虚拟环境和训练时环境可能不完全一致。面试中建议说：

> 训练产物记录显示当时使用的是 CUDA 版 PyTorch；当前仓库里的 `.venv` 我检测到是 CPU 版 PyTorch，所以如果要重新跑 CUDA 训练，需要重新确认 PyTorch/CUDA 安装。项目本身保留了训练日志和 adapter 产物。

操作系统：

- 从路径和 shell 看是 Windows + PowerShell。
- 仓库未用文档正式记录完整 OS 版本。

## 9. LLaMA-Factory 相关说明

LLaMA-Factory 是一个大模型微调框架，提供数据加载、模板处理、SFT/LoRA 训练、adapter 保存、推理入口、Web UI 等能力。本项目使用的是命令行训练和 chat 推理。

当前项目真实使用方式：

- 内嵌框架源码目录：`LLaMA-Factory/`。
- 框架版本文件记录：`VERSION = "0.9.6.dev0"`。
- 依赖来自 `LLaMA-Factory/pyproject.toml`，包括 `torch`、`transformers`、`datasets`、`accelerate`、`peft`、`trl`、`gradio` 等。
- 项目训练命令：`llamafactory-cli train configs/qwen25_05b_lora_sft.yaml`。
- 项目推理命令：`llamafactory-cli chat configs/qwen25_05b_lora_infer.yaml`。
- 数据集注册文件：`data/dataset_info.json`。

为什么使用它：

- 避免手写训练循环。
- 用 YAML 管理模型、数据、模板、LoRA 和输出目录。
- 标准化 adapter 保存和加载。
- 后续容易扩展到导出、合并、Web UI、API 或更复杂评估。

当前是否真正跑通：

已跑通训练和 CLI adapter 推理。证据包括 `train_results.json`、`trainer_log.jsonl`、`adapter_config.json`、`adapter_model.safetensors`、`training_loss.png`、`lora_cli_infer.png`。

当前未跑通或未实现：

- Web UI 演示。
- API 部署。
- 模型合并导出。
- 自动评估脚本。
- DPO/PPO/RLHF。

## 10. 训练前后效果对比

当前有：

- 训练 loss 曲线。
- LoRA CLI 推理截图。
- 50 条 eval 数据。
- 50 条带 keywords 的 eval 数据。

当前没有：

- base model 与 LoRA model 同题输出对比表。
- 自动评测脚本。
- BLEU/ROUGE/准确率/关键词命中率结果。
- 人工打分表。

推理截图中的问题包括：

- “工程项目中如何判断一次仿真流程是否成功？”
- “工程资料问答场景中，为什么需要构造 instruction 数据？”
- “请解释 LoRA 微调相比全量微调的优势。”

截图能证明模型能通过 `llamafactory-cli chat` 加载 adapter 并回答，但不能证明泛化能力显著提升。尤其第三条回答里有部分表述不够严谨，因此面试中应该说：

> 效果上我只做了初步验证：loss 有下降，adapter 可以加载，回答风格更偏工程化。但由于没有保存严格的 base/LoRA 对比和自动指标，我不会说效果显著提升。这个项目当前价值主要是流程闭环和问题分析。

可能导致效果一般的原因：

- 数据规模小，只有 285 条训练样本。
- 基座模型小，0.5B 能力上限有限。
- 多数样本 `input` 为空，复杂上下文学习不足。
- 没有系统评测和早停。
- 没有多组超参对比。
- 可能更多学习了回答格式，而不是实质能力提升。

## 11. 项目评测方式

当前评测状态：

- 有评测数据：`engineering_eval.json`。
- 有带关键词评测数据：`engineering_eval_with_keywords.json`。
- 没有评测脚本。
- 没有自动指标结果。
- 没有人工打分结果。
- 没有训练前后对比表。

后续合理评测设计：

- 同题对比 base model 与 LoRA model 输出。
- 用 `engineering_eval_with_keywords.json` 做关键词命中率。
- 人工评分维度：正确性、结构化程度、术语准确性、排查步骤完整性、幻觉程度。
- 记录 LoRA 是否只是套用格式，还是真的提高回答质量。
- 增加未见场景 eval，检查泛化能力。

可以补一个轻量自动评测脚本，例如读取 eval_with_keywords，分别调用 base 和 adapter，统计输出中关键词命中比例。但当前项目尚未实现。

## 12. 推理与部署

当前推理：

- 支持 CLI 推理。
- 使用 `llamafactory-cli chat configs/qwen25_05b_lora_infer.yaml`。
- 使用 base model + adapter。
- `adapter_name_or_path: outputs/qwen25_05b_lora`。
- 推理后端为 `huggingface`。

当前未实现：

- LoRA 权重合并。
- 批量推理脚本。
- Web UI 演示。
- FastAPI 或 OpenAI-compatible API。
- vLLM 部署。
- Ollama 导出。
- 量化推理。

后续部署方向：

- 使用 LLaMA-Factory export/merge 配置合并 LoRA 权重。
- 用 Transformers pipeline 做最小本地推理脚本。
- 用 FastAPI 包一层 HTTP 服务。
- 如果模型变大，考虑 vLLM 或 SGLang。
- 如果要桌面演示，可以用 Gradio Web UI。

## 13. 项目中做过的优化

| 优化点 | 原问题 | 做法 | 结果/证据 |
| --- | --- | --- | --- |
| 数据格式转换 | 旧项目是 JSONL，LLaMA-Factory 需要注册后读取 | `convert_dataset.py` 转成 JSON 数组 | 生成 `engineering_train.json` 等 |
| 字段映射 | LLaMA-Factory 不知道字段含义 | `dataset_info.json` 映射 prompt/query/response | `engineering_train` 可被训练配置引用 |
| 配置化训练 | 手写训练脚本维护成本高 | 使用 `qwen25_05b_lora_sft.yaml` | 训练命令简洁 |
| LoRA 小显存训练 | 全量微调成本高 | `finetuning_type: lora`，rank 8 | adapter 权重约 4.35 MB |
| batch 显存控制 | 单设备显存有限 | batch size 1 + gradient accumulation 8 | 等效 batch 约 8 |
| 训练/推理配置拆分 | chat 读取训练参数可能报未使用字段 | 单独写 `qwen25_05b_lora_infer.yaml` | CLI 推理截图可用 |
| 训练日志记录 | 需要证明训练确实完成 | 保存 `trainer_log.jsonl`、`trainer_state.json` | 可追踪 loss 与 step |
| loss 曲线保存 | 面试展示需要直观证据 | `plot_loss: true` | `training_loss.png` |
| Git 忽略策略 | 避免提交权重和缓存 | `.gitignore` 忽略 `.venv`、checkpoint、safetensors 等 | 仓库更适合展示 |

## 14. 项目技术栈及作用

真实使用：

- Python：数据转换脚本和 LLaMA-Factory 运行环境。
- JSON/JSONL：instruction 数据存储与转换。
- PyTorch：底层训练框架。
- Transformers：加载 Qwen 模型和 tokenizer。
- PEFT：LoRA adapter 注入与保存。
- LLaMA-Factory：配置化 SFT/LoRA 训练和 CLI 推理。
- Datasets：LLaMA-Factory 数据处理依赖。
- Accelerate：训练加速/设备调度依赖。
- Tokenizers/SentencePiece：模型 tokenizer 相关能力。
- CUDA：训练产物记录显示当时使用 CUDA 版 PyTorch；当前 `.venv` 不是 CUDA 版。

只作为框架依赖或后续可用，但当前项目未实际展示：

- Gradio：LLaMA-Factory 支持 Web UI，但本项目没有 Web UI 截图或启动记录。
- bitsandbytes：当前没有 `quantization_bit`，不能说使用了 QLoRA/bitsandbytes 量化训练。
- vLLM/SGLang：当前未部署。
- FastAPI：当前未写 API 服务。

## 15. 项目不足和后续升级方向

主要不足：

- 基座模型小，0.5B 能力上限有限。
- 训练集只有 285 条，数据规模偏小。
- 大部分样本没有 `input`，复杂场景覆盖不足。
- 没有 system prompt 和多轮对话数据。
- 没有把 eval 集接入训练过程。
- 没有 base/LoRA 严格同题对比。
- 没有自动评测脚本和指标。
- 没有模型合并、导出和服务化部署。
- 没有 QLoRA、DPO、RLHF、PPO。
- 当前环境记录不完全，训练时 CUDA 环境和当前 `.venv` 状态可能不一致。

后续升级：

- 扩充高质量工程问答数据。
- 增加多轮、带上下文、真实故障案例样本。
- 把 `engineering_eval.json` 接入 eval。
- 基于 `keywords` 实现关键词命中率评估。
- 保存 base/LoRA 同题对比表。
- 对比不同 rank、learning rate、epoch。
- 尝试 QLoRA 降低显存。
- 换 Qwen2.5-1.5B 或 7B 做效果对比。
- 合并 adapter 并提供 FastAPI/Gradio 演示。
- 与 RAG/Agent 结合，例如用 RAG 提供知识，LoRA 负责稳定工程回答风格。

## 16. 和 RAG、Agent 项目的区别

RAG 项目解决“模型不知道或资料经常变化”的问题，通过检索外部知识补充上下文，不改模型参数。

Agent 项目解决“需要调用工具完成任务”的问题，让模型能规划步骤、调用工具、读取工具返回、继续决策。

LoRA/SFT 项目解决“希望模型学习某类回答格式、术语和任务风格”的问题，会训练 adapter 增量参数。

三者组合介绍：

> 我的项目组合覆盖了大模型应用的三个层面：RAG 解决知识接入和可追溯问答，Agent 解决工具调用和流程执行，LoRA/SFT 解决轻量后训练和回答风格适配。第三个项目我会作为补充项目讲，说明我不仅会调用模型，也了解模型后训练的基本工程流程。

第三个项目建议作为补充项目，不建议压过 RAG 和 Agent。它的亮点是流程完整、表达诚实，适合证明学习能力和工程闭环意识。

## 17. 面试官可能会问的 48 个问题与参考回答

### 项目背景类

1. 这个项目一句话是什么？
   - 这是一个基于 LLaMA-Factory 和 Qwen2.5-0.5B-Instruct 的 LoRA/SFT 工程问答微调实验，重点是跑通数据转换、训练、adapter 保存和 CLI 推理闭环。

2. 这个项目解决什么问题？
   - 它尝试让模型更熟悉 RAG、Agent、LoRA、工程调试这类问答的表达方式，但当前更偏流程验证，不是生产级能力增强。

3. 为什么做这个项目？
   - 前两个项目偏应用层，这个项目补充后训练理解，证明我知道 instruction 数据、LoRA 参数、adapter 保存和加载推理是怎么串起来的。

4. 项目最大亮点是什么？
   - 用 LLaMA-Factory 把旧 JSONL 数据迁移成配置化训练流程，并保留了训练日志、loss 曲线和 CLI 推理证据。

### 数据集类

5. 数据从哪里来？
   - 来源是旧版手写 PEFT 项目的 JSONL 数据。当前仓库保存转换后的 JSON 数据，原始文件需由用户放入 `data/raw/` 或通过命令行参数指定。

6. 数据规模多大？
   - 训练集 285 条，验证/评测集 50 条，带关键词评测集 50 条。

7. 数据格式是什么？
   - Alpaca 风格的 `instruction/input/output` JSON 数组，不是 ShareGPT 多轮格式。

8. 有没有 system prompt？
   - 没有。当前数据只有 instruction、input、output，部分 eval 数据额外有 keywords。

9. 有没有去重？
   - 我统计到训练集 instruction 唯一数是 285，和总数一致；但脚本本身没有写复杂语义去重，只做格式转换。

10. 数据清洗做了什么？
    - 当前脚本主要做 JSONL 读取、空行跳过、字段抽取和 JSON 数组写出，没有复杂清洗规则。

11. 数据质量最大问题是什么？
    - 规模小，多数 input 为空，偏短问答风格，难以支撑复杂推理或长上下文能力提升。

12. `engineering_eval_with_keywords.json` 有什么用？
    - 它保留 keywords，后续可以做关键词命中率或覆盖度评估，但当前还没有实现评测脚本。

### SFT / LoRA / QLoRA 原理类

13. SFT 是什么？
    - SFT 是监督微调，用标准答案训练模型在给定指令下输出期望回答。本项目配置 `stage: sft`。

14. LoRA 是什么？
    - LoRA 冻结基座模型，只在目标线性层训练低秩增量矩阵，降低显存和存储成本。

15. 当前项目用的是 LoRA 还是 QLoRA？
    - 当前实际用的是 LoRA，不是 QLoRA。配置没有 `quantization_bit`，adapter 配置里 `use_qalora: false`。

16. QLoRA 是什么？
    - QLoRA 是量化基座模型后训练 LoRA adapter，常用于 4-bit 量化节省显存。本项目只是后续可考虑。

17. LoRA adapter 保存了什么？
    - 保存的是增量权重和配置，例如 `adapter_model.safetensors`、`adapter_config.json`，不是完整模型。

18. 为什么推理要 base model + adapter？
    - adapter 不是完整模型，需要加载训练时对应的 `Qwen/Qwen2.5-0.5B-Instruct`，再应用 adapter。

19. LoRA 加在哪些模块？
    - 当前配置是 `q_proj,k_proj,v_proj,o_proj`，也就是注意力投影相关模块。

20. rank、alpha、dropout 怎么解释？
    - rank 控制 adapter 容量，alpha 控制缩放强度，dropout 是正则化。当前分别是 8、16、0.05。

### 基座模型选择类

21. 为什么选 Qwen2.5-0.5B-Instruct？
    - 它小、中文友好、指令能力已有基础，适合本地快速验证 LoRA/SFT 流程。

22. 0.5B 的限制是什么？
    - 能力上限有限，小数据训练更可能学习风格，不一定显著提升复杂推理。

23. 换 7B 会怎样？
    - 能力上限更高，但显存和训练成本更高，可能需要 QLoRA 或云 GPU。

24. 为什么不用云服务器？
    - 当前目标是本地流程验证，不是追求最强效果；如果做更强效果实验，再考虑云 GPU。

### 训练配置类

25. 学习率是多少？
    - `2.0e-4`。LoRA 常用比全量微调更高的学习率，但小数据下要注意过拟合。

26. batch 怎么设置？
    - 单设备 batch size 是 1，gradient accumulation 是 8，等效 batch 约 8。

27. 训练几轮？
    - 2 epoch，总共 72 step。

28. cutoff_len 是多少？
    - 512。因为当前样本普遍较短，所以够用，但不代表长文本能力已验证。

29. 有没有启用 fp16？
    - 训练配置里 `fp16: true`，训练模型卡记录 Native AMP。

30. 有没有启用 gradient checkpointing 或 flash attention？
    - 当前配置没有显式启用，不能说用了。

31. 有没有 eval？
    - 训练配置没有接入 eval 数据，`trainer_state.json` 显示 `should_evaluate: false`，没有 eval loss。

### LLaMA-Factory 类

32. 为什么用 LLaMA-Factory？
    - 它把数据、模板、训练参数、LoRA 配置、保存和推理流程标准化，减少手写训练循环。

33. 数据集怎么注册？
    - 在 `data/dataset_info.json` 注册 `engineering_train`，映射 prompt/query/response 到 instruction/input/output。

34. 如何启动训练？
    - `llamafactory-cli train configs/qwen25_05b_lora_sft.yaml`。

35. 如何启动推理？
    - `llamafactory-cli chat configs/qwen25_05b_lora_infer.yaml`。

36. 和手写 PEFT 比有什么优势？
    - 更工程化、配置集中、训练和推理入口稳定，也便于后续扩展评估和导出。

### 训练过程和环境类

37. 训练耗时多久？
    - `train_results.json` 记录 runtime 约 87.7 秒。

38. loss 是否下降？
    - 日志显示 loss 从前段约 3.86/3.89 降到后段约 3.21-3.30，整体下降，但没有 eval loss。

39. 保存了 checkpoint 吗？
    - 保存了 `checkpoint-50` 和 `checkpoint-72`，同时输出目录下有最终 adapter。

40. 当前环境 CUDA 可用吗？
    - 当前 `.venv` 检测是 CPU 版 PyTorch，CUDA 不可用；但训练产物模型卡记录训练时是 PyTorch 2.11.0+cu128。要复现实验需要重新确认 CUDA 版依赖。

### 推理部署类

41. 当前支持什么推理？
    - 支持 LLaMA-Factory CLI chat 推理，使用 base model + adapter。

42. 有没有合并 LoRA？
    - 没有合并记录。当前是 adapter 方式加载。

43. 有没有 API 或 Web UI？
    - 当前项目没有 API 和 Web UI，只保留 CLI 推理截图。

44. 后续如何部署？
    - 可以先合并 adapter，或用 Transformers/FastAPI 加载 base+adapter；更大模型可考虑 vLLM 或 SGLang。

### 效果评测类

45. 微调效果怎么样？
    - 训练 loss 下降，adapter 能加载并回答工程问题，但没有严格 base/LoRA 对比，所以我只说流程跑通和初步可用，不说显著提升。

46. 有没有定量指标？
    - 当前没有 BLEU、ROUGE、准确率或关键词命中率结果。后续可以基于 keywords 做轻量指标。

47. 效果一般可能是什么原因？
    - 数据少、模型小、input 样本少、没有 eval 和早停，也没有多组超参对比。

### 个人贡献与真实性类

48. 这个项目是不是你自己做的？
    - 我主要完成了数据迁移脚本、LLaMA-Factory 数据集注册、训练/推理 YAML 配置、训练运行、日志和截图整理。LLaMA-Factory 是开源框架，我没有把框架源码说成自己实现。

## 18. 面试时的讲法

### 30 秒介绍

我做了一个轻量 LoRA/SFT 后训练实践项目，基座模型是 Qwen2.5-0.5B-Instruct，框架用 LLaMA-Factory。项目把旧 JSONL 工程问答数据转换成 instruction-input-output JSON，注册到 LLaMA-Factory，配置 LoRA 参数完成训练，并保存 adapter，通过 CLI 加载 base model + adapter 做推理验证。这个项目重点是跑通后训练闭环，我不会夸大成生产级训练平台。

### 1 分钟介绍

这个项目是我对大模型后训练流程的实践补充。数据主要是 RAG、Agent、LoRA 和工程调试类问答，训练集 285 条，验证集 50 条。我写了 `convert_dataset.py` 把旧项目 JSONL 转成 LLaMA-Factory 可读取的 JSON 数组，并通过 `dataset_info.json` 做字段映射。训练配置里使用 `Qwen/Qwen2.5-0.5B-Instruct`，`stage=sft`，`finetuning_type=lora`，rank 8，alpha 16，dropout 0.05，目标模块是 `q_proj/k_proj/v_proj/o_proj`。训练完成后保存了 adapter、trainer log、loss 曲线，并用 `llamafactory-cli chat` 加载 adapter 做 CLI 推理。当前没有严格自动评测，所以我把它定位为后训练流程验证项目。

### 3 分钟介绍

这个项目的背景是：我前面做过 RAG 和 Agent，更偏应用层；为了补齐模型后训练理解，我做了一个 LoRA/SFT 的轻量实践。项目不是从零手写 Trainer，而是使用 LLaMA-Factory，把重点放在数据格式、配置、训练产物和推理闭环上。

数据侧，原始数据来自旧版 PEFT 项目的 JSONL，当前仓库通过 `scripts/convert_dataset.py` 转换成 `engineering_train.json`、`engineering_eval.json` 和 `engineering_eval_with_keywords.json`。训练集 285 条，验证集 50 条，格式是 `instruction/input/output`，没有 system prompt，也不是多轮 ShareGPT 格式。`dataset_info.json` 注册了 `engineering_train`，把 `instruction` 映射成 prompt、`input` 映射成 query、`output` 映射成 response。

训练侧，基座模型是 `Qwen/Qwen2.5-0.5B-Instruct`，选择它主要是因为小、中文友好、适合本地快速验证流程。训练配置是 `configs/qwen25_05b_lora_sft.yaml`，核心参数包括 `learning_rate=2e-4`、`num_train_epochs=2`、`per_device_train_batch_size=1`、`gradient_accumulation_steps=8`、`cutoff_len=512`、`fp16=true`。LoRA 参数是 rank 8、alpha 16、dropout 0.05，目标模块是 q/k/v/o projection。当前没有配置 quantization_bit，所以不是 QLoRA。

结果侧，训练跑完 72 step，runtime 约 87.7 秒，train loss 约 3.46，日志中 loss 整体下降。输出目录保存了 adapter 配置、adapter 权重、checkpoint、trainer log 和 loss 曲线。推理使用 `configs/qwen25_05b_lora_infer.yaml`，通过 `adapter_name_or_path` 加载 `outputs/qwen25_05b_lora`，也就是 base model + adapter 的方式。当前已经有 CLI 推理截图，但还没有严格的 base model 与 LoRA model 同题评估，所以我不会说效果显著提升。这个项目最适合证明我理解轻量后训练的完整流程和限制。

### 常见追问回答

问：为什么做 LoRA，不直接 RAG？

答：RAG 和 LoRA 解决的问题不同。RAG 适合引入外部知识并保持可更新，不改模型参数；LoRA 适合让模型学习特定任务格式、术语表达和回答风格。我的 RAG 项目解决知识接入，这个 LoRA 项目补充后训练理解。

问：微调效果怎么样？

答：从日志看 loss 有下降，adapter 能正常加载并回答工程问题。但我没有做严格 base/LoRA 自动对比，所以不会说效果大幅提升。当前价值主要是流程闭环，后续要补关键词命中率和人工评分。

问：为什么不用 RLHF/PPO？

答：当前没有偏好数据、奖励模型和人类反馈流程。SFT/LoRA 更适合现有 instruction 数据，也更符合本地资源条件。RLHF/PPO 不适合作为第一版轻量实践直接上。

问：是不是你自己做的？

答：框架是开源 LLaMA-Factory，我做的是项目数据迁移、数据集注册、训练/推理配置、训练运行和结果整理。我会区分自己实现和框架能力。

问：最大亮点是什么？

答：把旧 PEFT 数据迁移到 LLaMA-Factory 标准流程，并留下了可复现的配置、adapter 产物、loss 日志和 CLI 推理证据。

问：最大不足是什么？

答：数据规模小，模型小，评测体系还不完善，没有严格证明效果提升。这个不足我会主动说明，并给出后续扩数据、自动评测和更强基座模型的方案。

## 19. 不能乱说的点

面试中不要说：

- 不要说模型效果大幅提升，因为没有严格对比评测。
- 不要说用了 QLoRA，因为没有 `quantization_bit`，`use_qalora` 也是 false。
- 不要说做过 RLHF/PPO/DPO，因为项目没有偏好优化流程。
- 不要说做过全量微调，因为配置是 `finetuning_type: lora`。
- 不要说有生产级 API 部署，因为当前只有 CLI 推理。
- 不要说有 Web UI 演示，因为当前没有启动记录或截图。
- 不要说使用了真实企业业务数据，因为当前只是工程问答实践数据。
- 不要说有分布式训练经验，因为当前是本地轻量训练。
- 不要说已经合并并发布完整模型，因为当前是 adapter 加载方式。
- 不要把 LLaMA-Factory 的源码和能力说成自己从零实现。

## 20. 最后总结

这个项目是一个实习面试中很适合作为补充展示的轻量后训练项目。它能证明你具备：

- instruction 数据格式理解。
- JSONL 到训练格式的数据处理能力。
- LLaMA-Factory 配置化训练能力。
- LoRA/SFT 基本原理理解。
- adapter 保存和加载推理理解。
- 训练日志和实验结果边界意识。
- 对“已实现 / 未实现 / 后续优化”的诚实表达能力。

它对 AI 实习岗位的价值在于：你不是只会调 API 或搭 RAG，也知道模型参数高效微调的基本工程链路。但面试策略上，建议主讲更能落地的 RAG/Agent 项目，把这个 LoRA 项目作为第三个补充项目，用来回答“你是否了解后训练”这一类问题。
