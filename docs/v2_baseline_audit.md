# V2.0 基线审计报告

> 审计日期：2026-07-14
>
> 审计范围：项目根目录下的 README、`.gitignore`、`configs/`、`data/`、`scripts/`、`outputs/`、`docs/`，以及内嵌 `LLaMA-Factory/` 的目录形态、版本和 Git 归属。
>
> 审计约束：本次只做静态审计、只读统计和规划；未训练模型、未下载模型或依赖、未改动报告之外的项目文件。

## 1. 当前项目真实状态

当前项目是一个已经完成一次训练和 CLI 加载验证、但尚未建立独立可复现与公平评测闭环的 LoRA/SFT 实验仓库。

| 项目 | 审计结论 |
| --- | --- |
| 基座模型 | `Qwen/Qwen2.5-0.5B-Instruct` |
| 训练方式 | LLaMA-Factory `stage: sft` + PEFT LoRA |
| 训练规模 | 285 条训练样本，2 epoch，72 step |
| 训练结果 | `train_loss=3.460006362862057`，runtime 约 87.72 秒 |
| Adapter | 最终权重存在，约 4.35 MB，配置和张量结构完整 |
| 验证指标 | 没有 `eval_loss`，没有任何训练中验证记录 |
| 推理 | 已有 LoRA CLI chat 配置和截图；没有 Base 同题批量推理 |
| 自动评测 | 缺失；只有评测数据和关键词标注，没有执行代码或结果 |
| 独立可复现 | 不满足。存在旧电脑绝对路径、缺失环境锁定、异常 gitlink、原始数据缺失 |
| Git 大文件风险 | 已实际提交 74.8 MiB 训练产物；`.gitignore` 不能自动取消已跟踪文件 |
| 效果结论边界 | 只能证明训练完成、loss 下降趋势和 Adapter 可加载，不能证明 LoRA 优于 Base |

最严重的基线问题是：

1. 根仓库将 `LLaMA-Factory` 记录成 mode `160000` 的 gitlink，但没有 `.gitmodules`；当前电脑有完整嵌套仓库，不代表重新克隆后能恢复框架源码。
2. 当前没有 Base/LoRA 固定测试集批量对比，且唯一 LoRA 推理配置默认启用随机采样，不能形成公平、可重复的效果结论。
3. 评测集虽无完全重复，但与训练集存在大量同主题改写和多组明显近义题；关键词标注也不能直接作为“全部命中”的硬规则，评测独立性与标注口径均需先清理。

## 2. 项目结构

### 2.1 当前真实核心结构

以下只展示项目自有核心文件和框架顶层，不展开 `.git`、`.venv`、缓存及 LLaMA-Factory 的大量内部源码：

```text
.
├── .gitignore
├── README.md
├── configs/
│   ├── qwen25_05b_lora_infer.yaml
│   └── qwen25_05b_lora_sft.yaml
├── data/
│   ├── dataset_info.json
│   ├── engineering_train.json
│   ├── engineering_eval.json
│   └── engineering_eval_with_keywords.json
├── docs/
│   ├── lora_interview_technical_note.md
│   └── images/
│       ├── lora_cli_infer.png
│       └── training_loss.png
├── LLaMA-Factory/                    # 当前磁盘上是完整嵌套 Git 工作树
│   ├── LICENSE
│   ├── pyproject.toml
│   ├── requirements/
│   ├── src/llamafactory/
│   ├── examples/
│   ├── scripts/
│   ├── tests/
│   └── ...
├── outputs/
│   └── qwen25_05b_lora/
│       ├── checkpoint-50/            # 16 个文件，含权重、optimizer、RNG、trainer state
│       ├── checkpoint-72/            # 16 个文件，含权重、optimizer、RNG、trainer state
│       ├── adapter_config.json
│       ├── adapter_model.safetensors
│       ├── added_tokens.json
│       ├── all_results.json
│       ├── chat_template.jinja
│       ├── merges.txt
│       ├── README.md
│       ├── special_tokens_map.json
│       ├── tokenizer.json
│       ├── tokenizer_config.json
│       ├── train_results.json
│       ├── trainer_log.jsonl
│       ├── trainer_state.json
│       ├── training_args.bin
│       ├── training_loss.png
│       └── vocab.json
└── scripts/
    └── convert_dataset.py
```

README 中的结构是“展示用精简结构”，并非当前真实结构：它遗漏了 `docs/lora_interview_technical_note.md`、两个 checkpoint、Adapter 权重、tokenizer、trainer state/log 等实际文件。

### 2.2 LLaMA-Factory 是否完整内嵌

当前磁盘目录中存在完整 LLaMA-Factory 源码工作树，包括 `src/`、`examples/`、`tests/`、`requirements/`、`pyproject.toml` 和 `LICENSE`。嵌套仓库信息为：

- commit：`cabe59a343c89e343dd731798ea21f6fdf9989ca`
- describe：`v0.9.5-8-gcabe59a3`
- 源码版本常量：`0.9.6.dev0`
- upstream：`https://github.com/hiyouga/LLaMA-Factory.git`

但根仓库没有逐文件内嵌这些源码，而是把 `LLaMA-Factory` 记录成 gitlink：

```text
160000 cabe59a343c89e343dd731798ea21f6fdf9989ca LLaMA-Factory
```

同时根目录缺少 `.gitmodules`。因此结论是：**当前电脑上有完整源码，但根仓库的分发状态既不是规范 submodule，也不是普通 vendored 源码；重新克隆的独立可复现性存在 P0 缺陷。**

### 2.3 README 命令与目录一致性

| README 命令 | 当前目录下结论 | 换机/新克隆结论 |
| --- | --- | --- |
| `.\.venv\Scripts\activate` | 当前有根目录 `.venv`，路径可成立 | README 没有创建环境步骤；`.venv` 被忽略，不能依赖其存在 |
| `cd LLaMA-Factory; pip install -e ".[torch,metrics]"` | 当前完整嵌套目录下可成立 | 缺失 `.gitmodules` 时无法保证目录内容可恢复 |
| `python scripts/convert_dataset.py` | 脚本存在 | 会读取旧电脑绝对路径，仓库又不含原始 JSONL，无法独立执行 |
| `llamafactory-cli train configs/qwen25_05b_lora_sft.yaml` | 从项目根目录运行时，配置相对路径一致 | 依赖框架成功安装、外部 Base 模型可获得和正确 CUDA 环境 |
| `llamafactory-cli chat configs/qwen25_05b_lora_infer.yaml` | 当前 Adapter 路径存在，且截图证明运行过 | 仍依赖框架、Base 模型；没有 Base-only 对照配置 |

### 2.4 硬编码路径与旧项目引用

发现明确的旧电脑绝对路径：

```text
<legacy-project>/data/train.jsonl
<legacy-project>/data/eval.jsonl
```

涉及：

- `scripts/convert_dataset.py`
- `README.md`
- `docs/lora_interview_technical_note.md`

其中脚本的 `OLD_DATA_DIR` 会直接影响运行，属于 P0 可移植性问题；文档中的路径则会固化个人电脑信息。当前仓库只保留转换后的 JSON，没有原始 `train.jsonl`/`eval.jsonl`，因此无法从原始输入重放数据转换。

数据内容中还出现 `prepare_dataset.py`，但当前仓库并不存在该脚本。它是评测样本内容与当前项目实现不一致的例子，应在 V2 测试集清理时修正。

### 2.5 依赖与环境记录

- 根目录没有 `requirements.txt`、`pyproject.toml`、lockfile、`environment.yml` 或可机器执行的环境快照。
- 内嵌 `LLaMA-Factory/pyproject.toml` 有依赖范围，但不是本项目的锁定环境，且 Python 要求已变为 `>=3.11`。
- 训练产物 `outputs/qwen25_05b_lora/README.md` 记录了部分实际版本：PEFT 0.18.0、Transformers 4.56.2、PyTorch 2.11.0+cu128、Datasets 3.6.0、Tokenizers 0.22.2。
- 没有完整记录 Python 小版本、CUDA Toolkit/driver、GPU、操作系统、LLaMA-Factory commit 与训练命令快照的统一环境文件。
- Base 模型只写仓库名，没有固定 Hugging Face revision/commit；Adapter 配置中的 `revision` 也是 `null`。

### 2.6 Git 训练产物风险

`.gitignore` 已写入 `*.safetensors`、checkpoint、optimizer、tokenizer 所在 outputs 目录等规则，但这些规则加入前文件已经被 Git 跟踪。当前 `git ls-files outputs` 显示：

- 已跟踪文件：48 个
- 已跟踪总大小：78,434,386 bytes，约 74.8 MiB
- 包含 3 份 `adapter_model.safetensors`
- 包含 2 份 `optimizer.pt`、RNG/scaler/scheduler 状态
- 包含 3 份约 11.4 MB 的 `tokenizer.json`
- 包含两个完整 checkpoint

因此 README 中“权重和 checkpoint 不建议普通提交”是正确建议，但当前 Git 实际状态与建议相反。仅修改 `.gitignore` 不能解决已提交历史和已跟踪文件。

## 3. 数据质量统计

### 3.1 统计口径

- 长度按 Python Unicode 字符数统计，不等同于 tokenizer token 数。
- 空值包括字段缺失、`null`、空字符串或空列表。
- “归一化重复”采用 NFKC、统一大小写、移除所有空白和 Unicode 标点后完全比较。
- “词面近似”采用归一化后的字符序列相似度；它只是风险筛查，不等同于语义模型判断。
- 输出过短阈值定义为 `0 < 长度 < 20` 字符；过长阈值定义为 `>300` 字符，并额外检查 `>512` 字符。阈值是本次审计规则，不是 LLaMA-Factory token 截断规则。

### 3.2 文件、字段与空值

| 文件 | 样本数 | 实际字段 | instruction 空 | input 空 | output 空 | keywords 缺失/空 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `engineering_train.json` | 285 | `instruction,input,output` | 0（0%） | 280（98.25%） | 0（0%） | 285（100%，字段不存在） |
| `engineering_eval.json` | 50 | `instruction,input,output` | 0（0%） | 47（94.00%） | 0（0%） | 50（100%，字段不存在） |
| `engineering_eval_with_keywords.json` | 50 | `instruction,input,output,keywords` | 0（0%） | 47（94.00%） | 0（0%） | 0（0%） |
| `dataset_info.json` | 1 个数据集登记 | 只登记 `engineering_train` | 不适用 | 不适用 | 不适用 | 不适用 |

所有三个数据文件均为合法 JSON 数组；同一文件内记录字段形状一致，文本字段类型一致。`engineering_eval_with_keywords.json` 的 50 个 `keywords` 均为字符串列表。

`dataset_info.json` 当前映射正确：

```text
prompt -> instruction
query -> input
response -> output
```

但它没有登记 `engineering_eval` 或 `engineering_eval_with_keywords`，所以评测文件虽存在，尚不能直接作为当前训练配置的 `eval_dataset` 名称使用。

### 3.3 字段长度

格式为“平均 / 中位数 / 最短 / 最长”，单位为字符。

| 文件 | instruction | input | output | keywords 总字符数 |
| --- | --- | --- | --- | --- |
| `engineering_train.json` | 20.61 / 20 / 8 / 44 | 0.34 / 0 / 0 / 23 | 107.31 / 105 / 52 / 200 | 不存在 |
| `engineering_eval.json` | 23.44 / 22 / 13 / 48 | 1.18 / 0 / 0 / 28 | 91.72 / 87 / 48 / 163 | 不存在 |
| `engineering_eval_with_keywords.json` | 23.44 / 22 / 13 / 48 | 1.18 / 0 / 0 / 28 | 91.72 / 87 / 48 / 163 | 31.10 / 28.5 / 14 / 69 |

输出长度异常统计：

| 文件 | output 为空 | 过短 `<20` | 过长 `>300` | 很长 `>512` |
| --- | ---: | ---: | ---: | ---: |
| `engineering_train.json` | 0 | 0 | 0 | 0 |
| `engineering_eval.json` | 0 | 0 | 0 | 0 |
| `engineering_eval_with_keywords.json` | 0 | 0 | 0 | 0 |

长度分布整齐，没有空答案或极端长短值；但所有 output 都是单段文本，没有换行、编号列表、项目符号、JSON 或表格。这会让 SFT 更偏向学习单段说明文，而不是 README 所说的“结构化回答方式”。

### 3.4 文件内重复

| 文件 | instruction 完全重复 | instruction+input 完全重复 | 归一化 instruction 重复 | 归一化 instruction+input 重复 |
| --- | ---: | ---: | ---: | ---: |
| `engineering_train.json` | 0 | 0 | 0 | 0 |
| `engineering_eval.json` | 0 | 0 | 0 | 0 |
| `engineering_eval_with_keywords.json` | 0 | 0 | 0 | 0 |

在更宽松的文件内词面相似度阈值 `>=0.85` 下，训练集有两组高相似题：

- “RAG 中文本块太大会有什么问题？”与“RAG 中文本块太小会有什么问题？”（0.933）
- “802.11b 包检测门限太低会怎样？”与“802.11b 包检测门限太高会怎样？”（0.938）

这两组是成对对照题，语义方向相反，不应机械删除。评测集内部没有达到该阈值的非完全重复题。

### 3.5 Keywords 质量

`engineering_eval_with_keywords.json`：

- 平均关键词数：5.72
- 中位数：6
- 最少：5
- 最多：6
- 空 keywords 样本：0
- 单条列表内部重复关键词：0

但若使用最简单的大小写不敏感子串匹配，标准答案本身对关键词的平均覆盖率只有 75.47%，仅 5/50 个标准答案包含全部关键词。例如若把问题主题词 `RAG`、`Agent`、`802.11b` 也设成强制答案关键词，标准答案常常会省略它们。因此当前关键词不能未经校准就用于“全部命中才合格”的规则；应区分必选关键词、可选同义词、问题标签，并先保证 reference answer 能通过预期规则。

### 3.6 内容类别

以下为基于 instruction 关键词的互斥启发式分类，适合描述分布，不代表人工语义标注金标准：

| 类别 | 训练集 | 评测集 | 说明 |
| --- | ---: | ---: | --- |
| RAG | 64（22.46%） | 10（20%） | 切分、embedding、检索、rerank、引用、入库 |
| Agent / LangGraph | 54（18.95%） | 10（20%） | state、节点、工具、路由、checkpoint、安全 |
| LoRA / SFT / 模型训练 | 55（19.30%） | 10（20%） | PEFT、Adapter、参数、loss、训练与推理 |
| 802.11b / 无线通信工程 | 55（19.30%） | 9（18%） | AGC、同步、频偏、BER/PER、CCK、链路 |
| Python / Git / 环境配置 | 37（12.98%） | 7（14%） | pip、VS Code、CUDA、路径、代理、版本 |
| 通用工程 / 日志与故障排查 | 20（7.02%） | 4（8%） | 调试方法、日志、README、接口、回归 |

按功能特征粗筛，训练集约 95/285、评测集约 19/50 是“排查/失败/错误/异常”类问法，说明数据有较多排障知识问答；但没有真实 traceback、日志片段、命令输出或长上下文输入，不能等同于真实日志分析能力。

“命令解释”主要停留在参数和工程概念说明，没有独立的命令输入—解释任务。数据中没有直接要求安全拒答或因信息不足而拒答的测试题；只有少数训练答案提到“信息不足时应说明无法判断”，不能用于计算拒答准确率。

### 3.7 能力覆盖判断

| 能力 | 当前数据是否足够验证 | 证据 |
| --- | --- | --- |
| 上下文理解 | 否，极弱 | 训练仅 5/285、评测仅 3/50 的 `input` 非空，且最长 input 仅 28 字符 |
| 多轮对话 | 否 | 没有 `messages`、history、role 或多轮样本 |
| 日志分析 | 否 | 有“日志”主题问答，但 input 中没有真实日志或 traceback |
| 排障步骤 | 部分 | 题目覆盖较多排障概念，但答案全是短单段，没有步骤级标注或完整率 rubric |
| 拒答能力 | 否 | 没有直接拒答样本，也没有拒答评测标签 |
| 结构化输出 | 否 | 0 个多行、编号、项目符号、JSON 或表格 output |

## 4. 数据泄漏检查

### 4.1 完全重复与归一化重复

训练集和 `engineering_eval.json` 之间：

- instruction+input 完全重复：0
- 归一化 instruction+input 完全重复：0
- output 完全重复：0

`engineering_eval.json` 与 `engineering_eval_with_keywords.json` 的 50 条 `instruction/input/output` 完全逐条一致。后者只是前者的关键词增强镜像，不应当作另一份独立测试集，也不应把两者合并计成 100 条。

### 4.2 词面和语义近重复风险

归一化字符相似度筛查中，每条 eval 与其最相近 train 题比较：

- 相似度 `>=0.50`：40/50
- 相似度 `>=0.60`：25/50
- 相似度 `>=0.70`：12/50
- 相似度 `>=0.80`：2/50

该统计会受共享领域词影响，不能单独证明泄漏。但人工复核确认存在多组明显改写：

| 训练题 | 评测题 | 风险 |
| --- | --- | --- |
| `RAG 中 rerank 的作用是什么？` | `RAG 中 rerank 为什么能提升效果？` | 同一知识点直接改写 |
| `RAG chunk overlap 的作用是什么？` | `RAG chunk overlap 应该如何设置？` | 紧邻问题，reference 内容高度重合 |
| `LangGraph checkpoint 有什么用？` | `LangGraph checkpoint 对排障有什么帮助？` | 词面相似度 0.88，明显近义 |
| `SFTTrainer API 不兼容时如何处理？` | `SFTTrainer 参数不兼容时如何快速定位？` | 词面相似度 0.744，处理步骤近似 |
| `802.11b 仿真中 BER 曲线异常平坦怎么办？` | `802.11b 仿真 BER 曲线不随 SNR 改善怎么办？` | 同一故障现象改写 |
| `HuggingFace 模型下载失败怎么排查？` | `HuggingFace 模型下载超时如何排查？` | 词面相似度 0.810，排查路径近似 |
| `Windows 上 torch CUDA 不可用怎么办？` | `Windows 上 torch.cuda.is_available() 为 False 怎么办？` | 同一问题不同表述 |

结论：**没有逐字或归一化完全泄漏，但评测集的独立性较弱，存在明显的语义近重复/模板化改写风险。** 这会高估领域记忆和回答模板学习，不能作为“未见问题泛化”的强证据。V2 应建立按主题簇分组的去重/切分规则，并增加真正未见场景、真实输入和反例。

## 5. 训练配置检查

### 5.1 当前训练参数

配置文件：`configs/qwen25_05b_lora_sft.yaml`

| 配置项 | 当前值 |
| --- | --- |
| `model_name_or_path` | `Qwen/Qwen2.5-0.5B-Instruct` |
| `template` | `qwen` |
| `stage` | `sft` |
| `finetuning_type` | `lora` |
| `dataset` | `engineering_train` |
| `dataset_dir` | `data` |
| `output_dir` | `outputs/qwen25_05b_lora` |
| `cutoff_len` | 512 |
| `per_device_train_batch_size` | 1 |
| `gradient_accumulation_steps` | 8 |
| 有效单设备 batch | 约 8 |
| `learning_rate` | `2.0e-4` |
| `num_train_epochs` | 2 |
| `fp16` | true |
| `logging_steps` | 5 |
| `save_steps` | 50 |
| `plot_loss` | true |

LoRA 参数：

| 参数 | 当前值 |
| --- | --- |
| `lora_rank` | 8 |
| `lora_alpha` | 16 |
| `lora_dropout` | 0.05 |
| `lora_target` | `q_proj,k_proj,v_proj,o_proj` |

当前不是 QLoRA：训练 YAML 没有量化参数，Adapter 配置也记录 `use_qalora: false`。

### 5.2 验证、保存与早停

| 检查项 | 结论 |
| --- | --- |
| `eval_dataset` | 未设置；`dataset_info.json` 也未注册 eval 数据集 |
| `do_eval` | 未设置，实际没有执行 |
| `evaluation_strategy` / `eval_strategy` | 未设置 |
| `eval_steps` | YAML 未设置；trainer state 中出现默认值 500，但 `should_evaluate=false`，不能视为启用 |
| 是否生成 `eval_loss` | 否 |
| `save_strategy` | 未显式设置；实际按 step 保存了 checkpoint-50，并保存最终 checkpoint-72 |
| `load_best_model_at_end` | 未设置 |
| Early stopping | 未设置，没有 callback 配置 |
| best metric/checkpoint | 均为 `null` |

因此当前实验只有 train loss，没有验证指标。loss 曲线只能说明训练目标上的损失总体下降，不能判断过拟合、泛化或“最佳 epoch”。

### 5.3 随机种子与可复现性

YAML 没有显式写 `seed`。训练生成的模型卡记录实际 seed 为 42，checkpoint 也保留 `rng_state.pth`，说明该次运行使用了框架默认种子；但仍存在以下缺口：

- 配置文件本身没有固定并声明 seed/data seed。
- 没有确定性算法、CUDA/cuDNN 行为或多进程数据加载设置。
- Base 模型 revision 未固定。
- 依赖、Python、CUDA 和系统环境未完整锁定。
- 没有重复运行方差或相同 seed 的复现实验。

所以应表述为“该次产物记录 seed=42”，不能表述为“项目已经完全可复现”。

### 5.4 参数依据

仓库只有一组 rank=8、alpha=16、lr=2e-4、epoch=2 的产物，没有控制组、网格实验、消融结果或多 seed 重复。当前参数属于合理的起始配置，但没有证据证明它们是最优选择，也没有对照实验支撑。

### 5.5 推理配置与公平性

当前只有：

- LoRA chat 配置：`configs/qwen25_05b_lora_infer.yaml`

缺少：

- Base-only 推理配置
- Base/LoRA 共用的批量评测入口
- 固定测试集加载逻辑
- 统一 prompt 渲染结果快照
- 显式评测 seed

LoRA 推理参数为：

```yaml
max_new_tokens: 256
temperature: 0.7
top_p: 0.9
repetition_penalty: 1.05
```

内嵌 LLaMA-Factory 的 `GeneratingArguments` 默认 `do_sample: true`，而当前配置没有覆盖它；同时框架默认 `top_k=50`。因此当前 chat 会受随机采样影响。由于 Base 配置不存在，无法确认两者生成参数完全一致，也无法做公平复跑。

固定批量评测建议使用 `do_sample: false` 的 greedy decoding，并对 Base/LoRA 共享完全相同的 template、prompt、`max_new_tokens`、停止条件和 repetition penalty。若保留采样，应固定 seed 并进行多次采样汇总，而不能只比较单次输出。

## 6. 训练产物检查

### 6.1 Adapter 完整性

最终目录中：

- `adapter_config.json` 存在且可解析。
- `adapter_model.safetensors` 存在，大小 4,350,392 bytes。
- safetensors header 可解析，包含 192 个 LoRA tensor，首个张量为 `layers.0.self_attn.k_proj.lora_A.weight`。
- tokenizer、chat template、special tokens、vocab/merges 均存在。

最终 Adapter 与 checkpoint-72 的权重 SHA-256 完全一致，说明根目录保存的是最终 step 72 权重；checkpoint-50 权重不同，符合中间 checkpoint 预期。

### 6.2 日志、状态、结果与 checkpoint

| 产物 | 是否存在 | 审计结论 |
| --- | --- | --- |
| `trainer_log.jsonl` | 是 | 记录 step 5 到 72 的训练进度和 loss |
| `trainer_state.json` | 是 | global step 72、epoch 2、15 条 log history |
| `train_results.json` | 是 | 记录 train loss/runtime/throughput |
| `all_results.json` | 是 | 内容与 train results 相同，没有 eval 结果 |
| checkpoint-50 | 是 | 16 个文件，约 27.7 MiB，含 optimizer/RNG/权重/state |
| checkpoint-72 | 是 | 16 个文件，约 27.7 MiB，含 optimizer/RNG/权重/state |
| 训练 loss 曲线 | 是 | outputs 和 docs 两份图片 SHA-256 一致 |
| eval results | 否 | 没有 `eval_results.json` 或 eval metric |

`trainer_state.json` 和两个 checkpoint 的 log history 中 `eval_*` 记录均为 0；最终状态中 `should_evaluate=false`，`best_metric` 和 `best_model_checkpoint` 为 `null`。可以确认当前训练只有 train loss，没有 eval loss。

### 6.3 YAML 与 Adapter 对应关系

| 项目 | YAML | Adapter | 是否一致 |
| --- | --- | --- | --- |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` | 同值 | 是 |
| rank | 8 | `r=8` | 是 |
| alpha | 16 | 16 | 是 |
| dropout | 0.05 | 0.05 | 是 |
| target modules | q/k/v/o projection | 同四个模块，列表顺序不同 | 是 |
| task | SFT causal LM | `CAUSAL_LM` | 是 |

### 6.4 后续可用性与缺口

当前 Adapter 在本地具备直接加载条件，现有 CLI 截图也证明曾成功加载。用于后续批量推理时仍需要：

- 可获得且版本匹配的 Base 模型；
- 正确安装的 LLaMA-Factory/Transformers/PEFT；
- 统一批量推理脚本；
- 固定 prompt 和生成参数。

当前缺少模型合并/导出 YAML、部署配置、API 服务、模型发布元数据和量化部署方案。输出模型卡仍保留 `More information needed`，没有填写用途、限制、数据与评测结果。

## 7. 当前评测能力

本节只认定项目自有文件中实际存在的实现。LLaMA-Factory 内部即使提供类似能力，也不算本项目已经实现。

| 能力 | 状态 | 证据/说明 |
| --- | --- | --- |
| LoRA 单轮交互推理 | 已有 | LoRA infer YAML + CLI 截图 |
| Base Model 批量推理 | **缺失** | 无 Base 配置、无批量脚本 |
| LoRA Model 批量推理 | **缺失** | 只有交互式 chat 配置 |
| 固定测试集文件 | 部分已有 | 有 50 条 eval；没有加载/版本/哈希逻辑 |
| 固定测试集加载 | **缺失** | scripts 中只有数据转换脚本 |
| 统一 Prompt 构造 | **缺失** | 依赖 chat/template 的隐式行为，无项目层统一函数或快照 |
| 固定评测随机种子 | **缺失** | 推理配置未写 seed，且默认采样 |
| Base/LoRA 统一生成参数 | **缺失** | Base 配置不存在 |
| 关键词命中率 | **缺失** | 有 keywords 数据，没有计算代码或结果 |
| 步骤完整率 | **缺失** | 无步骤 rubric/解析器 |
| 格式遵循率 | **缺失** | 无格式 schema/规则 |
| 拒答准确率 | **缺失** | 无拒答标签和测试样例 |
| ROUGE | **缺失** | 框架内部脚本不算本项目实现 |
| BLEU | **缺失** | 同上 |
| BERTScore | **缺失** | 无依赖、代码和结果 |
| 人工评分模板 | **缺失** | 无 CSV/Markdown 评分表 |
| LLM-as-a-Judge | **缺失** | 无 prompt、模型、版本、复核策略 |
| Base 与 LoRA 结果 CSV | **缺失** | outputs 中没有评测结果表 |
| Bad Case 报告 | **缺失** | 无失败样例聚合或分类 |
| 评测汇总图表 | **缺失** | 现有图片是训练 loss 和 CLI 截图，不是评测图表 |

## 8. 可复现性问题

按影响排序：

1. **异常 gitlink（P0）**：`LLaMA-Factory` 是根仓库 gitlink，但 `.gitmodules` 缺失；新克隆无法标准初始化。
2. **绝对路径（P0）**：`convert_dataset.py` 只能读取旧电脑目录。
3. **原始数据缺失（P0）**：无法重放 JSONL 到当前 JSON 的转换，也无法核查原始数据版本。
4. **环境未锁定（P0/P1）**：根目录无依赖清单/lockfile；框架依赖范围与训练时精确版本不是同一概念。
5. **模型 revision 未固定（P1）**：只记录 Hub 名称，未记录具体 commit/revision。
6. **随机性未显式固定（P1）**：训练 seed 只存在产物模型卡；推理使用随机采样且无 seed。
7. **评测集未注册（P1）**：无法直接接入训练验证。
8. **没有运行元数据（P1）**：未统一保存命令、git commit、数据哈希、GPU/CUDA、环境快照。
9. **训练产物已被 Git 跟踪（P0/P1）**：74.8 MiB 权重/checkpoint 已在索引中，忽略规则失效。
10. **README 与真实状态有差异（P1）**：输出树被过度简化，Git 大文件建议与实际跟踪状态矛盾。

可保留不动的部分：

- 三个 JSON 文件都能正确解析，字段类型统一。
- 训练集内无完全重复或归一化重复。
- 评测集与带关键词版本的 core 字段逐条一致，作为“一份评测集的两个视图”是合理的。
- 当前 Base model、template、LoRA rank/alpha/dropout/target modules 在 YAML 与 Adapter 中一致。
- 最终 Adapter 文件结构完整，checkpoint-72 与最终权重一致。
- `train_results.json`、trainer log/state 和 loss 曲线能够作为一次训练确实完成的证据。
- README 对“尚未证明效果显著提升”的表述是克制且正确的。

## 9. 面试表述边界

### 9.1 代码和能力归属

| 归属 | 当前仓库中的内容 | 可以如何表述 |
| --- | --- | --- |
| 项目作者编写/配置 | `convert_dataset.py`、项目 YAML、`dataset_info.json`、README/技术说明、数据整理、训练执行和截图/日志整理 | “我完成了数据迁移、数据集注册、训练/推理配置、实验运行和产物审计” |
| LLaMA-Factory 开源框架 | CLI、数据 loader/template、Trainer、SFT workflow、LoRA 接入、checkpoint、plot loss、Web UI/API/vLLM 等源码 | “项目调用 LLaMA-Factory 的成熟能力”，不能说自己实现框架内部 Trainer/Web UI |
| PEFT/Transformers/PyTorch | Adapter 注入与保存、模型/tokenizer 加载、训练底座 | “基于这些开源库完成配置化实验” |
| 旧版手写 PEFT 项目 | 原始 JSONL 数据来源和 README 所述旧版训练理解；旧路径仍写在转换脚本 | 当前仓库没有旧版训练源码，不能把它算作本仓库实现 |
| 当前仓库复用/调用 | Qwen Base、LLaMA-Factory CLI chat/train、Hugging Face 推理后端 | 只能声称完成调用和配置，不是自研模型或推理引擎 |

### 9.2 可以真实陈述

- 使用 Qwen2.5-0.5B-Instruct 完成了一次 SFT + LoRA 配置化训练。
- 训练 2 epoch、72 step，train loss 约 3.46，训练日志整体呈下降趋势。
- Adapter 配置与权重完整，已通过 LLaMA-Factory CLI 加载推理。
- 项目保留了训练配置、日志、状态、checkpoint、loss 曲线和推理截图。
- 数据覆盖 RAG、Agent/LangGraph、LoRA/SFT、无线通信、Python/Git/环境排障等主题。
- 当前评测闭环尚未实现，正在规划 Base/LoRA 固定集对照。

### 9.3 不应声称

- 不应说 LoRA 已显著优于 Base；没有同题对比和指标。
- 不应说有 validation/eval loss、早停或最佳模型选择。
- 不应说实现了自动评测、关键词命中、ROUGE/BLEU/BERTScore、Judge 或 Bad Case 系统。
- 不应说实现了 Web UI、API、vLLM、量化、QLoRA、模型合并或生产部署。
- 不应把 LLaMA-Factory 内部源码、Trainer、模板系统、checkpoint 或 loss 绘图说成个人从零实现。
- 不应说项目可一键换机复现；当前 gitlink、绝对路径和环境记录均不满足。
- 不应说数据验证了多轮、真实日志分析、拒答或结构化输出能力。

## 10. V2.0 优化文件清单

以下是规划清单，不代表本次已创建或修改：

| 文件 | 类型 | V2 作用 |
| --- | --- | --- |
| `.gitmodules` 或根仓库 vendoring 方案 | 修复 | 规范恢复固定 commit 的 LLaMA-Factory；二选一，不保留异常 gitlink |
| `.gitignore` + Git 索引/历史清理方案 | 修复 | 让 checkpoint、optimizer、tokenizer、大权重真正停止普通跟踪 |
| `requirements.txt` / `requirements-lock.txt` 或根 `pyproject.toml` | 新增 | 记录项目直接依赖与训练时可复现版本 |
| `docs/environment.md` 或环境快照 | 新增 | 记录 Python、CUDA、GPU、系统、框架 commit、模型 revision |
| `scripts/convert_dataset.py` | 修改 | 改用 CLI 参数/相对路径，增加 schema 校验、统计和去重报告 |
| `README.md` | 修改 | 修正真实结构、安装/建环境步骤、数据来源、Git 策略和评测命令 |
| `data/dataset_info.json` | 修改 | 注册 `engineering_eval`；关键词版本用于项目评测脚本而非直接训练 |
| `data/engineering_eval.json` | 修改/重建 | 去除语义近重复，增加真正未见任务、真实上下文、日志和反例 |
| `data/engineering_eval_with_keywords.json` | 修改/重建 | 区分必选/可选关键词与同义词，并让 reference 通过规则自检 |
| `configs/qwen25_05b_lora_sft.yaml` | 修改 | 显式 seed、eval dataset、do_eval、eval/save strategy、best model 规则 |
| `configs/qwen25_05b_base_eval.yaml` | 新增 | Base 批量推理配置 |
| `configs/qwen25_05b_lora_eval.yaml` | 新增 | 与 Base 除 Adapter 外完全一致的 LoRA 批量推理配置 |
| `scripts/run_compare.py` | 新增 | 一次加载固定测试集，统一构造 prompt，执行 Base/LoRA 推理并落盘 |
| `scripts/evaluate_rules.py` | 新增 | 关键词、步骤、格式、拒答等可解释规则指标 |
| `scripts/build_report.py` | 新增 | 生成逐题 CSV、汇总表、Bad Case 和图表 |
| `docs/human_eval_template.md` 或 `.csv` | 新增 | 正确性、相关性、完整性、格式、幻觉的盲评模板 |
| `configs/export_lora.yaml` | 后续新增 | P2 阶段再做合并/导出，不阻塞 V2 评测 |

批量评测输出建议写入被 Git 忽略的运行目录，同时只提交小型、可审阅的汇总 CSV/Markdown；文件中应保存数据哈希、代码 commit、模型 revision、生成参数和运行时间。

## 11. 优化优先级

### P0：先保证结论可信、仓库可恢复

- 修复 LLaMA-Factory 异常 gitlink，明确采用规范 submodule 还是 vendored 固定版本。
- 移除数据转换脚本的 Windows 绝对路径，明确原始数据获取/存放方式。
- 清理 Git 已跟踪的 checkpoint、optimizer、重复 tokenizer 和权重，并决定 Adapter 的 LFS/Release/Hub 发布方式。
- 重建或清洗独立测试集，处理明显语义近重复和不存在的 `prepare_dataset.py` 引用。
- 校准 keywords 规则，使 reference answer 能按预期通过；不要把主题标签当全部强制命中词。
- 建立 Base/LoRA 同一测试集、同一 prompt、同一确定性生成参数的可重复对比入口。

### P1：形成自动评测和验证闭环

- 实现 Base/LoRA 批量推理和统一结果 CSV。
- 实现关键词、步骤完整率、格式遵循率、拒答准确率等规则评测。
- 生成汇总、逐题差异和 Bad Case 报告。
- 将 `engineering_eval` 注册并接入训练，启用 eval loss、按策略保存和 best model 选择。
- 补充根项目依赖/环境/模型 revision/数据哈希记录。
- 增加人工盲评模板；LLM-as-a-Judge 只能作为辅助，必须固定 judge prompt/model/version 并抽样复核。

### P2：扩能力和做实验

- 扩充高质量领域数据、真实日志、长上下文、多轮、拒答、结构化输出。
- 做 rank、alpha、学习率、epoch、target modules、多 seed 的对照实验。
- 在评测闭环稳定后再尝试更大基座模型、QLoRA。
- 再考虑 LoRA 合并、导出、API、Web UI 或推理服务。

## 12. 建议的后续实施顺序

1. 先修仓库分发：确定 LLaMA-Factory submodule/vendoring 方案，处理 Git 已跟踪产物，补环境和模型 revision 记录。
2. 修改 `scripts/convert_dataset.py`，移除绝对路径并加入只读校验/统计；明确原始数据或数据生成版本。
3. 人工重审 50 条 eval：按主题簇隔离近义题，替换 `prepare_dataset.py` 等失真样例，补充真实 input、日志、拒答和格式任务。
4. 校准 `engineering_eval_with_keywords.json`：拆分 required/optional/synonyms，先对 reference 做自测试。
5. 新增 Base/LoRA 两份评测配置和一个共享批量入口，强制 `do_sample: false`，保存 prompt、参数、seed 和数据哈希。
6. 新增规则评测和 CSV/Bad Case/汇总报告；先跑当前 Adapter，建立 V2.0 baseline。此阶段不需要重新训练。
7. 再把 eval 注册进 `dataset_info.json` 并修改 SFT YAML，启用训练中 validation、best model 和可复现设置。
8. 只有在数据/训练配置已稳定后再重新训练，并与当前 Adapter、Base 做三方对照。
9. 最后进行数据扩充、超参数实验、更大模型、QLoRA、合并和 API。

当前不建议立即重新训练。现有 Adapter 足以作为“旧基线”完成评测脚本开发和数据审计；如果在评测闭环建立前直接重训，只会得到另一组仍无法公平解释的 train loss。接入 validation 后若要获得 eval loss、best checkpoint 或验证新数据版本，则必须重新训练一次。

| 优先级 | 问题 | 涉及文件 | 建议处理方式 | 是否需要重新训练 |
| --- | --- | --- | --- | --- |
| P0 | LLaMA-Factory 是缺少 `.gitmodules` 的异常 gitlink | `LLaMA-Factory/`、根 Git 元数据 | 选择规范 submodule 或固定版本 vendoring，并验证全新 clone | 否 |
| P0 | 数据转换依赖旧电脑绝对路径，原始 JSONL 不在仓库 | `scripts/convert_dataset.py`、`README.md` | 改为 CLI 参数/相对路径，记录数据来源、版本和校验值 | 否 |
| P0 | checkpoint、optimizer、tokenizer 和权重已经被 Git 跟踪 | `.gitignore`、`outputs/qwen25_05b_lora/` | 清理索引/必要时历史；Adapter 改用 LFS、Release 或 Hub | 否 |
| P0 | Base/LoRA 无法公平、可重复对比 | `configs/*eval.yaml`、`scripts/run_compare.py` | 建立共享 prompt/固定集/确定性参数的批量入口 | 否 |
| P0 | 评测集存在明显语义近重复，独立性不足 | `data/engineering_eval*.json` | 按主题簇去重和重新留出，补真正未见场景 | 先否；若同时改训练集再是 |
| P0 | keywords 不能直接作为全量硬命中规则 | `data/engineering_eval_with_keywords.json` | 区分 required/optional/synonyms，reference 自检 | 否 |
| P1 | 没有 Base/LoRA 自动批量推理和结果 CSV | `scripts/run_compare.py`、两份 eval YAML | 实现批量生成、断点续跑、逐题结果和元数据 | 否 |
| P1 | 缺少关键词、步骤、格式、拒答规则评测 | `scripts/evaluate_rules.py`、eval 标注 | 建立可解释指标和分母定义 | 否 |
| P1 | 缺少汇总图表和 Bad Case 报告 | `scripts/build_report.py`、评测输出 | 生成 Markdown/CSV/图表和退化样例清单 | 否 |
| P1 | eval 未注册，训练只有 train loss | `data/dataset_info.json`、`configs/qwen25_05b_lora_sft.yaml` | 注册 eval，启用 do_eval/eval strategy/best model | 是，生成新验证结果时需要 |
| P1 | 依赖、环境、模型 revision 和运行元数据不完整 | 根依赖文件、README、环境文档 | 锁定版本并保存 git/data/model/生成参数元数据 | 否 |
| P1 | 人工评分与 Judge 均缺失 | `docs/human_eval_template.*`、后续 judge 配置 | 先做盲评模板，再谨慎增加 Judge 并人工复核 | 否 |
| P2 | 多轮、真实日志、拒答、结构化输出覆盖不足 | `data/engineering_train.json`、eval 数据 | 扩充并按能力标签分层切分 | 是 |
| P2 | 当前超参数无对照实验 | 新实验 YAML、实验记录 | 对比 rank/lr/epoch/target modules 和多 seed | 是 |
| P2 | 基座能力上限较低 | 模型配置 | 评测稳定后比较 1.5B/更大模型或 QLoRA | 是 |
| P2 | 缺少合并、导出和 API | export/deploy 配置 | 评测达标后再实施，不作为当前效果证据 | 合并/API 否；换训练方案是 |
