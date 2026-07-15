# V2.0.1 仓库整理与可复现性报告

> 实施日期：2026-07-14
>
> 实施边界：未训练、未下载模型或依赖、未修改三份 engineering 数据、未修改 LoRA 训练参数、未物理删除 outputs、未重写 Git 历史、未推送远端、未实现 Base/LoRA 评测。

## 1. 修改前状态

执行前安全检查结果：

| 检查项 | 结果 |
| --- | --- |
| 根仓库分支 | `main` |
| 根仓库 HEAD | `d0a5740 docs: finalize llamafactory lora project` |
| 根仓库未提交内容 | `docs/lora_interview_technical_note.md`、`docs/v2_baseline_audit.md` 两份已知未跟踪文档，无未知代码修改 |
| LLaMA-Factory 索引类型 | mode `160000` gitlink |
| LLaMA-Factory 索引 commit | `cabe59a343c89e343dd731798ea21f6fdf9989ca` |
| LLaMA-Factory 工作树 HEAD | 与索引和审计报告一致 |
| LLaMA-Factory 工作树状态 | clean，无未提交源码修改 |
| `.gitmodules` | 缺失 |
| Git 跟踪的 outputs | 48 个文件，78,434,386 bytes，约 74.8 MiB |

未触发任务规定的停止条件，因此继续实施。

实施前后三份真实数据 SHA-256 保持不变：

| 文件 | SHA-256 |
| --- | --- |
| `data/engineering_train.json` | `b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d` |
| `data/engineering_eval.json` | `271d5a403c8b4b0c2b56e56472cedade38ac1f58ff89e439d110829eae0d5795` |
| `data/engineering_eval_with_keywords.json` | `e47206e9050756b871ba7bcf1db7c6e3b04a709134434a1b7b5c2bddb8c9120e` |

## 2. LLaMA-Factory submodule 修复

新增 `.gitmodules`：

```ini
[submodule "LLaMA-Factory"]
	path = LLaMA-Factory
	url = https://github.com/hiyouga/LlamaFactory.git
```

在不删除、不重新下载源码的前提下执行了：

```text
git submodule absorbgitdirs LLaMA-Factory
git submodule init LLaMA-Factory
git submodule sync -- LLaMA-Factory
```

`absorbgitdirs` 将原嵌套仓库的 Git 元数据迁移到根仓库 `.git/modules/LLaMA-Factory`，工作目录内容没有重建。修复后的验证结果：

```text
 cabe59a343c89e343dd731798ea21f6fdf9989ca LLaMA-Factory (v0.9.5-8-gcabe59a3)
160000 cabe59a343c89e343dd731798ea21f6fdf9989ca LLaMA-Factory
submodule.LLaMA-Factory.path LLaMA-Factory
submodule.LLaMA-Factory.url https://github.com/hiyouga/LlamaFactory.git
```

空格状态前缀表示 submodule 已初始化且位于索引指定 commit。未执行网络访问。

## 3. Git 训练产物清理

`.gitignore` 现在明确忽略：

- `outputs/`
- `*.safetensors`
- `optimizer.pt`
- `training_args.bin`
- `rng_state.pth`
- `scheduler.pt`
- `scaler.pt`
- `checkpoint-*/`
- `__pycache__/`
- `*.pyc`
- `.venv/`
- `.cache/`
- `logs/`

`reports/baseline_v1/`、`docs/images` 中允许展示的两张图片、`configs/`、`data/` 和 `scripts/` 没有被忽略。

执行 `git rm -r --cached outputs` 后：

- `git ls-files outputs` 返回 0 个文件；
- 本地 outputs 仍有 48 个文件，总大小仍为 78,434,386 bytes；
- 最终 Adapter 仍存在，操作前后 SHA-256 一致；
- `checkpoint-50` 与 `checkpoint-72` 均仍存在；
- Git 状态中的删除是“下一次提交后不再跟踪”，不是物理删除。

本阶段没有执行 filter-repo、BFG、reset 或历史重写。旧提交中的 74.8 MiB 仍保留。

## 4. 保留的基线实验资料

创建 `reports/baseline_v1/`，复制并逐一校验以下小型文件与 outputs 原件 SHA-256 一致：

- `adapter_config.json`
- `train_results.json`
- `all_results.json`
- `trainer_log.jsonl`
- `trainer_state.json`

新增 `reports/baseline_v1/README.md`，记录 Base 模型、LoRA rank/alpha/dropout、2 epoch、72 step、train loss 约 3.46、无 eval loss，以及不能据此证明 LoRA 优于 Base。

训练 loss 图片继续保留在 `docs/images/training_loss.png`。没有把 Adapter 权重、checkpoint、optimizer、training args、tokenizer、RNG、scheduler 或 scaler 复制到 reports。

## 5. 数据转换脚本重构

`scripts/convert_dataset.py` 已改为 pathlib + argparse，支持：

```text
--train-source
--eval-source
--output-dir
--force
```

默认输入为 `data/raw/train.jsonl` 和 `data/raw/eval.jsonl`，默认输出目录为 `data/`。行为包括：

- 输入不存在时明确报错并以非 0 退出；
- 不创建伪数据；
- 默认拒绝覆盖任一既有目标；
- 只有显式 `--force` 才允许覆盖；
- 每条记录必须是 JSON object，且包含字符串类型的 `instruction`、`output`；
- 缺失或为 null 的 `input` 规范化为空字符串；
- 输出样本数、空 instruction、空 output、完全重复 instruction+input；
- 输出三个目标路径及 SHA-256。

验证结果：

| 测试 | 结果 |
| --- | --- |
| `--help` | 退出码 0，参数显示正常 |
| 不存在的输入 | 退出码 1，错误信息明确，真实 train/eval 哈希不变 |
| 临时最小 JSONL | 成功生成三份 JSON，补齐 input，保留 keywords |
| 临时输出二次执行且无 `--force` | 退出码 1，正确拒绝覆盖 |

临时测试只使用系统临时目录，没有写入项目真实数据。

新增 `data/raw/README.md`，说明原始 JSONL 未随仓库提供、用户自行提供的默认位置、最小格式和敏感信息要求。

## 6. 环境记录

新增 `scripts/collect_environment.py`，只依赖标准库完成主体采集；包版本通过标准库 metadata 获取，PyTorch CUDA 信息在可导入时读取。包缺失或导入失败时返回可读状态，不会让脚本崩溃。

已用当前项目根 `.venv` 生成 `reports/baseline_v1/environment.json`。当前采集结果：

- Windows 10 build 26200，AMD64；
- Python 3.11.9；
- Git 2.54.0.windows.1；
- 根仓库 commit `d0a574002a28b4519299f1f9686f9d66e8ad952d`；
- LLaMA-Factory commit `cabe59a343c89e343dd731798ea21f6fdf9989ca`；
- PyTorch `2.12.0+cpu`，CUDA unavailable；
- Transformers 5.6.0、PEFT 0.18.1、Datasets 4.0.0、Tokenizers 0.22.2。

隐私扫描未发现用户名、完整主目录、API Key、Token 或代理字段。新增 `docs/environment.md`，把当前 CPU 环境与 V1 训练产物记录的 PyTorch 2.11.0+cu128 等版本明确区分，并说明安装、采集、固定 submodule 和 Base revision 未锁定的限制。

## 7. README 修改

README 保留原项目介绍，只修正以下可复现性内容：

- 更新真实核心结构；
- 说明 LLaMA-Factory 是固定 commit 的 Git submodule；
- 增加 `--recurse-submodules` clone 和普通 clone 后初始化命令；
- 增加 Python 3.11 虚拟环境创建步骤；
- 从根目录安装固定 submodule；
- 更新数据转换参数、默认相对路径和默认禁止覆盖行为；
- 明确原始 JSONL 不在仓库；
- 说明 outputs 不进入普通 Git，但本地 Adapter/checkpoint 保留；
- 指向 `reports/baseline_v1` 小型证据和环境文档；
- 保留“尚无 Base/LoRA 公平评测、不声称效果提升”的边界。

README、数据转换脚本和技术说明中的旧电脑绝对路径已移除。历史基线审计中的路径也已抽象成 `<legacy-project>`。

## 8. 自动检查结果

新增 `scripts/check_project_structure.py`，检查 `.gitmodules`、submodule 目录、训练/推理 YAML、三份工程数据、baseline reports、outputs 忽略规则和旧路径。

执行结果：

```text
[PASS] .gitmodules exists
[PASS] LLaMA-Factory directory exists
[PASS] training YAML exists
[PASS] inference YAML exists
[PASS] engineering_train.json exists
[PASS] engineering_eval.json exists
[PASS] engineering_eval_with_keywords.json exists
[PASS] baseline evidence directory exists
[PASS] outputs are ignored by Git
[PASS] convert_dataset.py has no old user path
[PASS] README has no old project absolute path
Summary: 11/11 checks passed.
```

脚本成功时退出 0，任一检查失败时退出非 0。

最终验证命令均已执行：

| 命令 | 结果 |
| --- | --- |
| `python scripts/convert_dataset.py --help` | 通过，退出码 0 |
| `python scripts/collect_environment.py --output reports/baseline_v1/environment.json` | 通过，退出码 0 |
| `python scripts/check_project_structure.py` | 11/11 通过，退出码 0 |
| `git submodule status` | 固定 commit 正常，退出码 0 |
| `git status --short` | 正常显示 48 个 staged 索引删除及本轮文件变更 |
| `git diff --stat` | 正常 |
| `git diff --check` | 无输出，退出码 0 |
| `git diff --cached --check` | 无输出，退出码 0 |

## 9. 尚未解决的问题

- Git 历史仍包含既有 74.8 MiB outputs；本阶段按要求不重写历史。
- Base 模型只记录 `Qwen/Qwen2.5-0.5B-Instruct`，revision/commit 仍未锁定。
- 当前项目 `.venv` 是 CPU PyTorch，不能复现 V1 CUDA 训练；训练时 Python、GPU 和 driver 未被产物完整记录。
- 根项目尚无严格 lockfile；固定 submodule 的依赖范围不等于精确环境锁定。
- 原始 JSONL 没有随仓库分发，数据转换只能在用户提供输入后重放。
- 当前 Adapter 只在本地 outputs；全新 clone 不会自动获得权重。
- Base/LoRA 公平评测仍未实现，这是刻意遵守本阶段范围的结果。
- 评测集语义近重复和关键词口径问题留给 V2.0.2。

## 10. 下一阶段建议

建议用户先审核并提交本次仓库整理，重点核对 `.gitmodules`、48 个 staged outputs 删除、`.gitignore` 和 baseline reports。提交后可进入 V2.0.2 评测集重构：先清理语义近重复、重新定义关键词标注，再实现 Base/LoRA 评测，仍不应直接开始重新训练。

### 新增文件

- `.gitmodules`
- `data/raw/README.md`
- `docs/environment.md`
- `docs/v2_0_1_reproducibility_report.md`
- `reports/baseline_v1/README.md`
- `reports/baseline_v1/adapter_config.json`
- `reports/baseline_v1/all_results.json`
- `reports/baseline_v1/environment.json`
- `reports/baseline_v1/train_results.json`
- `reports/baseline_v1/trainer_log.jsonl`
- `reports/baseline_v1/trainer_state.json`
- `scripts/check_project_structure.py`
- `scripts/collect_environment.py`

`docs/lora_interview_technical_note.md` 和 `docs/v2_baseline_audit.md` 在实施前已经是未跟踪文件；本阶段分别更新了数据路径说明和历史路径脱敏，提交前也需要纳入审核。

### 修改文件

- `.gitignore`
- `README.md`
- `scripts/convert_dataset.py`
- `docs/lora_interview_technical_note.md`（实施前未跟踪）
- `docs/v2_baseline_audit.md`（实施前未跟踪）

### 从 Git 索引移除但保留在本地的文件

```text
outputs/qwen25_05b_lora/README.md
outputs/qwen25_05b_lora/adapter_config.json
outputs/qwen25_05b_lora/adapter_model.safetensors
outputs/qwen25_05b_lora/added_tokens.json
outputs/qwen25_05b_lora/all_results.json
outputs/qwen25_05b_lora/chat_template.jinja
outputs/qwen25_05b_lora/checkpoint-50/README.md
outputs/qwen25_05b_lora/checkpoint-50/adapter_config.json
outputs/qwen25_05b_lora/checkpoint-50/adapter_model.safetensors
outputs/qwen25_05b_lora/checkpoint-50/added_tokens.json
outputs/qwen25_05b_lora/checkpoint-50/chat_template.jinja
outputs/qwen25_05b_lora/checkpoint-50/merges.txt
outputs/qwen25_05b_lora/checkpoint-50/optimizer.pt
outputs/qwen25_05b_lora/checkpoint-50/rng_state.pth
outputs/qwen25_05b_lora/checkpoint-50/scaler.pt
outputs/qwen25_05b_lora/checkpoint-50/scheduler.pt
outputs/qwen25_05b_lora/checkpoint-50/special_tokens_map.json
outputs/qwen25_05b_lora/checkpoint-50/tokenizer.json
outputs/qwen25_05b_lora/checkpoint-50/tokenizer_config.json
outputs/qwen25_05b_lora/checkpoint-50/trainer_state.json
outputs/qwen25_05b_lora/checkpoint-50/training_args.bin
outputs/qwen25_05b_lora/checkpoint-50/vocab.json
outputs/qwen25_05b_lora/checkpoint-72/README.md
outputs/qwen25_05b_lora/checkpoint-72/adapter_config.json
outputs/qwen25_05b_lora/checkpoint-72/adapter_model.safetensors
outputs/qwen25_05b_lora/checkpoint-72/added_tokens.json
outputs/qwen25_05b_lora/checkpoint-72/chat_template.jinja
outputs/qwen25_05b_lora/checkpoint-72/merges.txt
outputs/qwen25_05b_lora/checkpoint-72/optimizer.pt
outputs/qwen25_05b_lora/checkpoint-72/rng_state.pth
outputs/qwen25_05b_lora/checkpoint-72/scaler.pt
outputs/qwen25_05b_lora/checkpoint-72/scheduler.pt
outputs/qwen25_05b_lora/checkpoint-72/special_tokens_map.json
outputs/qwen25_05b_lora/checkpoint-72/tokenizer.json
outputs/qwen25_05b_lora/checkpoint-72/tokenizer_config.json
outputs/qwen25_05b_lora/checkpoint-72/trainer_state.json
outputs/qwen25_05b_lora/checkpoint-72/training_args.bin
outputs/qwen25_05b_lora/checkpoint-72/vocab.json
outputs/qwen25_05b_lora/merges.txt
outputs/qwen25_05b_lora/special_tokens_map.json
outputs/qwen25_05b_lora/tokenizer.json
outputs/qwen25_05b_lora/tokenizer_config.json
outputs/qwen25_05b_lora/train_results.json
outputs/qwen25_05b_lora/trainer_log.jsonl
outputs/qwen25_05b_lora/trainer_state.json
outputs/qwen25_05b_lora/training_args.bin
outputs/qwen25_05b_lora/training_loss.png
outputs/qwen25_05b_lora/vocab.json
```
