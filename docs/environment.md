# 环境与可复现性说明

## 推荐 Python 版本

推荐使用 Python 3.11。当前固定的 LLaMA-Factory 源码在 `pyproject.toml` 中要求 Python `>=3.11.0`，本项目现有虚拟环境采集到的版本为 Python 3.11.9。

## 当前已知版本

V1 训练产物模型卡记录的训练时核心版本如下：

| 组件 | V1 训练产物记录 |
| --- | --- |
| PyTorch | `2.11.0+cu128` |
| Transformers | `4.56.2` |
| PEFT | `0.18.0` |
| Datasets | `3.6.0` |
| Tokenizers | `0.22.2` |

训练产物没有记录当时的 Python 小版本、显卡型号和驱动版本，因此不能声称这些信息已经确认。

2026-07-14 使用当前根目录 `.venv` 运行 `scripts/collect_environment.py` 得到：

| 组件 | 当前项目虚拟环境 |
| --- | --- |
| Python | `3.11.9` |
| PyTorch | `2.12.0+cpu` |
| CUDA available | `false` |
| Transformers | `5.6.0` |
| PEFT | `0.18.1` |
| Datasets | `4.0.0` |
| Tokenizers | `0.22.2` |

当前 `.venv` 是 CPU 版 PyTorch 环境，与 V1 训练产物记录的 CUDA 版环境不同。它不能直接作为“V1 训练环境已经复原”的证据。完整机器可读快照位于 `reports/baseline_v1/environment.json`。

## 固定的 LLaMA-Factory 版本

本项目将 LLaMA-Factory 作为 Git submodule 使用，固定 commit 为：

```text
cabe59a343c89e343dd731798ea21f6fdf9989ca
```

对应源码版本常量为 `0.9.6.dev0`，本地 `git describe` 为 `v0.9.5-8-gcabe59a3`。固定 submodule commit 可以避免框架更新后配置字段、模板或训练行为发生无记录变化。

## CUDA 与 PyTorch 兼容说明

PyTorch 的 CPU wheel 和 CUDA wheel 不能只通过版本号互相替代。准备训练环境时，应根据实际 NVIDIA 驱动、操作系统和目标 CUDA runtime，从 PyTorch 官方兼容矩阵选择安装方式，再验证：

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)"
```

只有 `torch.cuda.is_available()` 为 `True` 且 GPU 名称、CUDA runtime 符合预期时，才能把该环境当作 GPU 训练环境。不要因为机器安装了 NVIDIA 驱动就推断当前 Python 环境一定可用 CUDA。

## 环境创建与安装

从带 submodule 的全新仓库开始：

```powershell
git clone --recurse-submodules <repository-url>
cd llamafactory_lora_project
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".\LLaMA-Factory[torch,metrics]"
```

若已经使用普通 `git clone`：

```powershell
git submodule update --init --recursive
```

上述安装会使用固定 submodule 中声明的依赖范围，但它不是严格 lockfile。若需要复现 V1 CUDA 训练，应先根据实际硬件安装兼容的 PyTorch/CUDA 组合，并核对训练产物模型卡中的核心版本。

## 采集当前环境

激活准备审计或运行项目的虚拟环境后执行：

```powershell
python scripts/collect_environment.py --output reports/baseline_v1/environment.json
```

脚本会记录操作系统、Python、Git、根仓库与 submodule commit，以及 PyTorch/CUDA 和核心 Python 包版本。未安装的包会标记为 `not installed`。输出不会主动保存用户名、完整主目录、API Key、Token 或代理账号。

## Base 模型 revision 限制

当前训练和 Adapter 配置只记录：

```text
Qwen/Qwen2.5-0.5B-Instruct
```

尚未锁定 Hugging Face model revision/commit，Adapter 配置中的 `revision` 也是 `null`。因此即使框架和 Python 依赖一致，也不能保证未来下载到的 Base 模型文件与 V1 完全相同。后续实验应在运行元数据中记录明确 revision 和模型文件校验信息。

