# LLaMA-Factory 工程领域 LoRA/SFT

本项目记录一条已经真实完成的轻量微调主线：将 285 条工程领域 instruction 数据注册到 LLaMA-Factory，基于 `Qwen/Qwen2.5-0.5B-Instruct` 完成 LoRA/SFT，保存并加载 Adapter，对 Base 与 LoRA 的冻结输出做同题评测，并冻结独立的 Holdout V3。项目用于展示可复现的训练与评测工程实践，不宣称达到生产级，也不把模型裁判结果当作客观证明。

## 项目目标与技术栈

目标是验证小规模工程问答数据能否形成完整、可审计的 LoRA 闭环，同时如实保留收益、失败样本与评测局限。核心技术栈为 Python、PyTorch、Transformers、PEFT/LoRA、LLaMA-Factory、Qwen2.5-0.5B-Instruct、YAML 与 JSON/JSONL。

## 数据与冻结边界

- 训练数据：`data/engineering_train.json`，实际 285 条 JSON 数组记录，字段为 `instruction`、`input`、`output`，覆盖 RAG、Agent、LoRA、Python/CUDA、网络与工程排障等问答。
- 数据注册：`data/dataset_info.json` 将三个字段映射为 prompt、query、response。
- V2 历史正式评测：32 条 Primary Holdout 配对样本的 Base/LoRA 冻结评测，证据见 `reports/v2_0_3/final/`。
- Holdout V3：`data/evaluation/engineering_eval_holdout_v3.json`，24 条，在后续训练数据变更前冻结；不得用于训练、调参或 checkpoint 选择。其 manifest 与哈希登记分别位于同目录和 `reports/v2_1/evaluation_hash_registry.json`。

Holdout V3 经两个不同模型 ID 独立审核，分歧项再由 Codex 做模型辅助盲态复裁；这不是人工审核、行业认证或安全认证。V3 如发现明确错误，应建立新版本并保留哈希记录，不能静默覆盖。

## LoRA/SFT 与实际配置

LoRA 冻结 Base 权重，在目标线性层旁训练低秩增量矩阵，使可训练参数和保存体积显著小于全量微调；SFT 用 instruction/response 对进行监督学习。本项目的实际入口是 `configs/qwen25_05b_lora_sft.yaml`：2 个 epoch、cutoff 512、batch size 1、梯度累积 8、学习率 `2e-4`，LoRA rank 8、alpha 16、dropout 0.05，目标模块为 `q_proj,k_proj,v_proj,o_proj`。

训练产物写入本地 `outputs/qwen25_05b_lora/`。推理入口 `configs/qwen25_05b_lora_infer.yaml` 通过 `adapter_name_or_path` 加载该 Adapter；训练与推理配置分离，避免把训练参数传入 chat 解析器。

## 已完成流程

1. 用 `scripts/convert_dataset.py` 将原始 JSONL 转为 LLaMA-Factory JSON，并通过 `data/dataset_info.json` 注册。
2. 用 `llamafactory-cli train configs/qwen25_05b_lora_sft.yaml` 完成 LoRA/SFT；训练证据保存在 `reports/baseline_v1/`，loss 曲线见 `docs/images/training_loss.png`。
3. 用 `llamafactory-cli chat configs/qwen25_05b_lora_infer.yaml` 验证 Adapter 加载，截图见 `docs/images/lora_cli_infer.png`。
4. 用统一 prompt、生成配置和样本顺序获得 Base/LoRA 输出，再执行规则诊断、盲态多模型评分、复裁、解盲与坏例分析。
5. 独立构建并冻结 Holdout V3，保存 manifest、审核记录和哈希注册表。

## Base 与 LoRA 的真实评测结论

V2 正式评测的 32 条 Primary Holdout 中，偏好计数为 Base 4、LoRA 14、tie 11、uncertain 3。LoRA 的严重事实错误率为 14/32，Base 为 24/32；LoRA 还表现为更少严重重复、无生成触顶和更高的生成完成率。技术正确性、证据边界与严重事实错误率的配对区间在当前样本下呈有利趋势，但指令完成度和清晰度不能排除无差异。

这些结果只适用于当前 32 条样本、冻结输出和裁判协议。前两位裁判的 preference 一致率为 46.875%，26/32 需要复裁，3 条仍不确定；因此不能声称 LoRA 全面优于 Base，也不能外推到所有工程任务。完整结论见 `docs/v2_0_3d_3_final_evaluation_report.md` 与 `reports/v2_0_3/final/final_evaluation_manifest.json`。

## 项目结构

```text
configs/          训练、Adapter 加载与正式实验配置
data/             285 条训练数据、数据注册与冻结评测集
docs/             正式报告、环境说明、技术笔记与截图
reports/          训练证据、冻结推理/评分结果、manifest 与注册表
scripts/          数据转换、推理、评测、冻结与校验代码
src/              评测公共模块
tests/            离线核心测试
LLaMA-Factory/    固定 gitlink 的上游子模块
```

更细的最终资产入口见 `docs/PROJECT_FILE_INDEX.md`。`outputs/`、`runs/`、虚拟环境、缓存与 checkpoint 是本地文件，不纳入普通 Git 提交。

## 最小复现

```powershell
git clone --recurse-submodules <repository-url>
cd llamafactory_lora_project
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".\LLaMA-Factory[torch,metrics]"
python -m unittest discover -s tests -p "test_*.py"
llamafactory-cli train configs/qwen25_05b_lora_sft.yaml
llamafactory-cli chat configs/qwen25_05b_lora_infer.yaml
```

训练和推理会依赖本地硬件及已准备好的 Base 模型；只核验仓库逻辑时运行离线测试即可。冻结评测结果应从现有 manifest 和报告复核，不应通过改写冻结输出重造结论。

## 局限性

- 训练集仅 285 条，覆盖面和答案质量受原始数据限制。
- 正式 Base/LoRA 对照只有 32 条，子领域样本更少。
- 未完成人工技术复核；模型裁判可能共享知识盲点、提示敏感性和表达偏好。
- 规则分主要诊断格式、重复与截断，不能解释为真实准确率。
- Holdout V3 已冻结但不等于已经产生新的训练或 V3 模型对照结果。

## 面试可讲的工程亮点

- 用 LLaMA-Factory 配置化串联数据注册、LoRA/SFT、Adapter 保存与加载，训练和推理入口边界清楚。
- 对 Base/LoRA 使用相同 prompt、生成参数和样本顺序，并以 manifest 与哈希固定输入和结果身份。
- 将规则诊断、盲态偏好、维度评分、复裁和坏例分析分层，避免用单一分数替代技术判断。
- 明确区分训练数据、历史评测与冻结 Holdout，防止测试泄漏和结果反向污染数据。
- 同时报告 LoRA 的有利趋势、Base 胜例、双方失败与不确定项，结论范围可审计。
