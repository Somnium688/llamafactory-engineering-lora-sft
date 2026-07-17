# Data Quality V2 LoRA 训练计划

## 实验目标

使用冻结的 Data Quality V2 train 249 条进行 Qwen2.5-0.5B-Instruct LoRA/SFT，并用独立 validation 28 条记录 eval loss、选择 best checkpoint。正式训练不在本阶段自动启动。

## 必要变化

- 数据从 `engineering_train` 切换为 `engineering_train_v2`。
- 新增 `engineering_validation_v2`、`do_eval` 和 `per_device_eval_batch_size=1`。
- eval/save 都按 epoch 执行，避免 best-model 策略不兼容。
- `load_best_model_at_end=true`，按 `eval_loss` 选择，`greater_is_better=false`。
- `save_total_limit=2`，输出改为 `outputs/qwen25_05b_lora_data_v2`，并禁止覆盖旧输出。

## 保持不变

Base model、SFT + LoRA、qwen template、cutoff 512、train batch 1、梯度累积 8、学习率 2e-4、2 个 epoch、fp16，以及 LoRA rank 8 / alpha 16 / dropout 0.05 / q/k/v/o target modules 均保持不变。baseline 实际使用的 linear scheduler、0 warmup、adamw_torch_fused 和 seed 42 在新配置中显式固定。

本地缓存已有 revision `7ae557604adf67be50417f59c2c2f167def9a775`，新配置将其固定；这提高 V2 可复现性，但不反向证明 V1 训练时使用的就是该远端 revision。`report_to=none` 明确禁止外部实验追踪。

## 无法完全保持一致

V1 使用 285 条训练样本且没有 validation；V2 使用 249 条训练样本和 28 条 validation，并引入 best-checkpoint 选择。因此这不是严格单变量实验，结果差异可能同时来自数据内容、训练样本数量和 checkpoint 选择策略。

## 训练前 Dry Run

只读 preflight **通过**：dataset_info 可解析，train/validation 为 249/28，qwen template 已注册，本地模型快照可访问，当前 `.venv-gpu` 的 CUDA 可用（NVIDIA GeForce RTX 5060 Laptop GPU），配置已被当前 LLaMA-Factory 解析，eval/save 均为 epoch，best metric 为 eval_loss，正式输出目录尚不存在且与 baseline 目录不同。

本次执行 0 个优化 step，没有创建临时 checkpoint；无需用一次 smoke 结果冒充正式实验证据。

## 用户手动启动命令

从仓库根目录执行：

```powershell
.venv-gpu\Scripts\llamafactory-cli.exe train configs/qwen25_05b_lora_sft_v2.yaml
```

该入口与仓库 V1 实际使用的 `llamafactory-cli train` 一致，并明确使用已有 `.venv-gpu` 环境。本阶段未执行该命令。
