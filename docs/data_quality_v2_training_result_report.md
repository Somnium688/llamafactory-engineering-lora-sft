# Data Quality V2 正式训练结果报告

## 1. 结论

Data Quality V2 的 Qwen2.5-0.5B-Instruct LoRA/SFT 正式训练已正常完成 2 个 epoch，共 64 个 optimizer step。训练没有提前中断；已保存 `checkpoint-32` 与 `checkpoint-64`；状态文件将 `checkpoint-64` 登记为 best checkpoint，best metric 为 `eval_loss=3.3762876987457275`。

根输出目录 `outputs/qwen25_05b_lora_data_v2` 中的 `adapter_model.safetensors` 与 `checkpoint-64/adapter_model.safetensors` SHA-256 完全相同，同时与 `checkpoint-32` 的权重哈希不同。结合有效训练参数 `load_best_model_at_end=True`、`metric_for_best_model=eval_loss`、`greater_is_better=False`，后续推理和三方评测应使用根输出目录：

```text
outputs/qwen25_05b_lora_data_v2
```

本轮只整理和核验既有训练结果，没有重新训练、推理、调用外部裁判、修改数据或训练配置，也没有修改、覆盖或删除任何训练产物和 checkpoint。

## 2. 训练身份与配置

| 项目 | 实际值 |
|---|---|
| 正式训练配置 | `configs/qwen25_05b_lora_sft_v2.yaml` |
| 配置 SHA-256 | `fde874bf2db744fb4077a45099dd95f1d749a7b7fae691a8b864d23f6606d9ba` |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` |
| 固定 model revision | `7ae557604adf67be50417f59c2c2f167def9a775` |
| stage / finetuning | `sft` / `lora` |
| template | `qwen` |
| train dataset | `engineering_train_v2`，249 条 |
| validation dataset | `engineering_validation_v2`，28 条 |
| cutoff length | 512 |
| epoch | 2 |
| train/eval batch size | 1 / 1 |
| gradient accumulation | 8 |
| learning rate | `2.0e-4` |
| scheduler / warmup | linear / 0 step |
| optimizer | `adamw_torch_fused` |
| precision | fp16 |
| seed | 42 |
| save/eval strategy | epoch / epoch |
| save total limit | 2 |
| output directory | `outputs/qwen25_05b_lora_data_v2` |
| overwrite output directory | false |

LoRA 参数由正式配置与 Adapter 配置共同确认：rank 8、alpha 16、dropout 0.05，target modules 为 `q_proj,k_proj,v_proj,o_proj`，bias 为 `none`，task type 为 `CAUSAL_LM`。

## 3. 环境记录

结果整理时在项目正式 `.venv-gpu` 环境中只读检查到：

| 项目 | 值 |
|---|---|
| OS/Python | Windows，Python 3.11.9 64-bit |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU |
| 显存 | 8151 MiB |
| NVIDIA driver | 591.86 |
| PyTorch | 2.11.0+cu128 |
| CUDA runtime | 12.8 |
| Transformers | 5.6.0 |
| PEFT | 0.18.1 |
| LLaMA-Factory CLI | 0.9.6.dev0 |
| LLaMA-Factory submodule | `cabe59a343c89e343dd731798ea21f6fdf9989ca` |

训练产物没有内嵌一份完整的训练时环境快照，因此驱动和 Python 包版本是结果整理时的当前项目环境记录；GPU 型号与训练前冻结报告一致，不把当前查询结果扩大解释为独立的训练时环境证明。

## 4. 训练与评估过程

`trainer_state.json` 和 `trainer_log.jsonl` 没有记录“每个 epoch 的聚合 train loss”。它们记录每 5 个 global step 的训练 loss，以及每个 epoch 结束时的一次 eval loss。下表保留这一证据边界，不用临近 step 的区间 loss 冒充 epoch 平均值。

### 4.1 每个训练日志点

| epoch 位置 | global step | train loss | learning rate |
|---:|---:|---:|---:|
| 0.160643 | 5 | 4.195671 | 0.000187500 |
| 0.321285 | 10 | 3.839392 | 0.000171875 |
| 0.481928 | 15 | 3.745594 | 0.000156250 |
| 0.642570 | 20 | 3.864430 | 0.000140625 |
| 0.803213 | 25 | 3.590047 | 0.000125000 |
| 0.963855 | 30 | 3.694926 | 0.000109375 |
| 1.096386 | 35 | 3.556227 | 0.000093750 |
| 1.257028 | 40 | 3.493030 | 0.000078125 |
| 1.417671 | 45 | 3.517564 | 0.000062500 |
| 1.578313 | 50 | 3.408627 | 0.000046875 |
| 1.738956 | 55 | 3.388406 | 0.000031250 |
| 1.899598 | 60 | 3.439040 | 0.000015625 |

训练日志的局部波动正常存在，但从第一个日志点 4.195671 到最后一个日志点 3.439040 呈总体下降。最终全程平均 `train_loss` 为 3.651882082223892。

### 4.2 每个 epoch 的 evaluation

| epoch | global step | epoch 聚合 train loss | eval loss | eval runtime | eval samples/s | eval steps/s | evaluation 条目中的 learning rate |
|---:|---:|---|---:|---:|---:|---:|---|
| 1.0 | 32 | 未记录 | 3.4521822929382324 | 1.2840 s | 21.807 | 21.807 | 未记录；最近训练日志为 step 30、0.000109375 |
| 2.0 | 64 | 未记录 | 3.3762876987457275 | 1.2882 s | 21.735 | 21.735 | 未记录；最近训练日志为 step 60、0.000015625 |

epoch 2 相对 epoch 1 的 eval loss 下降 `0.07589459419250488`，相对下降约 2.20%。`eval_results.json` 在训练完成后的最终评估同样给出 `eval_loss=3.3762876987457275`；其中 runtime 为 1.2624 秒，属于同一最终模型的另一次结果汇总计时，不能与 Trainer epoch-end 条目的 1.2882 秒混为同一次 wall-clock 记录。

### 4.3 最终指标

| 指标 | 值 |
|---|---:|
| epoch | 2.0 |
| global step / max step | 64 / 64 |
| train loss | 3.651882082223892 |
| final eval loss | 3.3762876987457275 |
| train runtime | 78.3726 s |
| train samples/s | 6.354 |
| train steps/s | 0.817 |
| total FLOPs | 130473237159936 |

## 5. Best checkpoint 确认

根 `trainer_state.json` 直接记录：

| 字段 | 值 |
|---|---|
| `best_model_checkpoint` | `outputs/qwen25_05b_lora_data_v2\checkpoint-64` |
| `best_metric` | 3.3762876987457275 |
| `best_global_step` | 64 |
| `global_step` | 64 |
| `epoch` | 2.0 |

`metric_for_best_model` 和 `greater_is_better` 并不是根 `trainer_state.json` 的字段；不能声称从该 JSON 直接提取到它们。它们由实际保存的 `training_args.bin` 和正式 YAML 共同确认：

- `metric_for_best_model=eval_loss`
- `greater_is_better=False`
- `load_best_model_at_end=True`
- `eval_strategy=epoch`
- `save_strategy=epoch`

根 Adapter 权重与 checkpoint 的比较：

| 位置 | adapter 权重 SHA-256 | 与根目录相同 |
|---|---|---|
| 根输出目录 | `3b56abf97486f5b4e4e1c5d6fb46bcd8e10098b56643de475cf4e84e9b3f9ede` | 基准 |
| `checkpoint-32` | `df4924e07490141769263cab6f7548a39f3d5148901d51883a13ac9e7c9c1c3c` | 否 |
| `checkpoint-64` | `3b56abf97486f5b4e4e1c5d6fb46bcd8e10098b56643de475cf4e84e9b3f9ede` | 是 |

因此根目录 Adapter 对应 best checkpoint。由于 best checkpoint 同时也是训练的最后一个 checkpoint，仅靠权重哈希不能区分“最后一步权重”与“重新加载后的同一权重”；但 Trainer 的有效参数、best 状态登记和根/最佳 checkpoint 的逐字节一致性共同支持根目录为 `load_best_model_at_end` 后保存的最终 Adapter。

后续推理应优先使用根输出目录，而不是 checkpoint 目录。根目录是完整的便携推理产物；checkpoint 目录还包含 optimizer、scheduler、scaler 和 RNG 状态，主要用于训练恢复和审计。

## 6. Adapter 与输出完整性

根输出目录实际存在：

- `adapter_model.safetensors`
- `adapter_config.json`
- `tokenizer.json`
- `tokenizer_config.json`
- `chat_template.jinja`
- `trainer_state.json`
- `trainer_log.jsonl`
- `training_args.bin`
- `train_results.json`
- `eval_results.json`
- `all_results.json`
- `training_loss.png`
- `training_eval_loss.png`

关键 SHA-256：

| 文件 | SHA-256 |
|---|---|
| `adapter_model.safetensors` | `3b56abf97486f5b4e4e1c5d6fb46bcd8e10098b56643de475cf4e84e9b3f9ede` |
| `adapter_config.json` | `0a1d3ca19b246e4097def1cc57f73dc77c98a88b2db8fe155936bb2efe3fa858` |
| `trainer_state.json` | `84c02b5b1e003bbac9f9b805e156c58ef95847608d4262981a205aa5f38329f1` |
| 正式训练配置 | `fde874bf2db744fb4077a45099dd95f1d749a7b7fae691a8b864d23f6606d9ba` |
| `tokenizer.json` | `3fd169731d2cbde95e10bf356d66d5997fd885dd8dbb6fb4684da3f23b2585d8` |
| `tokenizer_config.json` | `0dc9b61076087a7aeb44b0e7332a8929c58771f0f25b4a5fc0cd3039453daa17` |
| `chat_template.jinja` | `8aa40ce145adb73cb3a75194dc0224702a95850ec5275cabb728496bbd749fc6` |

`adapter_config.json` 的 `base_model_name_or_path` 正确，但其 `revision` 字段为 null。后续三方评测仍应显式遵守正式训练配置固定的 base model revision，不能只靠 Adapter 配置恢复 revision。

## 7. 图表检查

两张图均为可正常打开的 640×480 PNG：

- `training_loss.png`：横轴为 `step`，纵轴为 `loss`；12 个原始点对应 trainer state 中 steps 5、10、…、60 的训练日志值。
- `training_eval_loss.png`：横轴为 `step`，纵轴为 `eval_loss`；只有 steps 32 和 64 两个真实 evaluation 点，数值与 trainer state 一致。

两图都有 `original` 与 `smoothed` 图例。评估图的 smoothed 连线只是对两个真实点的绘图叠加，不表示额外 evaluation，也不能解释为多轮连续验证曲线。图本身可用，无需重新设计或重绘。

## 8. 异常与风险检查

| 检查项 | 结果 | 依据与边界 |
|---|---|---|
| NaN/Inf | 未发现 | 训练状态、日志和结果 JSON 中全部数值为有限值 |
| OOM/CUDA/解析错误 | 未发现记录 | 产物中无错误记录，且训练完整到达 step 64；终端已知结果也报告无此类错误 |
| eval loss 持续恶化 | 否 | 仅两个评估点，且从 3.452182 降至 3.376288 |
| 明显过拟合 | 未发现 | train 日志总体下降，eval 同步改善；但仅两个 eval 点，不能证明泛化充分 |
| checkpoint 保存异常 | 未发现 | 两个预期 checkpoint 均存在且恢复文件完整，符合 `save_strategy=epoch` 和 `save_total_limit=2` |
| 训练提前中断 | 否 | epoch 2.0，global/max step 为 64/64 |
| 覆盖旧 Adapter | 否 | 新旧输出目录不同，`overwrite_output_dir=False`，baseline Adapter 哈希保持不变 |

## 9. Loss 走势与是否重训

训练 loss 从首个日志窗口 4.195671 总体下降到末个日志窗口 3.439040，中间存在小幅反弹；这符合小数据 LoRA 训练常见的 batch/窗口波动。eval loss 在第二个 epoch 继续下降，没有出现 train 下降而 eval 明显上升的典型过拟合信号。

两个 epoch 对“是否达到最优”提供的证据有限，因为 validation 只有 28 条且仅有两个 eval 点；绝对 loss 也不能单独判断任务是否成功。但本次计划就是一次 0.5B 正式训练，训练过程完整、配置生效、数值稳定、best checkpoint 正常、eval 未恶化，因此两个 epoch 足以完成本轮既定训练，不建议重新训练。

模型实际能力必须由后续冻结 Holdout V3 的 Base、旧 LoRA、新 LoRA 三方评测判断，不能从 train/eval loss 直接推出。当前报告不启动该评测。

## 10. 冻结资产复核

以下资产重新计算的 SHA-256 与既有冻结登记一致：

| 资产 | SHA-256 |
|---|---|
| 原始 V1 train | `b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d` |
| V2 candidate | `537fec23217b35dedffe33a9b75d6a8d57157023e93703db76e335227ed476b6` |
| V2 train | `d10ed9c9525abbb28954312e85707828b3f4ad4d10a5abf5dfe4838427573be7` |
| V2 validation | `0ca6614fef3688a361bcad11dea589c43046dad78cb008a122b724afc0bf2fa2` |
| Holdout V3 | `dc6ff075a7af595bf507fd5ae22f7e4ffe46376c3a2e1c1766b2f11723886435` |
| Holdout V3 manifest | `9d268692ff40317d9d0289e8f26218ff2e8ff4c0eaad4c79d67ef2a421ad56ba` |
| baseline_adapter_v1 权重 | `466056998603a6da5c4a7d0aa8209ad3ddd1c1ca3c4e6ee32e41cd889bf60261` |
| baseline_adapter_v1 配置 | `c926041a4e5dab6669b9bd69d2546622912cc5d1a1ce105b4613c0e50801e170` |
| 正式训练配置 | `fde874bf2db744fb4077a45099dd95f1d749a7b7fae691a8b864d23f6606d9ba` |

V2 数据数量仍为 candidate 277、train 249、validation 28，train/validation scenario family 交集为 0。

公开仓库整理阶段只对 V2 文件的 `source_reference` provenance 路径做了脱敏，因此本节登记的三个 V2 文件级 SHA-256 已同步更新。训练实际使用的 `instruction`、`input`、`output`、sample ID 和 split 均未改变，Adapter、Holdout、推理输出与裁判结果也未改变；旧/新哈希映射见 `reports/data_quality_v2/path_sanitization_manifest.json`。

## 11. 下一步三方评测建议与局限

下一阶段如获得明确授权，应在不修改 Holdout V3 的前提下，以固定 Base model revision、固定推理参数和同一评测代码分别评测 Base、`baseline_adapter_v1` 与本轮新 Adapter。新 Adapter 路径应固定为：

```text
outputs/qwen25_05b_lora_data_v2
```

评测前应再次核对本报告和 manifest 中的新旧 Adapter、Holdout、配置及数据哈希。当前结论仅证明训练执行完整、结果可审计和 checkpoint 选择一致；它不证明新 Adapter 优于 Base 或旧 LoRA，也不替代 Holdout V3 三方评测、人工 spot check 或误差分析。
