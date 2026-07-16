# V2.0.3a 公平推理预检报告

## 1. 冻结数据验证

预检状态为 `pass`。Coverage、Holdout、Training 的实际 SHA-256 分别为：

- Coverage：`4d5e2b810f81d6e338de4bc7b873f53d76cc1d7c73f533b98d3d8ebcfcde6f72`
- Holdout：`d27d3408962540204c1b17db17785b82c928276136da838b26966d07b289ed18`
- Training：`b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d`

三者均与冻结值一致。两份 Manifest 的 `status`、`approval`、`combine_scores`、`rule_score_is_sufficient_alone` 和 `requires_blind_human_review` 也全部通过。本阶段没有修改冻结数据、Manifest、Rubric 或 leakage 信息。

## 2. 当前环境

- Windows 10，Python 3.11.9
- PyTorch `2.11.0+cu128`
- Transformers `4.56.2`
- PEFT `0.18.0`
- Tokenizers `0.22.2`
- CUDA `12.8` 可用
- GPU：NVIDIA GeForce RTX 5060 Laptop GPU
- 预检时可用/总显存：约 6.87 / 7.96 GiB
- 根仓库 commit：`820fe3f54dc6c918ab4bfe493e9cabe7526a2f28`
- LLaMA-Factory commit：`cabe59a343c89e343dd731798ea21f6fdf9989ca`

机器可读明细见 `reports/v2_0_3/preflight.json`。公开报告不记录用户主目录或模型缓存的敏感绝对路径。

## 3. Base 模型与 Adapter

Base 固定为 `Qwen/Qwen2.5-0.5B-Instruct`，来自本地缓存，缓存 revision 为 `7ae557604adf67be50417f59c2c2f167def9a775`。推理入口强制 `local_files_only`，并设置 `HF_HUB_OFFLINE=1` 与 `TRANSFORMERS_OFFLINE=1`。

Adapter 固定为 `outputs/qwen25_05b_lora`。其 Base 模型名、rank=8、alpha=16、dropout=0.05、目标模块 `q_proj/k_proj/v_proj/o_proj` 均匹配；权重 SHA-256 为 `466056998603a6da5c4a7d0aa8209ad3ddd1c1ca3c4e6ee32e41cd889bf60261`。LoRA Smoke 子进程已成功加载该 Adapter。

## 4. Prompt 构造

Prompt 只读取 `instruction` 和 `input`：空 input 仅使用 instruction，非空 input 使用 `instruction + “上下文：” + input`。消息数组只有一个 `user` 消息，不增加 system prompt；sample id 和所有评分、reference、rubric、leakage 字段都不会进入模型消息。

Base 与 LoRA 共用 `src/evaluation/prompt_builder.py`，并保存 `prompt_text` 的 SHA-256。Smoke Test 四条样本的 Base/LoRA Prompt SHA 序列完全一致。

## 5. 生成参数

固定配置为 greedy decoding：`do_sample=false`、`max_new_tokens=384`、`num_beams=1`、`repetition_penalty=1.0`、`use_cache=true`，随机种子为 42。`temperature/top_p/top_k` 不参与采样。

Base/LoRA 使用相同 Base tokenizer、相同 chat template、相同 FP16 dtype 和 CUDA device type。统一上下文上限为 4096 tokens，扣除最大输出后最大输入为 3712 tokens；超长输入统一按 tokenizer 的同一侧截断并记录 `input_truncated`。输出只做 tokenizer 解码，不执行答案改写、纠错或人工补全。

## 6. 公平性约束

公平性检查只验证实验条件，不比较答案优劣。它检查样本顺序、重复/遗漏 id、Prompt SHA、模型和 tokenizer、模板指纹、生成配置、最大输入长度、dtype/device、独立进程、Adapter 加载边界、空响应、推理错误和 Prompt 来源字段。

本次 `fairness.json` 状态为 `pass`，`response_quality_compared=false`，没有执行效果评分或 LLM-as-a-Judge。

## 7. Smoke Test 样本

固定使用以下四条 Holdout，并按此顺序分别运行 Base 和 LoRA：

1. `holdout_rag_001`
2. `holdout_agent_001`
3. `holdout_lora_001`
4. `holdout_wifi_001`

运行 id 为 `smoke_20260715T133634Z`，原始结果位于被 Git 忽略的 `runs/v2_0_3/`。没有执行 Coverage/Holdout 完整批量推理。

## 8. Smoke Test 运行结果

- Base：4/4 成功
- LoRA：4/4 成功
- 总回答数：8
- 模型加载错误：0
- 生成错误：0
- 空响应：0
- sample id 顺序：完全一致
- Prompt SHA：完全一致
- Adapter：在独立 LoRA 进程中成功加载；Base 进程未加载 Adapter

本节只报告运行完整性，不评价任何回答的质量。

## 9. 性能和资源

| 变体 | 平均输入 tokens | 平均输出 tokens | 平均单题耗时 | 峰值 CUDA 已分配显存 |
| --- | ---: | ---: | ---: | ---: |
| Base | 131.25 | 376.75 | 10.022 秒 | 0.949 GiB |
| LoRA | 131.25 | 132.75 | 5.369 秒 | 0.953 GiB |

峰值指标来自各自独立进程的 `torch.cuda.max_memory_allocated()`，不等同于系统级显存占用峰值。两组输出 token 数差异会显著影响单题耗时，因此当前耗时只用于资源规划。

## 10. 当前问题

首次编排被外层 10 秒执行超时在 Base 加载阶段终止，未写出回答；随后使用新 run id 完成正式 8 条 Smoke Test。

正式 Smoke 日志显示，Transformers 4.56.2 即使模型加载使用 `local_files_only=True`，仍会在生成阶段尝试对 Hub 上的自定义生成脚本做 HEAD 探测。当前网络策略阻断了探测，没有下载文件，也未影响本地生成。入口随后增加两个进程级离线环境变量，防止后续网络探测；为遵守总计只生成 8 条回答的限制，没有再次生成验证。

## 11. 是否适合完整批量推理

从冻结门禁、模型/Adapter 加载、公平性检查、CUDA 可用性和显存余量看，当前环境适合运行完整批量推理。建议仅通过已加入强制离线开关的入口执行，并继续让 Base/LoRA 使用独立进程。完整批量仍应由用户明确启动，本阶段未自动启动。

该结论只表示运行条件合格，不表示任何变体效果更好。

## 12. 完整推理预计耗时

按 96 个冻结样本分别运行 Base 和 LoRA，共 192 次生成，使用本次平均单题生成耗时线性外推约为 1477.5 秒，即约 24 分 37 秒。该数字不含两个进程的模型加载、预检、结果写入和公平性检查开销；实际规划建议预留约 27–30 分钟。

估算只基于每个变体 4 条 Smoke 样本，输出长度分布变化会造成偏差。
