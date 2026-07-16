# V2.0.3b 长度门禁报告

- run id：`length_gate_20260715T142711Z`
- 状态：`fail`
- 固定样本：`holdout_rag_001`、`holdout_agent_001`、`holdout_lora_001`、`holdout_wifi_001`
- Base：4/4 成功，EOS=1，max_new_tokens=3，error=0，空响应=0
- LoRA：4/4 成功，EOS=3，max_new_tokens=1，error=0，空响应=0
- Prompt SHA 序列：完全一致
- 生成配置：完全一致
- Base/LoRA 公平性检查：`pass`
- 输入截断：Base=0，LoRA=0
- 峰值 CUDA 已分配显存：1,026,545,664 bytes

Base 有 3 条样本达到固定的 512-token 上限，超过“每个变体最多 1 条”的继续条件。按照门禁规则，完整 192 条推理未启动，未自动提高生成上限，也未生成盲化文件或原始结果冻结 Manifest。

门禁原始文件 SHA-256：

- `length_gate_base.jsonl`：`31592a4fee79b8a250beb84937df82229434d4764aee587c185dc3880a7e6214`
- `length_gate_lora.jsonl`：`fc9a211cc0526fa33c899a951717da669337b94c22bff7d10e78021152d6b66a`
- `length_gate_fairness.json`：`8aa63cba4bc6c03384cf31bc6582a2db1ca6489bd7acc6df79b8358b6f6b5a38`
- `run_metadata.json`：`8df31f358cfd476674d7d36b4f7d8c9b8cfc3cb44b19299199a0d3a5788dbcf8`
