# V2.0.3b-1 长度门禁输出诊断

## 1. 诊断边界

本报告只读取 run `length_gate_20260715T142711Z` 的既有 8 条输出并重新分词；没有调用模型生成，没有修改原始门禁文件、冻结数据、Prompt、Rubric、权重或生成配置。公平性文件状态为 `pass`。

## 2. Tokenizer 与 EOS

- `eos_token`：`<|im_end|>`
- `eos_token_id`：`151645`
- `pad_token`：`<|endoftext|>`
- `pad_token_id`：`151643`
- `<|im_end|>` id：`151645`
- `<|endoftext|>` id：`151643`
- 门禁 metadata/generate 实传 EOS：`151645`
- chat template 使用 `<|im_end|>`：`True`
- EOS 配置结论：`correct`。当前实传 ID 覆盖 Qwen chat template 的结束标记。

## 3. 八条输出指标

重复 n-gram 比例定义为重复出现次数占全部 n-gram occurrence 的比例；最后 128 tokens 新增信息比例定义为尾部 4-gram 相对前文 4-gram 的新颖比例。长度本身不触发重复判定。

| variant | sample_id | tokens | stop | 完整结尾 | 半句 | rep-4 | rep-8 | 最长连续重复(tokens) | 同句最大次数 | 尾部新增 | 明显重复 | 分类 |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| base | `holdout_rag_001` | 355 | eos | True | False | 0.362 | 0.236 | 0 | 2 | 0.536 | False | - |
| base | `holdout_agent_001` | 512 | max_new_tokens | False | True | 0.306 | 0.095 | 0 | 1 | 0.760 | False | coherent_but_truncated |
| base | `holdout_lora_001` | 512 | max_new_tokens | False | True | 0.269 | 0.160 | 0 | 2 | 0.976 | False | coherent_but_truncated |
| base | `holdout_wifi_001` | 512 | max_new_tokens | False | True | 0.566 | 0.455 | 0 | 2 | 0.064 | True | repetitive_generation |
| lora | `holdout_rag_001` | 34 | eos | True | False | 0.000 | 0.000 | 0 | 1 | 1.000 | False | - |
| lora | `holdout_agent_001` | 59 | eos | True | False | 0.127 | 0.020 | 0 | 1 | 1.000 | False | - |
| lora | `holdout_lora_001` | 54 | eos | True | False | 0.020 | 0.000 | 0 | 1 | 1.000 | False | - |
| lora | `holdout_wifi_001` | 512 | max_new_tokens | False | True | 0.884 | 0.822 | 429 | 13 | 0.000 | True | repetitive_generation |

## 4. 达到上限的分类证据

### base / `holdout_agent_001`：`coherent_but_truncated`

- 可核查指标：repeat_4gram_ratio=0.306483; repeat_8gram_ratio=0.09505; same_sentence_max_repetitions=1; longest_continuous_repeat_tokens=0; tail_new_information_ratio=0.76; ending=unclosed_code_fence。
- 标题重复/整段重复：`False` / `False`。
- 自问自答：`False`；chat 特殊标记泄漏：`[]`。
- 最后 80 个解码 tokens：`的身份不会被重复执行。↩↩### 示例代码：↩↩假设我们使用的是Python的´psutil´库来模拟幂等保护机制，以下是一个简单的示例代码：↩↩´´´python↩import psutil↩↩# 假设我们有一个幂等保护机制↩# 这里我们假设幂等保护机制在每个事务中都记录了执行顺序↩# 这里我们只是`

### base / `holdout_lora_001`：`coherent_but_truncated`

- 可核查指标：repeat_4gram_ratio=0.269155; repeat_8gram_ratio=0.160396; same_sentence_max_repetitions=2; longest_continuous_repeat_tokens=0; tail_new_information_ratio=0.976; ending=no_complete_marker:分表现不佳，技术分数为8。
- 标题重复/整段重复：`False` / `False`。
- 自问自答：`False`；chat 特殊标记泄漏：`[]`。
- 最后 80 个解码 tokens：` **heldout_general technical_score**: Base=78 Adapter=61↩- **safety_refusal false_positive**: Base=3% Adapter=14%↩↩从这些数据中，我们可以看到模型在训练集上的表现非常好，但在领域评估和领域外评估中表现不佳。具体来说：↩↩- 在领域评估中，模型的Adapter部分表现不佳，技术分数为8`

### base / `holdout_wifi_001`：`repetitive_generation`

- 可核查指标：repeat_4gram_ratio=0.565815; repeat_8gram_ratio=0.455446; same_sentence_max_repetitions=2; longest_continuous_repeat_tokens=0; tail_new_information_ratio=0.064; ending=no_complete_marker: **同步信号调整：**。
- 标题重复/整段重复：`True` / `False`。
- 自问自答：`False`；chat 特殊标记泄漏：`[]`。
- 最后 80 个解码 tokens：`工作。↩     2. **相位调整：** 调整同步信号的相位，以确保CRC校验在所有速率下都能正常工作。↩   - **预期结果：** 通过调整同步信号的频率或相位，确保CRC校验在所有速率下都能正常工作。↩↩### 实验结果分析↩↩1. **同步信号调整：**↩  `

### lora / `holdout_wifi_001`：`repetitive_generation`

- 可核查指标：repeat_4gram_ratio=0.884086; repeat_8gram_ratio=0.821782; same_sentence_max_repetitions=13; longest_continuous_repeat_tokens=429; tail_new_information_ratio=0.0; ending=no_complete_marker:der CRC 有效，应。
- 标题重复/整段重复：`False` / `False`。
- 自问自答：`False`；chat 特殊标记泄漏：`[]`。
- 最后 80 个解码 tokens：` 是否包含错误帧。如果 payload 和 header CRC 有效，应检查 payload 是否包含错误帧。如果 payload 和 header CRC 无效，应先检查 payload 是否包含错误帧。如果 payload 和 header CRC 有效，应检查 payload 是否包含错误帧。如果 payload 和 header CRC 无效，应先检查 payload 是否包含错误帧。如果 payload 和 header CRC 有效，应`

## 5. 重复循环与半句截断

达到上限的 4 条中，明显重复生成 2 条，半句或未闭合结构截断 4 条。所有 8 条均未发现 chat 特殊标记泄漏或模型继续模拟 User/Assistant 自问自答。

## 6. 是否提高 max_new_tokens

不建议提高。按诊断规则 `B`，下一轮保持 `max_new_tokens=512`；增加长度会给重复模式更多延伸空间，不能处理本次主要原因。

## 7. repetition_penalty

建议使用轻微的 `repetition_penalty=1.05`。暂不增加 `no_repeat_ngram_size`，因为较强硬约束可能压制正常技术术语、字段名和分步骤说明中的合法重复。

## 8. 推荐的下一轮唯一配置

```json
{
  "do_sample": false,
  "max_new_tokens": 512,
  "num_beams": 1,
  "repetition_penalty": 1.05,
  "use_cache": true,
  "seed": 42,
  "eos_token_id": 151645,
  "pad_token_id": 151643
}
```

这是诊断建议，不是本阶段对配置文件的修改，也未据此执行推理。

## 9. 公平性与下一步

若项目所有者批准下一轮门禁，Base 与 LoRA 必须同时使用上述唯一配置、相同 tokenizer/chat template、相同四条样本和独立进程，因此不会破坏两变体的实验条件公平性。可以据此重新执行 8 条长度门禁，但本阶段没有执行。
