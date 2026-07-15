# 原始 JSONL 数据说明

旧版项目使用的原始 `train.jsonl` 和 `eval.jsonl` 当前未包含在本仓库中。当前被版本控制并作为既有实验依据的数据是：

- `data/engineering_train.json`
- `data/engineering_eval.json`
- `data/engineering_eval_with_keywords.json`

`scripts/convert_dataset.py` 用于把旧版项目或其他外部来源的 JSONL 数据迁移为当前的 JSON 数组格式。需要执行转换时，请自行提供：

```text
data/raw/train.jsonl
data/raw/eval.jsonl
```

原始数据不得包含 API Key、访问令牌、个人绝对路径、账号信息或其他敏感内容。提交任何原始数据前应单独确认其授权、隐私和版权状态。

每行最少需要包含 `instruction` 和 `output`；`input` 可以省略，脚本会将其规范化为空字符串。评测数据可以额外包含 `keywords`。

最小 JSONL 示例：

```jsonl
{"instruction":"什么是 LoRA？","input":"","output":"LoRA 是一种参数高效微调方法。"}
{"instruction":"如何排查模块导入失败？","output":"先确认解释器和虚拟环境，再检查安装位置与导入路径。","keywords":["解释器","虚拟环境","导入路径"]}
```

转换脚本默认禁止覆盖现有工程数据；只有明确传入 `--force` 才会写入已有目标文件。

