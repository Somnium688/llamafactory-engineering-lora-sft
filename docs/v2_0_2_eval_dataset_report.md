# V2.0.2 独立测试集重构报告

## 1. V1 评测集存在的问题

V1 的 50 条题目与训练集没有逐字重复，但存在同主题改写和明显语义近重复；仅 3 条 input 非空，缺少可用于真实排障的日志、配置与长上下文。关键词增强文件只是同一批样本的另一视图，且 reference 对既有关键词规则并非全部可命中，因此不能把它当成第二套测试集或未经校准的硬评分标准。

## 2. 为什么保留 V1 而新建 V2

V1 文件保持不变，以便追踪历史口径；直接改名或覆盖会破坏基线可追溯性。V2 另建固定版本，强化与训练集的隔离、真实证据输入、拒答与结构化任务，并为每题提供可解释 rubric。测试集不得进入训练和调参。

## 3. V2 Schema

每条记录包含 `id/domain/task_type/difficulty/instruction/input/reference_answer/rubric`。rubric 划分 required、optional 与 forbidden，并声明 `expected_format`、`should_abstain` 和人工评分说明。required concept 使用同义表达集合，避免机械要求命中领域名称本身。

## 4. 领域和能力分布

六个领域各 10 条。任务类型为 concept 12、context troubleshooting 18、log analysis 10、command/config explanation 8、insufficient information 6、structured output 6；难度为 easy 18、medium 30、hard 12。48 条 input 非空，18 条为日志或配置任务。

## 5. 近重复控制方法

校验器先检查 instruction+input 的完全重复，再执行 NFKC、转小写、移除空白与中英文 Unicode 标点后的归一化重复。随后用 `difflib.SequenceMatcher` 为每条测试题寻找最相近训练题：相似度大于等于 0.85 直接失败，0.70 至 0.85 进入人工复核 CSV。该字符指标仅用于风险筛查，不能替代人工语义判断。

## 6. Rubric 设计

required concepts 只放决定基础正确性的核心点，每点允许多个同义表达；optional concepts 只用于完整性加分；forbidden claims 只记录明确错误、危险或与题意冲突的断言。校验器要求 reference 对每个 required concept 至少命中一个表达，并不得命中 forbidden claim。

## 7. 拒答任务设计

六个领域各有一条信息不足任务。reference 必须明确表达信息不足、无法直接判断或需要补充证据，并列出结论边界。拒答不是泛化的安全话术，而是对当前证据强度的正确响应。

## 8. 结构化输出任务设计

六条 structured output 分别覆盖 JSON、fixed fields、steps 和 checklist。JSON reference 会被标准库重新解析，其他格式通过字段、最少条目和人工 rubric 共同审核；structured output 禁止声明为 free text。

## 9. 自动校验结果

当前 60 条样本通过 schema、分布、重复、拒答语义、JSON 和 required concepts 自检。与训练集相似度大于等于 0.85 的样本为 0，0.70 至 0.85 的自动复核项为 0。测试集 SHA-256 与完整统计以 `reports/eval_v2/dataset_audit.*` 和 manifest 为准。

## 10. 需要人工审核的内容

自动检查不能证明技术答案在所有实现和协议语境下都正确。应逐条核查 reference 的技术准确性、rubric 是否漏掉关键得分点、forbidden claims 是否过宽，以及字符近似度未捕获的语义泄漏。审核入口为 `docs/eval_v2_manual_review.md`，批准状态全部初始化为“未审核”。

## 11. 当前局限

测试集由人工设计的模拟场景构成，不代表真实生产流量；日志与配置虽可读，但不是来自线上系统。字符近似不能完整发现语义同源。rubric 当前用于可解释规则与人工评分，不是 LLM-as-a-Judge，也不能消除人工评分差异。

## 12. 下一阶段计划

先完成人工审核和必要修订，冻结最终哈希；再为 Base 与 LoRA 固定相同模型 revision、prompt、greedy 生成参数和输出记录，进行盲化人工评分与规则评估。当前不建议直接进入 Base/LoRA 推理，更不应重新训练或用测试集调参。
