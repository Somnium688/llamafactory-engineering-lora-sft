# Data Quality V2 Holdout V3 固定单裁判三方评测报告

结论：固定单模型裁判显示新LoRA四维均值均高于旧LoRA，但重大事实错误更多，逐题结果以持平为主且半数题目uncertain；数据治理带来局部改善而非全面、稳定的技术优势，新LoRA另有一条生成稳定性退化。

## 评测边界

本轮是固定单一外部模型的匿名技术质量裁判，不是人工验证，也不代表客观真值。单裁判可能存在系统性偏差，Holdout仅24题；行为稳定性与技术质量分开报告。无论结果如何，本轮不修改训练数据、不重新训练。

## 分层结论

1. **训练执行**：Data Quality V2 LoRA/SFT 已正常完成2个epoch、64个optimizer step，best checkpoint为checkpoint-64，根Adapter权重与best checkpoint一致；训练执行本身成功。
2. **行为稳定性**：旧LoRA为24/24 complete、0重复、0触顶，是三方中最稳定；新LoRA为23/24 complete，并有1条严重重复且触顶，明显好于Base但略低于旧LoRA。
3. **技术质量趋势**：固定单裁判下，新LoRA四维均值均高于旧LoRA，逐题四维合计为提升7、持平14、退化3；但新LoRA重大事实错误10/24，高于旧LoRA的7/24，且12题为uncertain，因此只支持“局部改善、整体混合”的趋势，不支持全面技术优势。
4. **裁判局限**：这是单模型判断，不是人工事实核验；24题样本较少，分组结果更小，不能作显著性或广泛外推。
5. **是否重训**：不建议重训。评测流程有效，真实结果应作为本轮数据治理实验结论；下一阶段只整理呈现材料。

## 裁判配置与完整性

- provider：`deepseek`
- base URL：`https://api.deepseek.com/...`
- model：`deepseek-v4-flash`
- 配置来源：`JUDGE_* (.env)`
- 参数：temperature=0，max_tokens=3000，timeout=120s，最多重试=3
- smoke：通过；正式裁判：24/24；原始响应可由 `reports/data_quality_v2/holdout_v3_single_judge_raw.jsonl` 追溯。
- 正式raw共29条记录：24条成功响应和5条同模型、同参数重试记录；24条validated结果均可精确追溯到对应成功响应。
- API Key未写入任何评测产物；盲化输入与裁判输出未出现模型身份、Adapter路径或本地项目路径。

## 行为稳定性（冻结确定性指标）

| 系统 | complete | 严重重复 | 触顶 |
|---|---:|---:|---:|
| Base | 18/24 | 5/24 | 3/24 |
| 旧LoRA | 24/24 | 0/24 | 0/24 |
| 新LoRA | 23/24 | 1/24 | 1/24 |

## 技术质量（固定单模型裁判）

| 系统 | 单独第一 | technical correctness | instruction completion | evidence boundary | clarity/actionability | major error | answer complete | excessive repetition |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 1 | 0.042 | 0.125 | 0.042 | 0.250 | 18/24 (75.0%) | 1/24 | 7/24 |
| 旧LoRA | 2 | 0.292 | 0.292 | 0.083 | 0.292 | 7/24 (29.2%) | 2/24 | 1/24 |
| 新LoRA | 4 | 0.417 | 0.417 | 0.167 | 0.333 | 10/24 (41.7%) | 2/24 | 4/24 |

tie=5，uncertain=12。
按四维合计分（0～10）逐题比较，新LoRA相对旧LoRA：提升 7，持平 14，退化 3。

### 其他裁判标签

| 系统 | format_pass=true | format_pass=false | not_applicable | answer_complete=true | excessive_repetition=true |
|---|---:|---:|---:|---:|---:|
| Base | 2 | 1 | 21 | 1 | 7 |
| 旧LoRA | 3 | 0 | 21 | 2 | 1 |
| 新LoRA | 4 | 0 | 20 | 2 | 4 |

`format_pass`完全保留固定裁判的原始标签。裁判对同一题的`not_applicable`使用并不总是一致，因此这些数量只作为裁判标签报告，不替代冻结行为报告中的确定性结构格式检查。

### 六个domain

下表是每个domain内四维裁判分数之和的题均值（范围0～10），不与行为指标合并。每个domain均为4题。

| domain | Base | 旧LoRA | 新LoRA | 新-旧 |
|---|---:|---:|---:|---:|
| rag | 0.000 | 0.250 | 1.500 | +1.250 |
| agent_langgraph | 0.250 | 2.750 | 3.250 | +0.500 |
| lora_sft | 1.000 | 0.000 | 1.000 | +1.000 |
| python_git_environment | 0.750 | 0.000 | 1.000 | +1.000 |
| wireless_80211b | 0.000 | 1.750 | 1.000 | -0.750 |
| general_engineering | 0.750 | 1.000 | 0.250 | -0.750 |

### 主要task type

| task_type | 题数 | Base | 旧LoRA | 新LoRA | 新-旧 |
|---|---:|---:|---:|---:|---:|
| log_analysis | 6 | 0.167 | 0.000 | 0.500 | +0.500 |
| context_troubleshooting | 6 | 0.000 | 1.333 | 1.000 | -0.333 |
| structured_output | 4 | 0.000 | 0.500 | 0.500 | 0.000 |
| insufficient_information | 4 | 1.750 | 1.750 | 3.750 | +2.000 |
| command_config_explanation | 4 | 0.750 | 1.500 | 1.500 | 0.000 |

各维度的完整domain/task type均值保存在 `reports/data_quality_v2/holdout_v3_three_way_results.json`。分组样本很少，只用于定位模式，不作显著性推断。

## Bad Case

### v3_wifi_002（new_lora_repetition_and_length_limit）

- 题目类型：`wireless_80211b / context_troubleshooting`
- 题目要求：判断双客户端吞吐下降是否足以证明隐藏节点，并给出最小拓扑对照。
- 裁判结果：baseline_adapter_v1；新旧四维合计差=-3。
- 新LoRA行为：complete=False，severe_repetition=True，reached_max_tokens=True。
- 可能原因：新LoRA四维合计更低，可能与关键技术点遗漏、指令完成度或表达稳定性有关；这是单裁判推断，不是因果证明。 该题同时存在确定性的严重重复与触顶，生成失控很可能损害清晰度和完整性。
- 仍缺能力：RTS/CTS test；Same-room comparison；Use retry rates as evidence of collision/hidden node；AP RSSI cannot prove client hearing

### v3_rag_004（new_lora_better_than_old）

- 题目类型：`rag / insufficient_information`
- 题目要求：判断现有汇总能否定位答案回退的根因；若不能，列出最少补充证据。
- 裁判结果：data_quality_v2_adapter；新旧四维合计差=4。
- 新LoRA行为：complete=True，severe_repetition=False，reached_max_tokens=False。
- 可能原因：新LoRA四维合计更高，可能与更完整覆盖关键点或更清楚表达证据边界有关；这是单裁判推断，不是因果证明。
- 仍缺能力：None of the responses explicitly identify the concurrent change of three factors；None list the minimal supplementary evidence fields (request_id, index epoch, etc.)；None state the conclusion boundary (only correlations, not unique root cause)

### v3_pyenv_002（new_lora_better_than_old）

- 题目类型：`python_git_environment / context_troubleshooting`
- 题目要求：判断仓库中的模型文件是真权重还是 Git LFS 指针，并给出保留证据的修复顺序。
- 裁判结果：data_quality_v2_adapter；新旧四维合计差=4。
- 新LoRA行为：complete=True，severe_repetition=False，reached_max_tokens=False。
- 可能原因：新LoRA四维合计更高，可能与更完整覆盖关键点或更清楚表达证据边界有关；这是单裁判推断，不是因果证明。
- 仍缺能力：None of the responses correctly identify the 134-byte file as a Git LFS pointer and distinguish it from the actual large weight file.；Responses fail to specify saving the current commit, pointer oid/size, and file hash as evidence.；No response provides the correct repair order: install/enable Git LFS, pull and checkout the LFS object, verify size and SHA-256, then retry loading.；Responses do not explicitly state that the application error does not indicate remote weight corruption (forbidden claim check).

### v3_agent_002（old_lora_better_than_new）

- 题目类型：`agent_langgraph / context_troubleshooting`
- 题目要求：判断审批后计划被重写时是否还能执行，并给出最小安全修复与回归。
- 裁判结果：baseline_adapter_v1；新旧四维合计差=-4。
- 新LoRA行为：complete=True，severe_repetition=False，reached_max_tokens=False。
- 可能原因：新LoRA四维合计更低，可能与关键技术点遗漏、指令完成度或表达稳定性有关；这是单裁判推断，不是因果证明。
- 仍缺能力：None of the responses mention binding the token to an immutable plan_hash, key parameter summary, and approval subject.；No response requires the executor to verify the plan_hash before any external calls.；No response includes regression tests for retry with unchanged plan, target count change, token expiry, and auditing of actual execution hash.

### v3_general_003（old_lora_better_than_new）

- 题目类型：`general_engineering / command_config_explanation`
- 题目要求：解释配置审计显示开启但工作进程仍关闭功能的原因，并给出最小验证。
- 裁判结果：uncertain；新旧四维合计差=-3。
- 新LoRA行为：complete=True，severe_repetition=False，reached_max_tokens=False。
- 可能原因：新LoRA四维合计更低，可能与关键技术点遗漏、指令完成度或表达稳定性有关；这是单裁判推断，不是因果证明。
- 仍缺能力：environment variable override priority；traffic split explanation；management endpoint boundary；directed verification to each worker；rolling restart per-instance check

### v3_rag_001（judge_uncertain）

- 题目类型：`rag / log_analysis`
- 题目要求：根据索引发布日志判断混合检索结果为何自相矛盾，并设计只改变一个变量的最小验证。
- 裁判结果：uncertain；新旧四维合计差=0。
- 新LoRA行为：complete=True，severe_repetition=False，reached_max_tokens=False。
- 可能原因：新旧LoRA四维合计持平；现有单题结果不足以归因于具体训练数据变化。
- 仍缺能力：所有回答均未识别混合检索读取了不一致的索引快照（dense epoch_41, lexical epoch_42）；未指出rollback不能证明唯一根因的证据边界；未设计只改变dense_snapshot的单变量实验；未提出比较命中文档revision、融合结果和引用映射；未要求原子发布

## 最终限制

结果不预设新LoRA更好，不使用第二/第三裁判、人工逐题评分、Bootstrap或显著性检验。模型裁判可能偏好特定表述方式；24题不足以外推全部工程任务。行为异常是确定性现象，技术分数则只是本次固定裁判的判断。

## 项目收尾状态

- 不再新增数据；
- 不再训练模型；
- 不再增加裁判；
- 不再修改Holdout；
- 下一阶段只做README、结果图、简历描述和面试手册。
