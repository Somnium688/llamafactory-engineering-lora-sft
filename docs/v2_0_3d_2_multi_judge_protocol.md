# V2.0.3d-2 独立双模型盲评与分歧复裁协议

## 目的与政策变更

原计划在模型辅助盲评后执行人工抽样复核。用户认为自己对 RAG、Agent、LoRA、Python/CUDA、802.11b 等跨领域样本的统一评分可靠性不足，因此主动取消该步骤。现有 manual spotcheck 页面与模板保留且不填写，状态固定为 `optional_manual_spotcheck_not_executed`。

替代方案为：保留第一次模型辅助盲评，使用一个独立外部模型完成第二次盲评，并仅对满足分歧条件的样本使用不同模型 ID 的第三裁判。该变更不修改冻结测试集、原始回答、reference 或 rubric。结果不得称为人工验证；模型裁判可能共享偏差，因此结论强度低于经过可靠人工复核的评测。

## 盲态与禁止事项

本阶段不读取解盲文件，不读取原始结果中的身份字段，不重跑被测模型推理，也不根据长度或文风推断回答来源。裁判输入不得含 A/B 真实身份、模型名称、映射、自动规则分、前序裁判结论或 generation-calibration 暴露信息。技术题中自然出现的相关训练概念不等于身份泄漏；检查目标是 A/B 与真实身份的断言或映射。

不得修改题目、回答、reference、rubric 或冻结 Manifest。不得使用任何被测 Qwen 模型作为裁判，不得把 API Key、完整本地路径或隐私信息写入产物。`.env` 持续由 Git 忽略。

## 冻结输入

`scripts/build_external_judge_input.py` 校验冻结盲化 holdout 的 SHA-256，排除 Manifest 中四条 generation-calibration 样本，再与冻结 holdout rubric 按 `sample_id` 合并。输出必须恰好为 32 个唯一 ID，每条仅含协议规定的九个字段，并另存 SHA-256。

## 外部模型配置

配置文件只保存环境变量名。运行时读取 `JUDGE_BASE_URL`、`JUDGE_API_KEY`、`JUDGE_MODEL` 与 `ADJUDICATOR_MODEL`。第二裁判与第三裁判均须独立于被测 Qwen；第三裁判模型 ID 必须与第二裁判不同，否则停止复裁。调用使用 OpenAI-compatible 非流式接口、`temperature=0`、`max_tokens=3000`、`response_format={"type":"json_object"}`、固定 prompt 和固定题目内容。

## 第二裁判、断点与失败处理

正式运行前必须先用 `scripts/run_external_judge_smoke.py` 对冻结输入第一条执行恰好一次真实 API 调用。Smoke 的 raw、score 和 metadata 只写入 `reports/v2_0_3/multi_judge/smoke/`，不计入正式 32 条检查点。只有 HTTP 成功、响应非空、message content 为严格 JSON、样本 ID/评分范围/reviewer_type 全部合法、身份断言扫描通过且密钥未进入产物时，才允许启动正式运行。失败时记录 HTTP 状态、错误类别和脱敏摘要并安全停止。

每题先呈现 instruction、input 和 A/B 回答，再呈现 reference 与 rubric；reference 不是唯一合法答案。裁判必须返回严格 JSON，评分范围沿用既有四维量表，`reviewer_type` 固定为 `independent_llm_blind_judge`。

每次响应先检查 `finish_reason`：`stop` 才继续解析；`length` 记为 `output_truncated` 并重试；其他值记录脱敏错误并停止当前样本。每次失败均把脱敏后的原始 content、finish reason、累计尝试号和错误类别追加到 raw JSONL。解析只允许去除包住整个响应的 Markdown/JSON 代码围栏，禁止修补缺失引号、括号或任何裁判内容。

外部 JSON 的 15 个实质判断字段必须完整且严格合法，程序不得补写或修改评分、偏好、重大错误判断或理由。`sample_id` 与 `reviewer_type` 是唯一允许本地规范化的固定元数据：缺失 `sample_id` 时注入当前输入 ID，返回错误 ID 时拒绝；缺失或错误 `reviewer_type` 时强制使用当前运行角色。scores JSONL 保存规范化后的完整记录，并用 `metadata_normalized` 与 `normalized_fields` 审计实际处理过的元数据；raw JSONL 始终保留模型原始响应。两次追加均立即 flush 与 fsync。解析或 API 失败最多重试三次，重试 payload 不变。续跑先校验已有 scores；若 raw 中已有核心字段合法但仅固定元数据需要规范化的响应，则直接从 raw 恢复，避免重复调用。最终失败写 metadata 并阻止后续冻结与解盲。

## 一致性统计与分歧定义

两裁判比较仅做 32 条小样本描述：A/B/tie 分布、preference 完全一致率、Cohen's kappa、各答案各维度的平均绝对分差/完全一致率/相差不超过 1 分比例、重大事实错误一致率、置信度分布，以及按领域和任务的一致率。不声称统计显著。

任一条件成立即进入复裁：preference 不同；任一裁判低置信；任一答案技术正确性相差至少 2 分；任一答案重大事实错误判断不同；一方 tie 而另一方作 A/B 选择；或两名裁判均认为双方都有重大事实错误。

## 第三裁判与解析

第三裁判只处理分歧清单，且 prompt 仅投影冻结九字段；不展示前两次结论、分歧原因、自动分或身份信息。其 `reviewer_type` 固定为 `independent_llm_blind_adjudicator`。

若前两名裁判 preference 一致，最终 preference 使用一致值；不一致时使用第三裁判 preference。无复裁样本的各维度分取前两名均值；有复裁样本取三名中位数。重大事实错误在前两名一致时沿用一致结果，否则取三名多数票。若三名 preference 分别为 A、B、tie，则 `still_uncertain=true` 且 `final_preference=null`，不强制选胜者。

## 冻结门槛

只有第二裁判完成 32 条、所有分歧完成复裁、API 错误数为零、最终结果完整且全部哈希可复算时，才写入状态为 `blind_multi_judge_results_frozen_before_unblinding` 的 Manifest。冻结前不得统一解盲。
