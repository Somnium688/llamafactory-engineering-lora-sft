# V2.0.2d 原子 Rubric 同义表达与评分稳定性校准报告

## 1. 范围与不变量

本阶段只修改 required concept 的 `any_of`、规则评分/验证代码、测试与审计文档。Coverage/Holdout 的 `instruction`、`input`、`reference_answer`、领域、任务、难度和 leakage risk 均保持不变；训练集未修改，未执行训练或 Base/LoRA 推理。

重建前后核心字段指纹一致：

- Coverage 核心指纹：`5106cbc2052b5e4c641d2fbaef9bbd6e7cc49e1dac513c21d99d119603a25f8c`
- Holdout 核心指纹：`9bfe610888ec53a432565c307570c3bfda00956c95b81f9e5559efafe65cb3ef`
- 训练集 SHA-256：`b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d`

## 2. 同义表达校准结果

- required concepts 总数保持 382，不重新合并独立评分点。
- 修改 37 个原子 concept：Coverage 17、Holdout 20。
- 新增 74 条同义表达：Coverage 34、Holdout 40。
- 每个被校准 concept 均为 3 个表达；没有 concept 超过 3 个表达。
- 保持单表达 345 个：Coverage 190、Holdout 155。
- 多表达 concept 仍产生 37 条人工语义复核警告。静态校验与正反例测试验证匹配行为，但不自动证明自然语言表达完全等价。

重点补充了以下等价表达类型：停止/禁止/暂停动作，证据不足与无法判断，查询或核对外部状态，稳定业务动作幂等标识，回滚或缩流，重建索引/向量，锁与互斥保护，阻止部署/发布，ADC 饱和与动态范围检查。

## 3. 保持单表达的 concept

完整清单见 `reports/eval_v2_final/single_expression_concepts.csv`，每条状态均为“未审核”。分类如下：

| 保留原因 | 数量 |
| --- | ---: |
| 专有命令、路径或明确协议表达，不做宽泛扩展 | 33 |
| 固定数值、字段、枚举、配置名或日志事实，保持精确表达 | 52 |
| 尚无不改变原子含义的高置信同义改写，保留单表达待人工确认 | 260 |

前两类包括命令路径、JSON/固定字段、SHA/版本标识、维度和配置字段。第三类没有为了追求多表达而引入模糊词，后续只能在人工确认存在真正等价措辞时扩展。

## 4. 文本归一化与评分规则

- 使用 Unicode NFKC 与英文 `casefold`。
- 合并连续空白，统一中英文冒号、逗号和括号。
- 保留路径分隔符、下划线、连字符、数字及技术符号。
- 不使用编辑距离或语义相似度自动判分。
- `any_of` 使用明确短语匹配，并检查短语前后的局部否定上下文。
- “不应停止继续扣款”“无需查询外部交易”等否定句不会因包含正向短语而得分。
- forbidden claim 先于 required concept 命中处理；一旦命中明确错误结论，技术内容分归零并记录 forbidden hit。
- JSON、checklist、steps、fixed_fields 继续使用独立格式解析器，格式分与技术内容分分开记录。

## 5. 评分校准样例

`tests/fixtures/rubric_paraphrase_cases.json` 共 42 组：

- 正例 21 组，覆盖 RAG、Agent/LangGraph、LoRA/SFT、Python/Git/环境、802.11b、通用工程六领域。
- 正例命中 21/21，通过率 100%。
- 反例 21 组，误命中 0/21，误命中率 0%。
- 反例覆盖 `CCK`、`EOS`、`不满足`、`回退率`、`当前决策`、`独立字段`、`根因未定`、`同步误差`、`量化利用` 九个历史过宽表达。
- 反例同时覆盖独立要求互相替代、正向短语被否定、相反结论及只出现领域词等情况。

## 6. 数据分布与泄漏

- Coverage：60 条；六领域各 10；任务分布 12/18/10/8/6/6；难度 easy/medium/hard = 18/30/12。
- Coverage leakage：low/medium/high = 3/34/23。
- Holdout：36 条；六领域各 6；任务分布 12/8/4/4/4/4；难度 easy/medium/hard = 6/20/10。
- Holdout leakage：low=24、medium=12、high=0。
- Holdout 非空 input=32，日志/配置/状态计数=12，拒答=4，结构化输出=4。

## 7. SHA-256

| 文件 | V2.0.2d 前 | V2.0.2d 后 |
| --- | --- | --- |
| Coverage 数据 | `dbbb9445d9659c80b886de6890a8ac3ce990a4cec4c21785e8836a8021ba25e0` | `4d5e2b810f81d6e338de4bc7b873f53d76cc1d7c73f533b98d3d8ebcfcde6f72` |
| Holdout 数据 | `150c9be99ed71d9ef335d8c7cfdd445d5755a30ce9c5c4c028bb98c6b5f822e8` | `d27d3408962540204c1b17db17785b82c928276136da838b26966d07b289ed18` |
| Coverage manifest | — | `8889eb273fe12136ed403dcaedaafa3ebd9b8971d3ad17b709a4254756acb795` |
| Holdout manifest | — | `3423e4de937b0685092a2bc5a6d11851b579a10effea426cb527f4c6ed53c82b` |

## 8. 自动测试结果

| 命令 | 结果 |
| --- | --- |
| `python scripts/validate_dual_eval_sets.py` | PASS；Coverage/Holdout 均为 pass |
| `python -m unittest` | PASS；42 tests |
| `python scripts/check_project_structure.py` | PASS；28/28 checks |
| `git diff --check` | PASS；退出码 0 |
| `git status --short` | 已执行，只读列出工作区变更 |

## 9. 尚需用户确认

1. 人工确认 37 个多表达 concept 中的 74 条新增表达确实保持同一原子技术含义。
2. 审核 345 个单表达评分点，重点判断 260 个“暂无高置信同义改写”项是否需要补充人工认可表达。
3. 确认局部否定窗口对目标中文回答风格足够；规则不会使用更宽泛的模糊匹配兜底。
4. 继续确认 V2.0.2c 的 7 条技术修订和 12 条 medium leakage Holdout。
5. 完成 `docs/eval_v2_final_review.md` 的人工批准后，再记录最终数据与 manifest 哈希并冻结。

两份 manifest 仍为 `draft_for_final_review`，人工批准状态仍为“未审核”；本阶段不会自动改为 `frozen` 或 `human_approved`。
