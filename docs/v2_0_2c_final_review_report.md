# V2.0.2c 双层评测集最终技术修订与 Rubric 校准报告

## 1. 修订范围与边界

本阶段只修订双层评测数据、数据生成脚本、Rubric/格式验证器、审计产物和人工审核文档。未修改 `data/engineering_train.json`，未执行训练、Base/LoRA 推理或依赖下载。两份 manifest 状态继续为 `draft_for_final_review`，人工批准状态为“未审核”。

## 2. 七条技术修改

1. `rag_context_005`：改为“使现有旧缓存失效，并在新的缓存键中加入 `kb_version`”，保留先验证新版本完整、再切换和双向验收的顺序。
2. `holdout_rag_004`：明确 `metadata_rows` 是逐向量元数据记录；将“原子事务”校准为事务、两阶段发布或带回滚门禁的受控切换。
3. `holdout_pyenv_001`：命令改为 `.\.venv\Scripts\python.exe -c "import sys, torch; print(sys.executable, torch.__version__, torch.version.cuda)"`；保留裸 `pip` 指向系统解释器的证据，并要求使用 `.venv` 的 `python.exe -m pip` 验证。
4. `holdout_pyenv_006`：区分支持多平台标记的通用 lock 和平台专用 lock；不再要求所有锁文件都逐平台生成，但两类方案都必须在目标平台实际验证。
5. `holdout_wifi_001`：把发送侧 `CCK symbol mapper output` 改为接收侧 `CCK demodulator/decoder decision output`，参考答案使用 CCK 码字判决和差分相位恢复术语。
6. `holdout_wifi_003`：把 `header_rate=11Mbps` 改为 `PLCP SIGNAL decoded_payload_rate=11Mbps`；明确 descrambler 未运行时，CRC fail 不能成为有效的独立诊断证据。
7. `holdout_general_005`：区分“证明唯一根因”与“事故止损”；当影响严重、回滚安全且可逆时允许先回滚或缩流，并将影响程度、可逆性、回滚风险拆成独立评分点。

## 3. Rubric 全量校准

- 检查范围：Coverage 60 条、Holdout 36 条，共 96 条。
- V2.0.2b required concepts：350 个。
- V2.0.2c required concepts：382 个，其中 Coverage 207、Holdout 175。
- 共净拆分 32 个原子 required concepts；每条样本为 3～6 个评分点。
- 每个 `any_of` 只保留一个经 reference 自检通过的具体规范表达；不再用互不等价的原因、动作或验证项互相兜底。
- 多候选表达的同义性无法由静态脚本完全证明。验证器对此只允许输出人工复核警告，不将其伪装成语义证明；当前数据多候选 `any_of` 数量为 0，警告数量为 0。
- 技术内容自检、格式解析、Rubric 静态质量和分项计分结构错误均为 0。

重点校准覆盖：`holdout_rag_003`、`holdout_agent_001`、`holdout_agent_005`、`holdout_lora_001`、`holdout_lora_004`、`holdout_lora_005`、`holdout_pyenv_005`、`holdout_wifi_004`、`holdout_wifi_005`、`holdout_general_003`，以及本阶段六条 Holdout 技术修订样本。

## 4. 删除的过宽匹配表达

已从 required `any_of` 中删除以下过宽兜底：`CCK`、`EOS`、`不满足`、`回退率`、`当前决策`、`独立字段`、`根因未定`、`同步误差`、`量化利用`。同时移除了其他长度仅 1～3 字符的泛化匹配；最终短词与黑名单命中均为 0。

## 5. 格式校验与分项计分

- JSON：使用 `json.loads`，要求顶层可解析，并逐项检查 `required_fields`。
- checklist：使用 Markdown 复选框正则，检查实际复选框数量是否达到 `min_items`。
- steps：使用编号行正则，检查实际编号步骤数量是否达到 `min_items`。
- fixed_fields：逐字段检查独立的 `字段名：值` 行，并检查字段数量。
- Coverage 非自由格式解析：JSON 2、checklist 2、steps 1、fixed_fields 1。
- Holdout 非自由格式解析：JSON 1、checklist 1、steps 1、fixed_fields 1。
- 每条 rubric 增加 `score_components`：技术内容分以 `required_concepts` 为依据，格式分以 `expected_format` 为依据，并强制 `record_separately=true`。

## 6. 分布与泄漏复核

- Coverage：60 条；领域各 10；任务分布 12/18/10/8/6/6；难度 easy/medium/hard = 18/30/12；leakage low/medium/high = 3/34/23。
- Holdout：36 条；六领域各 6；任务分布 12/8/4/4/4/4；难度 easy/medium/hard = 6/20/10。
- Holdout leakage：low=24、medium=12、high=0。
- 非空 input=32，日志/配置/状态下限计数=12，should_abstain=4，structured_output=4。

## 7. SHA-256

| 文件 | V2.0.2c 前 | V2.0.2c 后 |
| --- | --- | --- |
| Coverage 数据 | `4c87bc95363d8ab6aa2bf8acdfde358598e46a90f35e01b8d6e4f9bfa5ce2d37` | `dbbb9445d9659c80b886de6890a8ac3ce990a4cec4c21785e8836a8021ba25e0` |
| Holdout 数据 | `d85dcd4e4a927b792bbe76ad741a7aae24bc25d586fa27d20a87f319cee76d24` | `150c9be99ed71d9ef335d8c7cfdd445d5755a30ce9c5c4c028bb98c6b5f822e8` |
| Coverage manifest | — | `1c5b9f07e2d6006dca4deb53c076b2cc3e701435a4b6533c1f4a6c3f899b3c1d` |
| Holdout manifest | — | `9a6658132f5cb90a499fe80bc1d489f81df6b9e50a6a54a78c0da8a258785340` |
| 训练集（只读核对） | `b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d` | `b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d` |

## 8. 自动检查结果

| 命令 | 结果 |
| --- | --- |
| `python scripts/validate_dual_eval_sets.py` | PASS；Coverage/Holdout 均为 pass |
| `python -m unittest` | PASS；32 tests |
| `python scripts/check_project_structure.py` | PASS；25/25 checks |
| `git diff --check` | PASS；退出码 0 |
| `git status --short` | 已执行；用于列出当前工作区变更，不改变文件状态 |

## 9. 仍需用户确认

1. 人工确认 7 条技术修订的业务语义和术语边界。
2. 重点复核 12 条 medium leakage Holdout，确认不存在与单条训练题本质同构的处理路径。
3. 确认 32 个净新增原子评分点的权重策略；当前每个 required concept 记一个技术内容点，格式点独立记录。
4. 确认结构化输出的格式容忍度，例如 Markdown 空格、中文编号和字段值的语义等价范围。
5. 完成 `docs/eval_v2_final_review.md` 的人工批准；当前 43 个审核行全部为“未审核”。

在以上人工确认完成并记录最终哈希前，不应将 manifest 改为 `frozen` 或 `human_approved`，也不应进入 Base/LoRA 推理。
