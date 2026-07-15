# V2 双层评测集摘要

## 定位与结论边界

- `engineering_eval_coverage_v2.json` 是领域覆盖诊断集，用于检查领域内知识、排障路径和表达稳定性。
- `engineering_eval_holdout_v2.json` 是独立泛化集，用于 Base/LoRA 的主要泛化对比。
- 两套结果不能简单合并成一个分数；应分别报告 coverage 与 holdout 指标。
- coverage 的 high leakage 是设计上允许的领域内诊断属性，不算数据错误，但它限制结论范围，不能用于证明未见场景泛化。
- holdout 必须没有 high leakage；当前模型辅助语义复核为 low=24、medium=12、high=0。

## 数据规模与分布

- coverage：60 条；leakage={'high': 23, 'low': 3, 'medium': 34}；track=`domain_coverage`。
- holdout：36 条；六领域各 6 条。
- holdout 任务分布：{'command_config_explanation': 4, 'concept_explanation': 4, 'context_troubleshooting': 12, 'insufficient_information': 4, 'log_analysis': 8, 'structured_output': 4}。
- holdout 难度分布：{'easy': 6, 'hard': 10, 'medium': 20}。
- holdout 非空 input：32；日志/配置下限计数：12；拒答：4；结构化：4。

## V2.0.2c 七项技术修订

- `rag_context_005`：先失效现有旧缓存，并在新缓存键中加入 `kb_version`。
- `holdout_rag_004`：定义逐向量 metadata 计数，使用事务、两阶段发布或带回滚门禁的受控切换。
- `holdout_pyenv_001`：修正 PowerShell 解释器命令，保留裸 `pip` 的系统解释器证据，并要求 `.venv` 的 `python.exe -m pip` 验证。
- `holdout_pyenv_006`：区分通用多平台 lock 与平台专用 lock，并要求目标平台实测。
- `holdout_wifi_001`：改用接收侧 CCK demodulator/decoder、码字判决和差分相位恢复术语。
- `holdout_wifi_003`：改为 PLCP SIGNAL 解码速率；未运行 descrambler 时 CRC fail 不作为独立诊断证据。
- `holdout_general_005`：区分唯一根因证明与事故止损，并纳入影响、可逆性和回滚风险。

## Rubric 与格式校准

- required concepts：V2.0.2b 共 350 个，V2.0.2c 共 382 个，净拆分增加 32 个原子评分点。
- coverage / holdout 技术内容自检错误：0 / 0。
- coverage / holdout 格式解析错误：0 / 0。
- coverage / holdout 分项计分结构错误：0 / 0。
- coverage 格式解析：{'checklist': 2, 'fixed_fields': 1, 'json': 2, 'steps': 1}；holdout 格式解析：{'checklist': 1, 'fixed_fields': 1, 'json': 1, 'steps': 1}。
- any_of 静态同义性警告：coverage=17、holdout=20；静态脚本不声称能够证明语义等价。

## V2.0.2d 同义表达与评分稳定性

- 同义校准 concept：coverage=17、holdout=20，合计=37。
- 新增同义表达：coverage=34、holdout=40，合计=74。
- 保持单表达：coverage=190、holdout=155，合计=345；主要为命令路径、固定字段/枚举、数值维度、配置名或暂无安全同义改写的评分点。
- 多表达 concept 继续产生人工复核警告；fixture 与单元测试验证规则行为，但不替代最终语义批准。

## 语义复核与人工重点项

- holdout high：0。
- medium：12，需重点人工复核：`holdout_rag_003`, `holdout_rag_006`, `holdout_agent_003`, `holdout_agent_005`, `holdout_lora_003`, `holdout_lora_005`, `holdout_pyenv_001`, `holdout_pyenv_004`, `holdout_wifi_003`, `holdout_wifi_005`, `holdout_wifi_006`, `holdout_general_003`。
- low：24。
- `unique_scenario_note`、近邻训练主题和判定原因见 `holdout_similarity_review.csv`。

## 哈希与状态

- 原始 V2（保持不变）：`23f04a1f7ab747015b8a6c0bfa461fc86ef43b93c2886913c54f3f6718d57915`。
- V2.0.2a reviewed draft（保持不变）：`a76ee647ade91705752a8d360036150c3d20a055d7483f3cedf09c562369e463`。
- coverage：`4d5e2b810f81d6e338de4bc7b873f53d76cc1d7c73f533b98d3d8ebcfcde6f72`。
- holdout：`d27d3408962540204c1b17db17785b82c928276136da838b26966d07b289ed18`。
- V2.0.2c 前 coverage：`4c87bc95363d8ab6aa2bf8acdfde358598e46a90f35e01b8d6e4f9bfa5ce2d37`。
- V2.0.2c 前 holdout：`d85dcd4e4a927b792bbe76ad741a7aae24bc25d586fa27d20a87f319cee76d24`。
- V2.0.2d 前 coverage：`dbbb9445d9659c80b886de6890a8ac3ce990a4cec4c21785e8836a8021ba25e0`。
- V2.0.2d 前 holdout：`150c9be99ed71d9ef335d8c7cfdd445d5755a30ce9c5c4c028bb98c6b5f822e8`。
- train：`b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d`。
- coverage / holdout 状态均为 `frozen_for_v2_0_3_evaluation`，批准标识均为 `approved_for_v2_0_3`。

## 冻结结论

项目所有者已批准两套数据用于 V2.0.3 对照实验。自动规则分不是最终效果结论；Coverage 与 Holdout 必须分开报告，并结合盲化人工评分和 Bad Case 分析。当前冻结版本不得根据后续推理结果静默修改。
