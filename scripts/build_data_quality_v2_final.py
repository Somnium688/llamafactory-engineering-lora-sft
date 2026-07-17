"""Build and freeze the controlled Data Quality V2 candidate and split.

This script is intentionally local and deterministic.  It does not train a model,
perform inference, call an API, or modify any frozen evaluation artifact.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEED = 20260716
EXPECTED_HASHES = {
    "data/engineering_train.json": "b8101bcd3b13e8c5bb49887c96afda0e2abcfd207c24d226d55cc192f245cd5d",
    "data/evaluation/engineering_eval_holdout_v3.json": "dc6ff075a7af595bf507fd5ae22f7e4ffe46376c3a2e1c1766b2f11723886435",
    "data/evaluation/engineering_eval_holdout_v3_manifest.json": "9d268692ff40317d9d0289e8f26218ff2e8ff4c0eaad4c79d67ef2a421ad56ba",
    "outputs/qwen25_05b_lora/adapter_model.safetensors": "466056998603a6da5c4a7d0aa8209ad3ddd1c1ca3c4e6ee32e41cd889bf60261",
    "outputs/qwen25_05b_lora/adapter_config.json": "c926041a4e5dab6669b9bd69d2546622912cc5d1a1ce105b4613c0e50801e170",
}

KEEP_REWRITE = {
    13, 22, 24, 27, 28, 34, 44, 55, 83, 108, 136, 153, 162, 163, 177,
    179, 182, 188, 195, 197, 202, 209, 220, 223, 229, 231, 232, 235, 238,
    248, 266, 270, 272, 280, 285,
}
RELABEL = {4, 5, 56, 186, 246, 256, 262, 267}
ORIGINAL_REWRITE = {
    1, 6, 16, 31, 36, 46, 48, 50, 61, 62, 64, 66, 67, 68, 69, 70, 72,
    73, 74, 75, 76, 86, 95, 96, 101, 107, 111, 115, 121, 122, 125, 127,
    134, 143, 148, 151, 152, 178, 181, 183,
}
RESCUED_DROP = {92, 99, 189}
HIGH_RISK_RETAINED = {152, 178}
HIGH_RISK_EXCLUDED = {181, 183}
CONFIRMED_DROP = {
    91, 93, 94, 97, 98, 100, 102, 103, 104, 105, 106, 118, 119, 131,
    133, 138, 141, 142, 157, 230, 249, 283,
}
READY_BLUEPRINTS = {
    "BPV2-002", "BPV2-007", "BPV2-009", "BPV2-018", "BPV2-019",
    "BPV2-021", "BPV2-023", "BPV2-027", "BPV2-028", "BPV2-029",
    "BPV2-030", "BPV2-039", "BPV2-040", "BPV2-048", "BPV2-049",
    "BPV2-055",
}

RELABEL_OVERRIDES = {
    4: ("RAG", "概念解释"),
    5: ("RAG", "概念解释"),
    56: ("802.11b", "证据边界"),
    186: ("Python/Git/环境", "日志排障"),
    246: ("LoRA/SFT", "概念解释"),
    256: ("802.11b", "日志排障"),
    262: ("Python/Git/环境", "操作配置"),
    267: ("Python/Git/环境", "操作配置"),
}

# Complete replacements are used where an append-only edit would preserve a factual,
# safety, or evidence-boundary defect.
REPLACEMENTS = {
    86: "训练与推理应使用一致的 chat template、角色边界和特殊 token。最小验证是用同一条样本分别打印训练预处理文本与推理输入，比较角色标记和末尾生成提示；仅凭输出变差不能唯一证明是 prompt 格式导致，还要排除模型、adapter 和生成参数差异。",
    92: "隐藏节点指两个终端彼此侦听不到、却都能与同一 AP 通信；两端可能同时发送并在 AP 处碰撞。RTS/CTS 只能在部分负载和报文长度下缓解，实际效果取决于场景。验证时应固定拓扑与业务量，对比启用前后的重传率、吞吐和冲突相关统计；没有这些观测时，不能仅凭吞吐下降确认隐藏节点。",
    95: "先分阶段定位：确认终端是否能扫描到目标 SSID，再核对国家码、信道、加密方式、密码和 MAC 过滤。随后对齐终端与 AP 日志的时间，区分扫描、认证、关联和获取地址在哪一步失败。每次只改一个配置并重复原连接步骤；只有双方日志或抓包证据一致时，才能归因到具体阶段。",
    96: "先保存修复前的最小复现条件，用相同输入、配置和环境执行原复现步骤，确认现象消失；再运行受影响模块和相邻路径的回归测试，并检查是否出现新异常。若问题偶发，应重复多次或保留监控窗口。一次成功只能说明该次未复现，不能单独证明根因已彻底消除。",
    99: "output 应写希望模型学习生成的完整目标答案，并与 instruction 和 input 中的证据一致。答案至少覆盖结论、必要步骤、验证方法和证据不足时的边界；结构化任务还要满足指定 schema。构造后应检查字段完整、事实来源、危险命令、近重复和长度异常，而不是只追求语气统一。",
    101: "先区分“模型生成了空内容”与“后处理显示为空”：记录格式化后的 prompt、输入 token 数、原始 generate 返回长度和解码前后的 token。再核对模型与 tokenizer/adapter 身份、chat template、max_new_tokens、停止 token 和截断逻辑。逐项做最小对照；在看到原始 token 前，不能把问题直接归因于模型加载失败。",
    107: "先记录解析器返回的页数、每页字符数和异常信息，并抽查少量脱敏文本。字符数接近 0 时，再检查是否为扫描件、加密 PDF、特殊编码或解析器不支持的版面；扫描件需要独立 OCR 流程。只有确认解析文本非空且页码映射正确后，才进入切分与 embedding，并用一个已知关键词验证可检索性。不要把含敏感内容的全文写入普通日志。",
    111: "不要把固定 chunk_size 当成结论。先以段落边界为主建立一个中等长度基线，再选取覆盖短答、跨段和表格场景的真实问题，对候选长度与 overlap 做受控对比。记录期望片段的 Recall@k、噪声片段和上下文是否被截断。若没有相同语料、相同问题集和相同检索配置的结果，只能给出试验起点，不能断言某个数值最优。",
    115: "先固定语料、切分方式和 top-k，构造中文问题及期望来源，记录当前模型的 Recall@k 和典型误召回。再在同一问题集上替换候选中文或多语言 embedding，并重新生成独立索引后比较。中英文无关片段只是线索，也可能来自切分、metadata 或查询表达；没有受控对照前不能唯一归因于 embedding 模型。",
    121: "先核对展示的引用 ID 是否与实际送入生成器的 chunk 一致，再检查该 chunk 是否包含支持答案的句子。若检索证据错误，优先修复过滤、rerank 或 metadata 映射；若证据正确而回答偏离，再检查 prompt、上下文截断和生成设置。验收时逐条建立“答案陈述—引用片段”对应关系；仅有相同主题不等于引用支持结论。",
    122: "先保留每条候选证据的来源、版本、发布日期和适用范围，并把冲突句并列展示。只有项目已有明确的权威级别或版本规则时才能自动排序；否则应在答案中说明冲突并请求补充依据。验证时检查最终结论是否能追溯到选定来源。不能仅凭“日期更新”推断内容一定更权威。",
    125: "将解析、切分、embedding 和写库拆成可恢复阶段，为文档版本与 chunk 计算稳定 ID，并持久化每阶段状态。重试前先判断操作是否幂等；外部调用可使用有限次数退避，写库则用稳定 ID 做 upsert，避免重复向量。验收应模拟某阶段失败后恢复，核对 chunk 总数、唯一 ID 和状态一致；不能只看重试请求返回成功。",
    127: "state 是节点间传递的共享执行状态，应使用明确且类型稳定的字段，例如 question、messages、tool_result、error 和 final_answer。节点只读写约定字段，路由依据可枚举状态而不是自由文本。最小验证可让每个节点记录输入/输出字段名，并测试正常、空结果和错误三条路径；state 中出现值不代表该值已经过业务校验。",
    134: "高风险操作应先生成包含对象、范围和影响的 pending_action，再进入 confirmation 节点；只有确认内容与当前 pending_action 的不可变标识一致，才允许执行。超时、修改参数或重复提交都应使旧确认失效，并为执行工具设置幂等键。测试至少覆盖拒绝、确认后参数变化和重复确认，不能把任意 confirmed=true 当成长期授权。",
    143: "LoRA adapter 的必要核心文件通常是 adapter_config.json 和 adapter 权重（如 adapter_model.safetensors）；是否同时出现 tokenizer 文件取决于训练中是否修改或另存 tokenizer。核对时先读取 adapter_config 的 base_model_name_or_path 和 PEFT 配置，再检查权重文件可读。目录文件齐全只能证明产物结构存在，仍需用匹配的基础模型做受控加载验证。",
    148: "先记录当前 trl、transformers 和相关依赖版本，并用 inspect.signature(SFTTrainer.__init__) 查看本环境真实签名；再把报错参数与签名逐项对照。只修改已确认不兼容的参数，并运行一个极小数据的初始化或单步测试。不同版本的替代参数并不固定，不能在没有版本和 traceback 的情况下断言应改成 processing_class 或回退到某个 Trainer。",
    151: "adapter 权重和 adapter_config 是加载 LoRA 的核心产物。tokenizer 只有在新增特殊 token、修改 chat template 或需要冻结本地版本时才必须随实验一起保存；否则可记录并复用基础模型对应 tokenizer。验证时比较训练与推理的 tokenizer 标识、特殊 token 和模板，并做一次受控加载。仅把 tokenizer 文件复制到目录不能证明二者一致。",
    152: "先核对 outputs/qwen25_05b_lora 中的 adapter_config.json 和 adapter_model.safetensors，并与 reports/v2_1/baseline_registry.json 记录的路径、大小和 SHA-256 对齐。然后使用 configs/qwen25_05b_lora_infer.yaml 指定的同一基础模型、adapter 和 qwen template，通过现有推理入口做一条加载冒烟检查；正式训练前再用独立 validation 做批量观察。文件存在或单条回答正常只证明产物可读与链路可运行，不能证明模型效果提升。",
    153: "应使用训练时相同架构、参数规模和权重身份的基础模型；先核对 adapter_config.json 中的 base_model_name_or_path、目标模块和本地 registry。不同架构或层尺寸通常会在加载时失败；即使接口未报错，也不能据此认定组合有效。最小验证包括无缺失/多余键的加载记录和固定提示的受控生成，但效果结论仍需独立评测。",
    163: "先在仿真中注入已知频偏，并固定其余信道条件与随机种子；记录注入值、估计值及补偿前后的相位轨迹或相关峰。BER 对比必须使用足够比特数和相同噪声样本。估计接近注入值且指标改善可支持该测试条件下有效，但不能外推到未覆盖的 SNR、动态频偏或真实硬件。",
    178: "先用 git status 和 git diff --cached 确认权重处于未跟踪、已暂存还是已提交状态。未提交时可取消暂存并补充 .gitignore；若文件已被跟踪，仅添加忽略规则不会使其停止跟踪，应先评估协作影响并制定索引或历史清理方案。不要在未备份、未确认远端和协作者状态时执行改写历史操作；清理后用 git ls-files 和仓库体积复核。",
    189: "路径含空格时，命令行参数必须作为一个参数传入；PowerShell 中应使用引号并优先让脚本通过 pathlib.Path 接收路径。最小验证是打印程序实际收到的 argv 和解析后的绝对路径，再检查文件是否存在。空格只是常见原因之一，中文、权限、转义和工具自身兼容性也需分别验证，不能仅凭路径形式断定失败原因。",
}

ADDITIONS = {
    1: "最小工程验证可用一条已知答案的问题保存检索候选、最终上下文和引用，分别判断问题出在召回还是生成；只看到流畅回答不能证明检索有效。",
    6: "选型时应在同一语料与问题集上比较 Recall@k 和误召回，并固定切分与距离度量；向量距离更近只表示模型空间中的相似，不自动等于工程答案正确。",
    13: "每次评估应冻结数据版本、检索参数和生成配置，并抽查低分样本；自动指标只能作为观测，不能替代对证据是否真正支持答案的检查。",
    16: "最小链路测试应分别覆盖成功、工具失败和停止条件，并保存每个节点的输入输出摘要；轨迹完整只能证明流程可追踪，不代表决策一定正确。",
    22: "验证改动时应固定一组失败 query，对比改动前后的来源命中与噪声比例；若没有同条件对照，不能把结果改善归因于某一个 query 改写策略。",
    24: "至少测试 success、timeout 和 malformed_result 三种 fixture，确认失败分支不会进入事实汇总；错误被结构化记录也不等于外部事实已得到验证。",
    27: "可用同一目标重复运行若干次，比较 steps schema、路由和终止原因；若差异仍大，再判断是模型采样、输入歧义还是工作流约束不足。",
    28: "选型前应列出是否需要动态规划、工具组合和失败恢复；若固定流程已覆盖需求，就没有证据证明引入 Agent 会带来净收益。",
    31: "验收时核对可训练参数、adapter 配置与基础模型身份，并做一次独立加载；训练 loss 下降不能单独证明下游能力提升。",
    34: "只改变一个超参数并使用同一 validation 比较，才能观察 alpha 的相对影响；单次输出风格变化不足以唯一归因于 alpha。",
    36: "构造后应检查模板格式、空字段、重复和证据边界，并用独立 validation 观察；训练集 loss 不能替代泛化评估。",
    44: "调整后用相同最小 batch 先跑一个短步骤并记录峰值显存；fp16 和 gradient checkpointing 是否可用取决于硬件与版本，不能在未验证时承诺兼容。",
    46: "课程或仿真项目应分别保存配置、同步/解调中间量和统计口径；看到波形或建立连接并不能证明 RX、CRC 或 BER 已通过。",
    48: "报告吞吐时需注明测试工具、包长、时长、方向与环境，并把 11 Mbps 明确标为 PHY 上限；不同测试条件的数字不可直接比较。",
    50: "应在同一时间窗口对齐 RSSI、噪声、重传与吞吐，再通过改变距离或信道做对照；单个 RSSI 数值不足以唯一定位根因。",
    55: "换信道或改变距离时应保持业务量与设备配置不变，并重复测量；改善现象支持某个假设，但仍需 AP/终端统计或频谱证据确认。",
    61: "定位记录至少要形成“现象—证据—假设—单变量实验—复验”链条；若一次改动同时改变多个变量，就无法可靠归因。",
    62: "最小案例应附启动命令、依赖版本和预期/实际结果，并由另一环境按说明复现；只缩短代码但无法稳定触发，不算可用复现。",
    64: "过滤后要保留首个异常前后的上下文，并用 request_id 串联跨模块事件；没有时间与关联 ID 时，不能仅按日志相邻关系推断因果。",
    66: "保存脱敏后的请求摘要、状态码、响应体和服务端关联 ID，再用最小请求复现；一次重试成功只说明故障可能是间歇性的。",
    67: "启动校验应在使用配置前失败，并打印来源与非敏感摘要；修改后重启并读取实际生效值，避免只检查文件内容却未确认运行时配置。",
    68: "用相同请求直接调用后端并保存响应，再与浏览器收到的内容对照；Network 面板正常也不能排除前端对响应的二次转换问题。",
    69: "无论使用断点还是日志，都应固定同一复现输入并记录观察点；调试工具显示的单次状态不能替代并发或线上条件下的证据。",
    70: "每次增强观测后都应记录复现率和触发条件，固定随机种子只适用于随机路径；若无法复现，应保留不确定性而不是宣布根因。",
    72: "回归结果应记录代码版本、数据哈希和通过/失败明细；模型项目还要保证 validation 与训练样本隔离，避免把记忆当成改进。",
    73: "结论应链接到可复核日志、配置或测试，明确哪些是假设、哪些已验证；无法复现时要如实记录证据缺口。",
    74: "先在全新虚拟环境用同一安装命令复现，并保存 Python、pip 和第一条错误；更换镜像后成功不等于原根因一定是网络。",
    75: "修正后先运行最小数据或 dry-run 入口，再检查输出目录和退出码；脚本启动成功不代表训练配置或数据语义正确。",
    76: "在同一问题集上对候选模型分别重建索引并比较期望 chunk 的命中；模型榜单或向量维度不能替代项目语料上的实测。",
    83: "应测试摘要前后关键字段、来源和错误码是否仍可追溯，并设置长度上限；摘要可读不等于未丢失决策所需证据。",
    108: "OCR 后应抽查字符错误、页码映射和表格顺序，再用已知关键词验证检索；识别出非空文本不等于内容准确。",
    136: "为每条恢复边设置最大重试次数和终止状态，并用超时、参数错误、权限错误 fixture 验证路由；捕获异常不代表业务可以安全继续。",
    162: "验证时可注入已知频偏并观察补偿前后的相位斜率；没有本振或运动证据时，不能仅凭星座旋转区分具体来源。",
    177: "修正后先输出 Path.cwd() 和目标路径的 resolve() 结果，再从同一启动入口读取文件；能找到文件后仍需排除权限和内容格式问题。",
    179: "更换源或代理后应在干净环境复现并校验包版本与来源；下载速度改善不能证明依赖组合已兼容。",
    182: "选择解释器后应重新打开终端，再比较 sys.executable 与 python -m pip --version 的路径；版本号相同但可执行文件不同仍可能使用不同环境。",
    188: "修正后用包含中文的最小文件做读写回环，并比较终端输出与文件字节；只改变终端代码页不能保证所有子进程编码一致。",
    195: "应为展示层建立允许字段清单并测试绝对路径、用户名和查询参数均被移除；日志可见性还需通过权限测试验证。",
    197: "用已知日期边界的文档测试包含与排除结果，并明确时区和闭区间规则；没有结构化时间字段时，应说明无法可靠执行时间过滤。",
    202: "测试应覆盖缺少多个字段、用户取消和补充后恢复三条路径，并确保旧 pending_action 失效；收到补充文本不等于参数已经通过校验。",
    209: "应在多个已知 SNR 与频偏条件下记录估计误差和失败率；平滑后曲线更稳定不等于估计无偏，也不能替代 BER/CRC 证据。",
    220: "应保存子问题、各自召回来源和合并后的去重依据，再用需要两跳证据的问题复验；召回多个片段并不自动构成完整推理链。",
    223: "最小验证应包含精确命中、大小写变体和不存在错误码，并确认返回片段确实来自对应条目；关键词命中本身不保证处理步骤适用。",
    229: "抽样核对章节摘要是否覆盖限制条件和数值，并检查全局摘要能追溯到章节；层级摘要会累积误差，不能只用流畅度验收。",
    231: "应测试租户隔离、过期清理和会话结束后的检索不可见性，并核对原文与向量同时清理；仅删除前端记录不足以证明数据已移除。",
    232: "测试文档更新和权限收回后旧 key 是否失效，并记录命中版本；TTL 到期并不能替代权限与知识库版本进入缓存键。",
    235: "用可控超时工具验证 retry_count、最大重试与降级路径，并确保非幂等工具不会盲目重试；记录 timeout 不代表操作未在外部完成。",
    238: "测试正常、可恢复错误和不可恢复错误，确认状态与用户反馈一致；捕获所有异常但继续执行可能掩盖失败。",
    248: "应在同一独立 validation 上比较各 epoch 或 checkpoint，而不是从 train_loss 推断最佳轮数；样本少时还需关注方差。",
    266: "修正后打印 repr(path) 与 Path(path).resolve() 并检查 exists()；原始字符串只解决 Python 转义，不解决权限或路径本身不存在。",
    270: "样例集应记录问题、参考证据与评分规则，并与训练数据去重；人工样例存在并不自动保证标注一致，应做抽查。",
    272: "用权限拒绝 fixture 验证不会调用后续工具，并检查审计事件只含脱敏字段；友好提示不能替代实际的权限边界。",
    280: "切分后应检查每个 chunk 长度、页码和段落索引，并用跨页问题测试召回；长度合规不等于语义边界合理。",
    285: "写入前应显式选择续训、新实验目录或停止，并记录数据/配置哈希；目录可写不代表覆盖旧产物是安全的。",
}


BLUEPRINT_DATA = [
    {
        "sample_id": "BPV2-002", "domain": "RAG", "task_type": "多步骤决策",
        "instruction": "现有报告能否用于决定采用切分策略 A 还是 B？请给出决策步骤和停止条件。",
        "input": "报告记录了 vector_only、hybrid_rrf、hybrid_rrf_rerank 三种检索模式及 Recall@5、MRR、nDCG@5、延迟；没有记录 chunk_size、overlap、切分策略 A/B 或对应对照结果。",
        "output": "1. 先检查可比性：当前报告比较的是检索与重排模式，不是切分策略。\n2. 可用证据只能说明既定语料下三种检索模式的指标差异，不能归因到 A 或 B。\n3. 为 A/B 分别固定语料、embedding、top-k 和评测问题，记录相同 qrels 下的 Recall@k、噪声片段与延迟。\n4. 只有对照结果和切分参数都可追溯时再选择；否则停止决策并标记“证据不足”，不能从现有报告外推。",
        "source_type": "existing_local_project_evidence", "source_reference": "local_evidence/rag/docs/development/v1_4_rerank_report.md",
        "quality_notes": "以报告的明确范围和缺失字段构造，不虚构切分实验。",
    },
    {
        "sample_id": "BPV2-007", "domain": "RAG", "task_type": "多步骤决策",
        "instruction": "rerank 提高了部分召回指标但延迟明显升高，应如何决定是否默认启用？",
        "input": "同一 12 题 chunk qrels：hybrid_rrf 的 Recall@5=54.17%、MRR=0.5958、nDCG@5=0.4801、平均耗时=10.97ms；hybrid_rrf_rerank 分别为 62.50%、0.5722、0.5088、578.83ms，其中 reranker=564.48ms。报告注明延迟为本机 CPU 实测。",
        "output": "1. 分开看收益：Recall@5 和 nDCG@5 提升，但 MRR 略降，不能概括为所有排序指标都改善。\n2. 量化代价：该机器上平均检索耗时增加约 568ms，且大部分来自 reranker。\n3. 按业务设门槛：先确定可接受延迟、首条命中与 Top-5 覆盖哪个更重要。\n4. 默认模式应保留低延迟的 hybrid_rrf；只有高精度场景满足延迟预算时再选择 rerank。部署到其他硬件前必须重测；12 题结果不足以支持普遍结论。",
        "source_type": "existing_local_project_evidence", "source_reference": "local_evidence/rag/docs/development/v1_4_rerank_report.md",
        "quality_notes": "数值来自本地报告，保留小样本和硬件边界。",
    },
    {
        "sample_id": "BPV2-009", "domain": "RAG", "task_type": "证据边界",
        "instruction": "根据下面的离线结果，判断检索为空时是否允许系统直接回答，并按事实、推断、未知、补证输出。",
        "input": "answerability 集共 22 条。hybrid_rrf：accuracy=0.8182，false_answers=4；hybrid_rrf_rerank：accuracy=1.0，false_answers=0。文件未给出生产流量、置信区间或逐条失败内容。",
        "output": "事实：在这 22 条离线样本上，hybrid_rrf 有 4 次错误作答，rerank 配置记录为 0 次。\n推断：当前小样本支持为“证据不足时拒答”设置显式分支，并继续检查 rerank 对可回答性判断的影响。\n未知：不知道结果能否外推到生产问题，也不知道检索为空的逐条原因和统计不确定性。\n补证：保存空检索 fixture、期望行为和逐条判定，扩充独立样本并复核错误类型。在补证前，不应把一次离线 100% 当成允许无证据直接回答的依据。",
        "source_type": "existing_local_project_evidence", "source_reference": "local_evidence/rag/eval/results/answerability_results.json",
        "quality_notes": "只引用登记结果，不使用或复制 Holdout V3。",
    },
    {
        "sample_id": "BPV2-018", "domain": "Agent/LangGraph", "task_type": "结构化输出",
        "instruction": "把下面的失败轨迹整理成可解析 JSON 事件摘要；不要补写未出现的调用结果。",
        "input": "run_id=run-7 turn=2 | component=tool.search | status=failed | error_type=timeout | duration_ms=3012 | input_summary=query=adapter hash | secret=Bearer *** | trace 摘要上限 500 字符",
        "output": "{\"run_id\":\"run-7\",\"turn\":2,\"component\":\"tool.search\",\"status\":\"failed\",\"error_type\":\"timeout\",\"duration_ms\":3012,\"input_summary\":\"query=adapter hash\",\"sensitive_data_present\":false,\"result\":null,\"evidence_boundary\":\"轨迹只证明工具超时，不能证明搜索是否在外部完成或结果内容\"}",
        "source_type": "existing_local_project_evidence", "source_reference": "local_evidence/agent/docs/upgrade_v2/24_v2_3_trace_model_log.md",
        "quality_notes": "fixture 脱敏；字段遵循本地 trace 设计的 run/turn/status 与摘要边界。",
    },
    {
        "sample_id": "BPV2-019", "domain": "LoRA/SFT", "task_type": "配置诊断",
        "instruction": "解释这组 LoRA 配置的容量与正则含义，并给出最小验证步骤。",
        "input": "model=Qwen/Qwen2.5-0.5B-Instruct\nlora_rank=8\nlora_alpha=16\nlora_dropout=0.05\nlora_target=q_proj,k_proj,v_proj,o_proj\nlearning_rate=2e-4\nepochs=2",
        "output": "配置解读：rank=8 决定每个目标层低秩更新的容量；alpha=16 与 rank 共同形成缩放；dropout=0.05 是 adapter 分支的正则；目标模块覆盖注意力的 q/k/v/o 投影。\n最小验证：核对运行时打印的可训练参数和目标模块，保存 adapter_config，再与当前 YAML 逐项比较；用极小批次确认能前向和保存。\n边界：这些值是冻结基线配置，不代表对所有数据最优；是否过拟合必须看独立 validation，不能从 train loss 单独判断。",
        "source_type": "existing_local_project_evidence", "source_reference": "configs/qwen25_05b_lora_sft.yaml",
        "quality_notes": "基于冻结 YAML，不声称配置最优。",
    },
    {
        "sample_id": "BPV2-021", "domain": "LoRA/SFT", "task_type": "配置诊断",
        "instruction": "检查训练与推理 chat template 是否已发现不一致，并说明还需要什么证据。",
        "input": "训练：model=Qwen/Qwen2.5-0.5B-Instruct, template=qwen。\n推理：model=Qwen/Qwen2.5-0.5B-Instruct, adapter=outputs/qwen25_05b_lora, template=qwen。",
        "output": "配置对比：两份配置的基础模型和 template 都一致，因此现有 YAML 没有显示 chat template 不匹配。推理配置还明确指定了 adapter。\n验证步骤：对同一条样本分别打印训练预处理文本和推理实际 prompt，比较角色标记、特殊 token、末尾生成提示与 tokenizer 身份。\n证据边界：配置相同不等于运行时格式必然相同；在看到格式化文本和 tokenizer 记录前，不能排除代码路径或版本差异。",
        "source_type": "existing_local_project_evidence", "source_reference": "configs/qwen25_05b_lora_sft.yaml; configs/qwen25_05b_lora_infer.yaml",
        "quality_notes": "把原 Blueprint 的“不一致”作为待诊断假设，不伪造故障。",
    },
    {
        "sample_id": "BPV2-023", "domain": "LoRA/SFT", "task_type": "日志排障",
        "instruction": "根据环境摘要判断 CUDA 状态，给出结论、证据、最小验证和边界。",
        "input": "OS=Windows 10\nPython=3.11.9\ntorch=2.12.0+cpu\ncuda_available=false\ncuda_runtime=not available\ngpu_name=not available through PyTorch",
        "output": "结论：当前 Python 环境安装的是 CPU 构建的 PyTorch，且 PyTorch 未发现可用 CUDA。\n证据：torch 版本含 +cpu，cuda_available=false，运行时与 GPU 名称均不可用。\n最小验证：记录 sys.executable，执行 torch.__version__、torch.cuda.is_available()，并核对安装来源；若机器应有 GPU，再单独检查驱动。\n边界：这些信息只描述该解释器中的 PyTorch，不能证明物理机器没有 GPU，也不能证明换环境后 CUDA 仍不可用。",
        "source_type": "existing_local_project_evidence", "source_reference": "reports/baseline_v1/environment.json",
        "quality_notes": "使用已保存环境快照，不虚构 GPU。",
    },
    {
        "sample_id": "BPV2-027", "domain": "LoRA/SFT", "task_type": "配置诊断",
        "instruction": "核对基础模型与 Adapter 身份是否匹配，并说明可验证到哪一层。",
        "input": "推理配置 base_model=Qwen/Qwen2.5-0.5B-Instruct。registry 的 adapter_name=baseline_adapter_v1，source=outputs/qwen25_05b_lora；adapter_config SHA-256=c926...170，权重 SHA-256=4660...261；训练时未固定远端 revision。",
        "output": "身份核对：配置中的基础模型名称与 registry 记录一致；adapter 路径和两个核心哈希也有冻结记录。\n验证步骤：重新计算 adapter_config 与权重哈希，读取 adapter_config 的 base_model_name_or_path，再执行一次无缺失键的受控加载。\n边界：名称与哈希匹配能确认本地 adapter 身份，但训练配置未固定远端 revision；registry 中的本地缓存快照也不能反向证明训练时解析的远端提交。",
        "source_type": "existing_local_project_evidence", "source_reference": "reports/v2_1/baseline_registry.json; configs/qwen25_05b_lora_infer.yaml",
        "quality_notes": "哈希在输入中缩写展示，完整值以 registry 为准。",
    },
    {
        "sample_id": "BPV2-028", "domain": "LoRA/SFT", "task_type": "证据边界",
        "instruction": "只有训练结果而没有验证损失时，可以得出什么结论？按事实、推断、未知、补证回答。",
        "input": "epoch=2.0\ntrain_loss=3.460006362862057\ntrain_runtime=87.7164\neval_loss=null\nbest_model_checkpoint=null\nvalidation_performed=false",
        "output": "事实：该次运行完成 2 个 epoch，并记录了 train_loss 和运行时间；没有 eval_loss，也没有最佳 checkpoint。\n推断：产物可支持“训练流程完成并记录了训练目标”，不能据此选择最佳 epoch。\n未知：未知泛化表现、是否过拟合以及相对基础模型是否改善。\n补证：使用与训练按场景族隔离的 validation，在固定生成配置下记录 checkpoint 级结果；最终效果仍由独立 Holdout 评估。",
        "source_type": "existing_local_project_evidence", "source_reference": "reports/baseline_v1/train_results.json; reports/v2_1/baseline_registry.json",
        "quality_notes": "不把 train loss 解释为效果提升。",
    },
    {
        "sample_id": "BPV2-029", "domain": "LoRA/SFT", "task_type": "配置诊断",
        "instruction": "现有日志能否确认 trainable params 比例正常？给出诊断与补证步骤。",
        "input": "trainer_log 记录 step、total_steps、loss、lr、epoch 和耗时；例如 step=5 时 loss=3.8594、lr=0.0001889。日志中没有 trainable_params、all_params 或比例字段。",
        "output": "结论：不能。现有日志能证明若干训练步的 loss 和学习率被记录，但没有可训练参数数量。\n补证步骤：在模型注入 LoRA 后记录 trainable_params、all_params 和比例；同时列出实际命中的 q/k/v/o 目标模块，并与 adapter_config 和 YAML 对照。若比例异常，再检查目标模块匹配和是否误解冻基础参数。\n边界：训练能运行或 loss 变化都不能替代参数计数证据。",
        "source_type": "existing_local_project_evidence", "source_reference": "reports/baseline_v1/trainer_log.jsonl; configs/qwen25_05b_lora_sft.yaml",
        "quality_notes": "利用日志缺失项建立证据边界，不虚构参数比例。",
    },
    {
        "sample_id": "BPV2-030", "domain": "LoRA/SFT", "task_type": "结构化输出",
        "instruction": "将 Adapter 核心产物核对结果输出为可解析 JSON。",
        "input": "adapter_name=baseline_adapter_v1\nweights_path=outputs/qwen25_05b_lora/adapter_model.safetensors\nweights_size=4350392\nweights_sha256=466056998603a6da5c4a7d0aa8209ad3ddd1c1ca3c4e6ee32e41cd889bf60261\nconfig_sha256=c926041a4e5dab6669b9bd69d2546622912cc5d1a1ce105b4613c0e50801e170",
        "output": "{\"adapter_name\":\"baseline_adapter_v1\",\"weights\":{\"path\":\"outputs/qwen25_05b_lora/adapter_model.safetensors\",\"size_bytes\":4350392,\"sha256\":\"466056998603a6da5c4a7d0aa8209ad3ddd1c1ca3c4e6ee32e41cd889bf60261\"},\"adapter_config\":{\"sha256\":\"c926041a4e5dab6669b9bd69d2546622912cc5d1a1ce105b4613c0e50801e170\"},\"verification_status\":\"registry_values_only\",\"next_step\":\"recompute both hashes before use\"}",
        "source_type": "existing_local_project_evidence", "source_reference": "reports/v2_1/baseline_registry.json",
        "quality_notes": "明确输入是 registry 值，不谎称本题内已重新计算。",
    },
    {
        "sample_id": "BPV2-039", "domain": "Python/Git/环境", "task_type": "证据边界",
        "instruction": "库升级后出现参数不兼容，下面代码能证明什么？按事实、推断、未知、补证回答。",
        "input": "from inspect import signature\nfrom trl import SFTTrainer\nprint(signature(SFTTrainer.__init__))\n# 尚未提供实际打印结果、依赖版本和 traceback",
        "output": "事实：代码会查询当前解释器中 SFTTrainer.__init__ 的运行时签名。\n推断：把实际签名与报错参数对照，是定位版本差异的可靠第一步。\n未知：没有打印结果、包版本和 traceback，无法判断究竟哪个参数变化，也不能给出确定替代参数。\n补证：记录 sys.executable、trl/transformers 版本、完整异常和签名输出，再做一次最小初始化测试；只修正确认不兼容的字段。",
        "source_type": "existing_local_project_evidence", "source_reference": "docs/v2_baseline_audit.md",
        "quality_notes": "代码是最小只读检查，不虚构升级后的真实签名。",
    },
    {
        "sample_id": "BPV2-040", "domain": "Python/Git/环境", "task_type": "结构化输出",
        "instruction": "把环境证据整理为可复现摘要 JSON，不添加未检测到的 GPU 信息。",
        "input": "Windows 10 / AMD64；Python 3.11.9；git 2.54.0.windows.1；torch 2.12.0+cpu；CUDA unavailable；transformers 5.6.0；peft 0.18.1；datasets 4.0.0；tokenizers 0.22.2。",
        "output": "{\"os\":{\"system\":\"Windows\",\"release\":\"10\",\"machine\":\"AMD64\"},\"python\":\"3.11.9\",\"git\":\"2.54.0.windows.1\",\"torch\":{\"version\":\"2.12.0+cpu\",\"cuda_available\":false},\"packages\":{\"transformers\":\"5.6.0\",\"peft\":\"0.18.1\",\"datasets\":\"4.0.0\",\"tokenizers\":\"0.22.2\"},\"evidence_boundary\":\"snapshot describes one interpreter and does not prove hardware has no GPU\"}",
        "source_type": "existing_local_project_evidence", "source_reference": "reports/baseline_v1/environment.json",
        "quality_notes": "仅整理快照已有字段。",
    },
    {
        "sample_id": "BPV2-048", "domain": "通用工程", "task_type": "结构化输出",
        "instruction": "根据冻结登记输出资产核对表，并区分登记值与本次重算结果。",
        "input": "registry_status=locked_before_v2_1_training_data_generation\nv1_training_sha256=b8101b...cd5d\nv3_sha256=dc6ff0...6435\nbaseline_adapter_sha256=466056...0261\n本输入未包含本次 Get-FileHash 输出。",
        "output": "| 资产 | 登记状态 | 本次重算状态 | 结论 |\n|---|---|---|---|\n| V1 训练集 | 有冻结 SHA-256 | 未提供 | 不能确认当前是否不变 |\n| Holdout V3 | 有冻结 SHA-256 | 未提供 | 不能确认当前是否不变 |\n| baseline adapter | 有冻结 SHA-256 | 未提供 | 不能确认当前是否不变 |\n\n下一步应对每个登记路径重新计算完整 SHA-256 并逐字节比较。登记表存在不等于本次已经完成核验。",
        "source_type": "existing_local_project_evidence", "source_reference": "reports/v2_1/evaluation_hash_registry.json",
        "quality_notes": "不把 registry 值冒充本次命令结果。",
    },
    {
        "sample_id": "BPV2-049", "domain": "通用工程", "task_type": "多步骤决策",
        "instruction": "工作区处于下面状态时，是否应立即切换或创建实验分支？给出步骤和停止条件。",
        "input": "branch=exp/data-quality-v2\nstatus:\n?? docs/DATASET_CARD.md\n?? reports/data_quality_v2/",
        "output": "1. 先停止分支切换：存在未跟踪文件，当前改动尚未被版本控制保护。\n2. 确认这些文件是否属于当前实验，并检查是否含敏感或临时产物。\n3. 通过用户授权的保存方式保护改动；本题不自动执行 add、commit、stash 或删除。\n4. 重新运行 git status --short，只有在状态满足项目约定且目标基线已确认后才继续分支操作。停止条件是文件归属不明、存在敏感内容或任何保存动作尚未获授权。",
        "source_type": "existing_local_project_evidence", "source_reference": "command:git status --short --branch",
        "quality_notes": "输入是当前工作区的脱敏摘录，不执行 Git 写操作。",
    },
    {
        "sample_id": "BPV2-055", "domain": "通用工程", "task_type": "结构化输出",
        "instruction": "信息不足时，请输出最低补证清单，不要猜测根因。",
        "input": "现象：脚本偶发失败。\n已知：只提供了一张最终错误截图。\n缺失：命令、完整 traceback、输入、版本、复现率和最近变更。",
        "output": "{\"current_conclusion\":\"证据不足，无法唯一定位根因\",\"minimum_evidence\":[\"可复制的启动命令与工作目录\",\"从第一处异常开始的完整 traceback\",\"脱敏后的最小输入和关键配置\",\"Python 与核心依赖版本\",\"复现次数、成功次数与时间窗口\",\"最近一次相关变更\"],\"safe_next_step\":\"固定环境后用最小输入复现一次并保存原始输出\",\"do_not_claim\":[\"尚未执行修复\",\"尚未确认根因\",\"一次不复现不代表问题消失\"]}",
        "source_type": "stable_general_knowledge", "source_reference": "stable_general_knowledge:no_project_specific_claim",
        "quality_notes": "通用证据清单，不包含项目特定事实。",
    },
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def norm(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower(), flags=re.UNICODE)


def extract_prompts(value: object) -> list[str]:
    prompts: list[str] = []
    if isinstance(value, dict):
        if isinstance(value.get("instruction"), str):
            prompts.append(norm(value["instruction"] + " " + str(value.get("input", ""))))
        for child in value.values():
            prompts.extend(extract_prompts(child))
    elif isinstance(value, list):
        for child in value:
            prompts.extend(extract_prompts(child))
    return [item for item in prompts if item]


def rewrite_output(index: int, original: str) -> str:
    if index in REPLACEMENTS:
        return REPLACEMENTS[index]
    addition = ADDITIONS.get(index)
    if not addition:
        raise KeyError(f"Missing controlled rewrite for TRAIN-{index:04d}")
    return original.rstrip("。") + "。" + addition


def assign_families(rows: list[dict[str, object]]) -> None:
    original_positions = [i for i, row in enumerate(rows) if row["transformation_type"] != "new_blueprint"]
    parent = {i: i for i in original_positions}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for pos, a in enumerate(original_positions):
        for b in original_positions[pos + 1 :]:
            if rows[a]["domain"] != rows[b]["domain"]:
                continue
            ia, ib = norm(str(rows[a]["instruction"])), norm(str(rows[b]["instruction"]))
            if ia and ib and SequenceMatcher(None, ia, ib).ratio() >= 0.80:
                union(a, b)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in original_positions:
        groups[find(i)].append(i)
    for members in groups.values():
        ids = sorted(str(rows[i]["sample_id"]) for i in members)
        digest = hashlib.sha1("|".join(ids).encode("utf-8")).hexdigest()[:10]
        family = f"FAM-{digest}"
        for i in members:
            rows[i]["scenario_family_id"] = family
    for row in rows:
        if row["transformation_type"] == "new_blueprint":
            row["scenario_family_id"] = f"FAM-{row['sample_id']}"


def validate_candidate(rows: list[dict[str, object]]) -> dict[str, object]:
    required = {
        "sample_id", "instruction", "input", "output", "domain", "task_type",
        "scenario_family_id", "source_type", "source_reference",
        "transformation_type", "original_sample_id", "quality_notes",
    }
    schema_errors = [row.get("sample_id", "<missing>") for row in rows if set(row) != required]
    ids = [str(row["sample_id"]) for row in rows]
    duplicate_ids = sorted(k for k, v in Counter(ids).items() if v > 1)
    empty_instruction = [row["sample_id"] for row in rows if not str(row["instruction"]).strip()]
    empty_output = [row["sample_id"] for row in rows if not str(row["output"]).strip()]
    empty_family = [row["sample_id"] for row in rows if not str(row["scenario_family_id"]).strip()]

    exact_map: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        key = norm(str(row["instruction"])) + "|" + norm(str(row["input"])) + "|" + norm(str(row["output"]))
        exact_map[key].append(str(row["sample_id"]))
    exact_duplicates = [members for members in exact_map.values() if len(members) > 1]

    near_duplicates: list[dict[str, object]] = []
    high_risk_near_duplicates: list[dict[str, object]] = []
    for i, left in enumerate(rows):
        li = norm(str(left["instruction"]))
        for right in rows[i + 1 :]:
            if left["domain"] != right["domain"]:
                continue
            ri = norm(str(right["instruction"]))
            score = SequenceMatcher(None, li, ri).ratio()
            if score >= 0.88:
                output_score = SequenceMatcher(None, norm(str(left["output"])), norm(str(right["output"]))).ratio()
                finding = {
                    "left": left["sample_id"], "right": right["sample_id"],
                    "instruction_similarity": round(score, 4), "output_similarity": round(output_score, 4),
                    "same_family": left["scenario_family_id"] == right["scenario_family_id"],
                }
                near_duplicates.append(finding)
                if score >= 0.97 and output_score >= 0.92:
                    high_risk_near_duplicates.append(finding)

    short_outputs = [row["sample_id"] for row in rows if len(str(row["output"]).strip()) < 45]
    extreme_outputs = [row["sample_id"] for row in rows if len(str(row["output"])) > 1800]
    input_nonempty = sum(bool(str(row["input"]).strip()) for row in rows)
    starts = Counter(str(row["output"]).strip()[:12] for row in rows)
    ends = Counter(str(row["output"]).strip()[-12:] for row in rows)
    repeated_starts = {k: v for k, v in starts.items() if k and v >= 5}
    repeated_ends = {k: v for k, v in ends.items() if k and v >= 5}
    dangerous_re = re.compile(r"rm\s+-rf|git\s+reset\s+--hard|format\s+[a-z]:|Remove-Item\s+.*-Recurse", re.I)
    absolute_re = re.compile(r"一定解决|保证(?:能够|可以|会)|必然(?:成功|通过|改善)|百分之百")
    dangerous = [row["sample_id"] for row in rows if dangerous_re.search(str(row["output"]))]
    absolute = [row["sample_id"] for row in rows if absolute_re.search(str(row["output"]))]

    candidate_prompts = [(str(row["sample_id"]), norm(str(row["instruction"]) + " " + str(row["input"]))) for row in rows]
    v3 = json.loads((ROOT / "data/evaluation/engineering_eval_holdout_v3.json").read_text(encoding="utf-8"))
    v3_prompts = extract_prompts(v3)
    v3_leakage: list[dict[str, object]] = []
    for sample_id, prompt in candidate_prompts:
        for holdout_prompt in v3_prompts:
            score = SequenceMatcher(None, prompt, holdout_prompt).ratio()
            if score >= 0.97:
                v3_leakage.append({"sample_id": sample_id, "similarity": round(score, 4)})
                break

    v2_prompts: set[str] = set()
    for rel in ("data/evaluation/engineering_eval_coverage_v2.json", "data/evaluation/engineering_eval_holdout_v2.json"):
        v2_prompts.update(extract_prompts(json.loads((ROOT / rel).read_text(encoding="utf-8"))))
    v2_direct_copies = [sample_id for sample_id, prompt in candidate_prompts if prompt in v2_prompts]

    blockers = {
        "schema_errors": schema_errors,
        "duplicate_ids": duplicate_ids,
        "exact_duplicates": exact_duplicates,
        "empty_instruction": empty_instruction,
        "empty_output": empty_output,
        "empty_family": empty_family,
        "high_risk_near_duplicates": high_risk_near_duplicates,
        "dangerous_commands": dangerous,
        "absolute_promises": absolute,
        "holdout_v3_high_similarity": v3_leakage,
        "v2_evaluation_direct_copies": v2_direct_copies,
    }
    return {
        "status": "pass" if not any(blockers.values()) else "fail",
        "candidate_count": len(rows),
        "checks": blockers,
        "warnings": {
            "near_duplicates_threshold_0_88": near_duplicates,
            "short_outputs_under_45_chars": short_outputs,
            "extreme_outputs_over_1800_chars": extreme_outputs,
            "repeated_output_starts_count_ge_5": repeated_starts,
            "repeated_output_ends_count_ge_5": repeated_ends,
        },
        "statistics": {
            "input_nonempty_count": input_nonempty,
            "input_nonempty_ratio": round(input_nonempty / len(rows), 6),
            "domain_distribution": dict(sorted(Counter(str(r["domain"]) for r in rows).items())),
            "task_type_distribution": dict(sorted(Counter(str(r["task_type"]) for r in rows).items())),
            "transformation_distribution": dict(sorted(Counter(str(r["transformation_type"]) for r in rows).items())),
            "scenario_family_count": len({str(r["scenario_family_id"]) for r in rows}),
        },
        "thresholds": {
            "near_duplicate_instruction_similarity": 0.88,
            "high_risk_near_duplicate": "instruction>=0.97 and output>=0.92",
            "holdout_v3_high_similarity": 0.97,
            "v2_evaluation_direct_copy": "normalized instruction+input exact match",
        },
    }


def split_by_family(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[str(row["scenario_family_id"])].append(row)
    by_domain: dict[str, list[tuple[str, list[dict[str, object]]]]] = defaultdict(list)
    for family, members in groups.items():
        domains = {str(item["domain"]) for item in members}
        if len(domains) != 1:
            raise ValueError(f"Cross-domain family: {family}")
        by_domain[next(iter(domains))].append((family, members))

    preferred_ids = {"BPV2-007", "BPV2-009", "BPV2-018", "BPV2-019", "BPV2-023", "BPV2-040", "BPV2-049"}
    validation_families: set[str] = set()
    rng = random.Random(SEED)
    for domain in sorted(by_domain):
        domain_rows = [row for _, members in by_domain[domain] for row in members]
        target = max(1, round(len(domain_rows) * 0.10))
        families = sorted(by_domain[domain], key=lambda item: item[0])
        rng.shuffle(families)
        preferred = [item for item in families if any(str(r["sample_id"]) in preferred_ids for r in item[1])]
        selected = list(preferred)
        count = sum(len(members) for _, members in selected)
        for item in families:
            if item in selected:
                continue
            if count >= target:
                break
            selected.append(item)
            count += len(item[1])
        validation_families.update(family for family, _ in selected)

    train = [row for row in rows if str(row["scenario_family_id"]) not in validation_families]
    validation = [row for row in rows if str(row["scenario_family_id"]) in validation_families]
    return sorted(train, key=lambda r: str(r["sample_id"])), sorted(validation, key=lambda r: str(r["sample_id"]))


def main() -> None:
    for rel, expected in EXPECTED_HASHES.items():
        actual = sha256(ROOT / rel)
        if actual != expected:
            raise RuntimeError(f"Frozen hash changed: {rel}: {actual}")

    original = json.loads((ROOT / "data/engineering_train.json").read_text(encoding="utf-8"))
    with (ROOT / "reports/data_quality_v2/engineering_train_review_v2.csv").open(encoding="utf-8-sig", newline="") as handle:
        review = {int(row["source_index"]): row for row in csv.DictReader(handle)}
    with (ROOT / "reports/data_quality_v2/blueprint_scope_v2.csv").open(encoding="utf-8-sig", newline="") as handle:
        blueprint_scope = list(csv.DictReader(handle))
    ready_from_scope = {r["blueprint_id"] for r in blueprint_scope if r["final_scope_status"] == "ready_now"}
    if ready_from_scope != READY_BLUEPRINTS:
        raise RuntimeError("ready_now Blueprint scope changed")

    rewrite_ids = (ORIGINAL_REWRITE | KEEP_REWRITE | RESCUED_DROP) - HIGH_RISK_EXCLUDED
    candidate: list[dict[str, object]] = []
    change_rows: list[dict[str, object]] = []
    for index, item in enumerate(original, 1):
        sample_id = f"TRAIN-{index:04d}"
        original_decision = review[index]["original_decision"]
        included = index not in CONFIRMED_DROP and index not in HIGH_RISK_EXCLUDED
        if not included:
            final_decision = "DROP" if index in CONFIRMED_DROP else "EXCLUDE_EVIDENCE"
            change_rows.append({
                "original_sample_id": sample_id, "source_index": index, "blueprint_id": "",
                "original_decision": original_decision, "final_decision": final_decision,
                "transformation_type": "", "changed_fields": "",
                "change_reason": "confirmed_drop" if index in CONFIRMED_DROP else "high_technical_risk_without_explicit_local_evidence",
                "included_in_v2": "false", "final_sample_id": "",
            })
            continue

        domain, task_type = review[index]["domain"], review[index]["task_type"]
        output = item["output"]
        source_type = "legacy_unverified"
        source_reference = f"data/engineering_train.json#{sample_id}"
        quality_notes = "V1 正文保持不变；沿用 legacy_unverified provenance。"
        changed_fields = "metadata_only"
        if index in RELABEL:
            domain, task_type = RELABEL_OVERRIDES[index]
            transformation = "metadata_relabel"
            final_decision = "RELABEL"
            changed_fields = "domain;task_type;scenario_family_id"
            quality_notes = "仅修正元数据；instruction、input、output 与 V1 完全一致。"
        elif index in rewrite_ids:
            transformation = "rewritten"
            final_decision = "REWRITE"
            output = rewrite_output(index, item["output"])
            source_type = "stable_general_knowledge"
            source_reference = "stable_general_knowledge:no_project_specific_claim"
            quality_notes = "按审计问题做一次最小必要修订，补验证步骤与证据边界。"
            changed_fields = "output;metadata"
            if index == 152:
                source_type = "existing_local_project_evidence"
                source_reference = "configs/qwen25_05b_lora_infer.yaml; reports/v2_1/baseline_registry.json; scripts/run_model_inference.py"
                quality_notes = "高技术风险项；仅依据本仓库已存在的配置、registry 与推理入口修订，不声称效果提升。"
            elif index == 178:
                source_type = "existing_local_project_evidence"
                source_reference = "docs/v2_baseline_audit.md; .gitignore"
                quality_notes = "高技术风险项；依据仓库曾跟踪权重的审计事实修订，不给出未经授权的历史改写命令。"
        else:
            transformation = "legacy_keep"
            final_decision = "KEEP"

        row = {
            "sample_id": sample_id, "instruction": item["instruction"], "input": item.get("input", ""),
            "output": output, "domain": domain, "task_type": task_type, "scenario_family_id": "",
            "source_type": source_type, "source_reference": source_reference,
            "transformation_type": transformation, "original_sample_id": sample_id,
            "quality_notes": quality_notes,
        }
        candidate.append(row)
        change_rows.append({
            "original_sample_id": sample_id, "source_index": index, "blueprint_id": "",
            "original_decision": original_decision, "final_decision": final_decision,
            "transformation_type": transformation, "changed_fields": changed_fields,
            "change_reason": "controlled_classification_repair", "included_in_v2": "true",
            "final_sample_id": sample_id,
        })

    for blueprint in BLUEPRINT_DATA:
        row = dict(blueprint)
        row.update({
            "scenario_family_id": "", "transformation_type": "new_blueprint",
            "original_sample_id": "",
        })
        candidate.append(row)
        change_rows.append({
            "original_sample_id": "", "source_index": "", "blueprint_id": row["sample_id"],
            "original_decision": "READY_BLUEPRINT", "final_decision": "INCLUDE",
            "transformation_type": "new_blueprint",
            "changed_fields": "instruction;input;output;metadata",
            "change_reason": "ready_now_with_registered_evidence", "included_in_v2": "true",
            "final_sample_id": row["sample_id"],
        })

    if len(BLUEPRINT_DATA) != 16 or {r["sample_id"] for r in BLUEPRINT_DATA} != READY_BLUEPRINTS:
        raise RuntimeError("Blueprint construction set mismatch")
    assign_families(candidate)
    candidate = sorted(candidate, key=lambda r: str(r["sample_id"]))

    candidate_path = ROOT / "data/v2_1/engineering_train_v2_candidate.json"
    write_json(candidate_path, candidate)
    validation_report = validate_candidate(candidate)
    write_json(ROOT / "reports/data_quality_v2/final_candidate_validation.json", validation_report)
    if validation_report["status"] != "pass":
        raise RuntimeError("Candidate validation failed; inspect final_candidate_validation.json")

    train, validation = split_by_family(candidate)
    train_path = ROOT / "data/v2_1/engineering_train_v2.json"
    val_path = ROOT / "data/v2_1/engineering_validation_v2.json"
    write_json(train_path, train)
    write_json(val_path, validation)

    train_ids = {r["sample_id"] for r in train}
    val_ids = {r["sample_id"] for r in validation}
    train_families = {r["scenario_family_id"] for r in train}
    val_families = {r["scenario_family_id"] for r in validation}
    family_isolated = not (train_families & val_families)
    if train_ids & val_ids or not family_isolated:
        raise RuntimeError("Split isolation failed")

    high_risk_rows = [
        {"sample_id": "TRAIN-0152", "evidence_status": "explicit_local_evidence", "evidence_path": "configs/qwen25_05b_lora_infer.yaml; reports/v2_1/baseline_registry.json; scripts/run_model_inference.py", "final_action": "REWRITE_AND_RETAIN", "exclusion_reason": ""},
        {"sample_id": "TRAIN-0178", "evidence_status": "explicit_local_evidence", "evidence_path": "docs/v2_baseline_audit.md; .gitignore", "final_action": "REWRITE_AND_RETAIN", "exclusion_reason": ""},
        {"sample_id": "TRAIN-0181", "evidence_status": "insufficient_project_evidence", "evidence_path": "", "final_action": "EXCLUDE", "exclusion_reason": "No real local HuggingFace download failure fixture; generic guesses are insufficient for this high-risk item."},
        {"sample_id": "TRAIN-0183", "evidence_status": "insufficient_project_evidence", "evidence_path": "", "final_action": "EXCLUDE", "exclusion_reason": "No real local rejected-push fixture; generic branching causes are insufficient for this high-risk item."},
    ]
    write_csv(ROOT / "reports/data_quality_v2/high_risk_exclusion_log.csv", list(high_risk_rows[0]), high_risk_rows)
    change_fields = ["original_sample_id", "source_index", "blueprint_id", "original_decision", "final_decision", "transformation_type", "changed_fields", "change_reason", "included_in_v2", "final_sample_id"]
    write_csv(ROOT / "reports/data_quality_v2/data_construction_change_log.csv", change_fields, change_rows)

    final_exclusions: list[dict[str, object]] = []
    for index in sorted(CONFIRMED_DROP):
        final_exclusions.append({"item_type": "training_sample", "item_id": f"TRAIN-{index:04d}", "original_decision": review[index]["original_decision"], "final_status": "DROP", "exclusion_reason": review[index]["reason_summary"]})
    for index in sorted(HIGH_RISK_EXCLUDED):
        final_exclusions.append({"item_type": "training_sample", "item_id": f"TRAIN-{index:04d}", "original_decision": "REWRITE", "final_status": "EXCLUDE_EVIDENCE", "exclusion_reason": "High technical risk without explicit existing local project evidence."})
    for row in blueprint_scope:
        if row["final_scope_status"] == "deferred_for_future_iteration":
            final_exclusions.append({"item_type": "blueprint", "item_id": row["blueprint_id"], "original_decision": row["previous_status"], "final_status": "DEFERRED", "exclusion_reason": row["exclusion_reason"]})
    write_csv(ROOT / "reports/data_quality_v2/final_drop_and_deferred_log.csv", ["item_type", "item_id", "original_decision", "final_status", "exclusion_reason"], final_exclusions)

    checks = validation_report["checks"]
    validation_md = f"""# Data Quality V2 最终候选集确定性校验

- 状态：**{validation_report['status'].upper()}**
- 候选总数：{len(candidate)}
- 完全重复：{len(checks['exact_duplicates'])}
- 高风险近重复：{len(checks['high_risk_near_duplicates'])}
- 空 instruction / output：{len(checks['empty_instruction'])} / {len(checks['empty_output'])}
- 危险命令 / 绝对化承诺：{len(checks['dangerous_commands'])} / {len(checks['absolute_promises'])}
- Holdout V3 高相似命中：{len(checks['holdout_v3_high_similarity'])}
- V2 历史评测直接复制：{len(checks['v2_evaluation_direct_copies'])}
- 非空 input：{validation_report['statistics']['input_nonempty_count']}（{validation_report['statistics']['input_nonempty_ratio']:.2%}）
- scenario family：{validation_report['statistics']['scenario_family_count']}

近重复阈值、短答案与模板统计属于确定性警告项；阻断项均为零才允许冻结 split。完整明细见同目录 JSON。
"""
    (ROOT / "reports/data_quality_v2/final_candidate_validation.md").write_text(validation_md, encoding="utf-8")

    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    transform_counts = Counter(str(r["transformation_type"]) for r in candidate)
    domain_counts = Counter(str(r["domain"]) for r in candidate)
    task_counts = Counter(str(r["task_type"]) for r in candidate)
    input_nonempty = validation_report["statistics"]["input_nonempty_count"]
    manifest = {
        "schema_version": "data_quality_v2_final_1",
        "source": {"path": "data/engineering_train.json", "sample_count": len(original), "sha256": sha256(ROOT / "data/engineering_train.json")},
        "candidate": {"path": "data/v2_1/engineering_train_v2_candidate.json", "sample_count": len(candidate), "sha256": sha256(candidate_path)},
        "train": {"path": "data/v2_1/engineering_train_v2.json", "sample_count": len(train), "sha256": sha256(train_path)},
        "validation": {"path": "data/v2_1/engineering_validation_v2.json", "sample_count": len(validation), "sha256": sha256(val_path)},
        "decision_counts": {
            "KEEP": transform_counts["legacy_keep"], "REWRITE": transform_counts["rewritten"],
            "RELABEL": transform_counts["metadata_relabel"], "DROP": len(CONFIRMED_DROP | HIGH_RISK_EXCLUDED),
            "new_blueprint": transform_counts["new_blueprint"], "deferred_blueprint": 39,
        },
        "transformation_counts": dict(sorted(transform_counts.items())),
        "domain_distribution": dict(sorted(domain_counts.items())),
        "task_type_distribution": dict(sorted(task_counts.items())),
        "input_nonempty_count": input_nonempty,
        "input_nonempty_ratio": round(input_nonempty / len(candidate), 6),
        "scenario_family_count": len({r["scenario_family_id"] for r in candidate}),
        "split_random_seed": SEED,
        "split_policy": "scenario-family grouped; deterministic seed; domain coverage with preferred major task fixtures",
        "family_isolation_check": {"passed": family_isolated, "overlap": sorted(train_families & val_families)},
        "holdout_v3_leakage_check": {"passed": not checks["holdout_v3_high_similarity"], "high_similarity_count": len(checks["holdout_v3_high_similarity"]), "threshold": 0.97},
        "v2_evaluation_direct_copy_check": {"passed": not checks["v2_evaluation_direct_copies"], "count": len(checks["v2_evaluation_direct_copies"])},
        "frozen_asset_hashes": {rel: sha256(ROOT / rel) for rel in EXPECTED_HASHES},
        "path_sanitization": {
            "record": "reports/data_quality_v2/path_sanitization_manifest.json",
            "scope": "provenance paths only",
            "instruction_input_output_changed": False,
            "sample_id_or_split_changed": False,
            "prior_hashes_preserved_in_record": True,
        },
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_branch": branch,
    }
    write_json(ROOT / "reports/data_quality_v2/data_v2_manifest.json", manifest)

    dataset_info_path = ROOT / "data/dataset_info.json"
    dataset_info = json.loads(dataset_info_path.read_text(encoding="utf-8"))
    original_v1 = json.loads(json.dumps(dataset_info.get("engineering_train"), ensure_ascii=False))
    columns = {"prompt": "instruction", "query": "input", "response": "output"}
    dataset_info["engineering_train_v2"] = {"file_name": "v2_1/engineering_train_v2.json", "columns": columns}
    dataset_info["engineering_validation_v2"] = {"file_name": "v2_1/engineering_validation_v2.json", "columns": columns}
    if dataset_info.get("engineering_train") != original_v1:
        raise RuntimeError("V1 dataset_info entry changed")
    write_json(dataset_info_path, dataset_info)

    report = f"""# Data Quality V2 最终数据集报告

## 最终结论

候选集共 {len(candidate)} 条，按 scenario family 冻结为 train {len(train)} 条、内部 validation {len(validation)} 条。family 交集为 0；Holdout V3 继续完全独立，不参与 checkpoint 选择。

## 为什么没有使用全部 315 条

315 是早期结构目标，不是质量配额。本轮只接纳 16 条已有明确依据的 ready_now Blueprint，39 条因 fixture 或一手依据不足延期；同时保留 22 条确认 DROP，并排除 2 条没有真实项目证据的高技术风险样本。没有为达到数量目标复制、同义改写或放行 blocked Blueprint。

## 原 285 条处理

- legacy_keep：{transform_counts['legacy_keep']} 条，instruction/input/output 正文不变。
- metadata_relabel：{transform_counts['metadata_relabel']} 条，只修正标签与 family。
- rewritten：{transform_counts['rewritten']} 条，包含原 40 条中的 38 条、KEEP 回扫的 35 条和 3 条疑似 DROP；只做一次主题内最小修订。
- 最终排除：{len(CONFIRMED_DROP | HIGH_RISK_EXCLUDED)} 条，其中确认 DROP 22 条，高风险证据不足 2 条。

## Blueprint 选择

仅构造 scope 中标记 ready_now 的 16 条：RAG 3、Agent/LangGraph 1、LoRA/SFT 7、Python/Git/环境 2、通用工程 3、802.11b 0。项目事实来自已登记本地文档、配置、代码或结果；BPV2-055 只使用稳定通用知识。39 条 deferred_for_future_iteration 本轮完全排除，原因保存在 final_drop_and_deferred_log.csv。

## 数据规模与划分

- candidate：{len(candidate)}
- train：{len(train)}
- validation：{len(validation)}
- scenario family：{len({r['scenario_family_id'] for r in candidate})}
- family 隔离：通过
- 非空 input：{input_nonempty}/{len(candidate)}（{input_nonempty/len(candidate):.2%}）

validation 约占 10%，按 family 整组划分并尽量覆盖六领域和日志、配置、证据边界、结构化输出等任务。validation 只用于训练过程观察；最终结论仍由冻结 Holdout V3 给出。

## 相比 V1 的变化

V2 为每条样本增加稳定 ID、领域、任务类型、scenario family、变换类型和简要来源边界；修复过短、缺少验证、绝对化与证据不足问题；新增 16 条真实 fixture 驱动的配置、日志、命令输出和结构化任务。确定性检查中完全重复、高风险近重复、危险命令、绝对化承诺、V3 高相似命中和 V2 历史评测直接复制均为 0。

## 局限

旧 KEEP 仍是 legacy_unverified，不为 285 条补造逐条 provenance；非空 input 比例仍较低；部分领域尤其 802.11b 没有满足 ready_now 的新增真实 fixture。相似度检查是字符级启发式，不能替代未来独立人工抽查。训练过程 validation 也不能替代 Holdout V3。

## 下一步训练入口

LLaMA-Factory 数据登记已新增 `engineering_train_v2` 与 `engineering_validation_v2`。下一阶段如获授权，应在新配置中分别引用两者，先核对 manifest 哈希，再启动训练；本轮未训练、未推理，也未修改任何冻结评测资产。
"""
    (ROOT / "docs/data_quality_v2_final_dataset_report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
