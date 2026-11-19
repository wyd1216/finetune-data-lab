# 来源参考存在性与条件定位：评估能力与视觉基线

日期：2026-11-04。本轮新增 **schema 7 来源相对存在性／条件定位评估能力**，已完成冻结 GRAZ 参考的 **11 次真实 Codex 调用**。校准 3 例、保留材料 8 例均按原协议完成；本轮没有根据校准分数改图、改提示或修改实现。评估工程闭环通过，不代表临床表现通过。

本轮不新增训练样本，不重新标注现有 100 条混合训练数据，也不以外部评估结果证明 BTXRD 原标签的医学正确性。全部参考均为来源阳性，不能测量临床特异度、阴性预测能力或训练收益；没有启动训练。

## 为什么需要单独评估

已有 [100 条来源参考混合训练包](BONE_SOURCE_DETECTION_SCALE100.md)验证了原标签、坐标、标准交付和真实训练预处理，但这些结果没有回答模型能否识别任务目标、何时定位或何时弃答。新评估沿用与训练任务兼容的三状态答案，把模型输出与原始来源参考比较；工程管线、模型表现和参考医学可靠性分别报告。

这不是对同一个旧成绩换格式。旧 GRAZ 定位任务要求坐标数组，新任务允许 localized／no_target／abstain；需使用独立契约、执行记录和缓存身份，不能把旧输出重新解释为新的视觉基线。既有图像、原 polygon、来源患者及校准／保留划分保持不变，不根据新答案更换材料或提示。

GRAZ 的 bonelesion 是本次来源定义的儿童腕部目标，普通骨折本身不自动成为该类目标。它与 BTXRD 成人长骨等图像的覆盖范围不同；本轮只建立该来源下的相对存在性和条件定位基线，不把跨来源几何一致性扩展为骨肿瘤诊断准确率。

## 冻结材料与角色

父参考为[便携 GRAZ 定位包](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/benchmarks/graz-localization-reference-v1/)。新只读适配器 `graz-source-detection-benchmark-1` 调用旧完整复验路径，重新核对原始 archive／CSV／对象、PNG16 和显示图，不新生成图像或修改原标注。

| 角色 | 原固定患者／参考行 | 本任务可评估参考 | 处理原则 |
| --- | --- | --- | --- |
| calibration | 4 | 3 | 另 1 位原校准患者有多个 bonelesion 对象，继续隔离，不合框、不选一个、不替换患者。 |
| holdout | 8 | 8 | 保留原来源患者和分组，不因模型结果变更。 |
| 合计 | 12 | 11 | 全部可评估参考为 present；absent=0、unresolved=0。 |

适配器保留父参考的显示图、源患者 ID、study number、来源 ID、尺寸、原图身份、连续原框及归一化框；新参考映射回原参考 ID，并绑定母包 manifest SHA256。来源患者 ID 只在原来源范围内有效，不能当作跨来源患者身份。

参考框仍由单个原 polygon 顶点 extrema 派生，无栅格化、`+1` 或合框；最小边 floor、最大边 ceil，归一化至 0–1000。原始图像坐标与显示尺寸保持一致。原 polygon、参考框、来源标签和患者字段只供旁路审计与评分，不向模型提供。

旧 calibration 的 3 条已用于开发，不能再称盲测。本轮已首次对旧 holdout 的 8 条执行这个新答案协议；宿主代理的上下文未逐项审计，不称严格盲测，也不称独立医学验证。现在这 8 条也已用于本新方法，后续不能再声称它们对整个方法开发过程未曝光；原划分不因此改写。没有任务匹配阴性参考，缺失标注或隔离材料不能补成 absent／unresolved 真值。

## 模型输入、输出与状态区分

每例模型只接收未叠加参考标记的原固定显示图和全样本相同的任务定义／问题。不得包含逐例参考 ID、来源／患者信息、source_evidence、reference_only、polygon 或任何参考坐标。旧目标定义沿用；新答案协议单独固定，不根据结果改写提示。

执行目录位于项目 `runs/` 下时，Codex 可能自动继承包含参考组成信息的项目 `AGENTS.md`。本轮因此增加评估专用 `DetectionCodexRunner`，使用 `--strict-config -c project_doc_max_bytes=0`，并忽略用户配置；`project_doc_max_bytes=0` 将项目说明的读取上限设为 0，作为禁读自动项目说明的控制。配置含义见 [Codex 配置参考](https://learn.chatgpt.com/docs/config-file/config-reference)与 [AGENTS.md 说明](https://learn.chatgpt.com/docs/agent-configuration/agents-md)。旧推理后端和历史缓存语义保持不变。

新运行持久保存 `command_evidence.jsonl`，记录构造的 argv、调用角色与图像 SHA256，供复验配置和图像绑定。这是配置及命令证据，不能证明所有宿主上下文已经逐项审计，也不使本次评估成为严格盲测。原图、标签及评分证据仍需沿上述输入隔离规则处理。

| 模型原始答案 | 含义与解析 |
| --- | --- |
| `{"state":"localized","bbox":[xmin,ymin,xmax,ymax]}` | 判断存在且能定位，框必须为 4 个 0–1000 整数，非退化。 |
| `{"state":"no_target"}` | 判断影像中不存在本任务定义的目标；不能用它表达未知或无法判断。 |
| `{"state":"abstain"}` | 无法可靠判断或定位，作为弃答单列；不能算正确阴性。 |

模型服务外层 `{"answer":"模型原始回答"}` 中的 `answer:str` 只是传输容器，不是额外医学标签。保留原始字符串，再按三状态协议解析；合法 JSON 空白和键顺序可不同，重复键、额外字段、null／空框、布尔／浮点坐标及旧数组不变成有效新答案。no_target／abstain 均不能附带 bbox，即使为 null。

invalid、empty、error、missing 和 abstain 分开：格式无效、空答案、执行失败、缺测和模型主动弃答是不同事实。结构错误不购买修复调用，不自动重试，也不把错误或弃答转成 no_target。保存原响应、缓存、用量和执行事件，以便恢复复核。

## 自动流程、动机和验收

| 步骤 | 动机 | 验收标准 |
| --- | --- | --- |
| 全父包与固定角色复验 | 只读入所选几张可能漏掉来源篡改或被隔离患者的变化。 | 重推 12 位来源患者、4／8 分组、3／8 可用数及唯一多对象隔离；原件及历史包不改写。 |
| 固定新任务协议 | 旧坐标数组和新存在性状态不能混算。 | 独立契约和实现身份绑定母清单、split、参考 ID／患者组、任务定义、模型配置及预算；旧模型成绩不复用。 |
| 输入隔离 | 参考答案进入模型会使结果失去解释意义。 | 模型 payload 只包含固定显示图与统一指令，来源和几何证据只传评分侧；测试覆盖参考字段注入和绑定错误。 |
| 有界真实推理 | 失败、超时或低分不能触发无限消费。 | Codex 登录调用，配置预算如下；重试为 0，未知中断保留记录，不按结果换图或补采。 |
| 严格解析与评分 | 全图大框、弃答或格式失败可能造成虚高条件指标。 | 固定参考分母与有效判定条件指标同时报告；有效框的 IoU、覆盖与面积比单列，不只看图像覆盖率。 |
| 本地恢复 | 派生响应重签或后端降级不能替代真实调用凭据。 | 完成恢复核对协议、原图、派生响应、真实后端缓存、usage／events 和结果绑定；成功恢复不增加调用，不重写已完成工件。 |
| 汇总与披露 | 小样本、来源标签和非严格盲测限制必须可见。 | 按 split 列样本／来源患者数、各状态、固定分母指标、调用／tokens／时延及失败原因；工程验收、来源相对分数和医学结论分开。 |

评分可以发现与声明来源参考不一致的输出，不能证明参考本身具有独立医学真值。全部参考为 present 时，no_target 是来源相对漏检；真正的医学错误仍需要独立参考。没有 absent 分母，特异度不计算，不能把“没有假阳性”写成特异度为 1。

## 预算与停止条件

| 运行 | 配置 | 最大调用 | reported-token 停止阈值 | 结构／执行重试 |
| --- | --- | --- | --- | --- |
| calibration | `configs/graz-detection-calibration.yaml` | 6 | 150,000 | 0 |
| holdout | `configs/graz-detection-holdout.yaml` | 8 | 250,000 | 0 |

模型用量在响应返回后才能完整记账，token 阈值不构成单次调用的硬截断保证。达到或超过阈值后不启动下一次调用，实际用量和可能超出如实报告；不能把配置额度写成已经发生的用量。达到上限、执行失败或尚未调用的材料分别记账，不替换样本凑数。

本轮新影像下载为 0；不启动训练，不增加训练数据。calibration 和 holdout 单独运行、单独记账；先完成校准工程验收，再按本轮已固定协议进行保留材料评估。

## 复现与工件入口

入口为 `benchmark evaluate-detection`，父包为位置参数。以下为本轮固定参数；另行复现实验时须将 `--run-dir` 改为新目录，不能覆盖原运行。

```bash
.venv/bin/python -m finetune_data_lab.cli benchmark evaluate-detection \
  ../datasets/benchmarks/graz-localization-reference-v1 \
  --config configs/graz-detection-calibration.yaml \
  --run-dir runs/graz-detection-calibration-v1 --split calibration
.venv/bin/python -m finetune_data_lab.cli benchmark evaluate-detection \
  ../datasets/benchmarks/graz-localization-reference-v1 \
  --config configs/graz-detection-holdout.yaml \
  --run-dir runs/graz-detection-holdout-v1 --split holdout
```

完成恢复使用同一完整命令，再追加 `--resume`。没有新的 prepare／复制大包步骤；适配器直接复用完整、便携且只读复验的旧父参考。

| 内容 | 本轮位置 |
| --- | --- |
| 冻结父参考 | `../datasets/benchmarks/graz-localization-reference-v1` |
| calibration 执行 | `runs/graz-detection-calibration-v1` |
| holdout 执行 | `runs/graz-detection-holdout-v1` |
| 本轮验收汇总 | `runs/bone-detection-evaluation-review-v1` |

复现须选择新目录，保持配置、split、母清单、任务定义、模型、预算及实现身份一致；完成恢复按原参数显式使用恢复选项。不能通过换 seed、重划角色、调整提示或修改输出后重签，继续使用旧成绩。真实模型调用只在已配置的 Codex 登录后端执行，本地合成夹具只用于工程反例。

## 实际结果与验收状态

预登记协议见[本轮 protocol.json](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-evaluation-review-v1/protocol.json)，SHA256 为 `7d4c99684926cd2428d149bddd6424dc221e1e1818d7881892595e0487a2f269`。两组均已 `complete/live`，使用配置的真实后端；调用结果与真实缓存、usage ledger 及执行事件绑定。holdout 沿用固定提示、代码和原始材料完成，没有根据校准结果做选择。以下指标在两组完成后统一汇总。

本轮完整工程回归为 **2,310 passed，68.33 秒**，161 个实现／测试文件已冻结；23 个既有冻结输入对照未变。该工程结果验证实现与反例，不代表模型医学准确率。校准的 3 条命令证据均记录 `--strict-config`、`project_doc_max_bytes=0` 和忽略用户配置。

| 指标 | calibration | holdout |
| --- | --- | --- |
| 固定可用参考／来源患者 | 3／3 | 8／8 |
| present／absent／unresolved 参考 | 3／0／0 | 8／0／0 |
| 实际完成／未测 | 3／0，complete/live | 8／0，complete/live |
| localized／no_target／abstain | 1／2／0 | 2／2／4 |
| invalid／empty／error／missing | 0／0／0／0 | 0／0／0／0 |
| 判定覆盖率 | 3/3＝100% | 4/8＝50% |
| 定位框覆盖率 | 1/3＝33.33% | 2/8＝25% |
| 全部来源阳性分母的平均 IoU | 0.261234 | 0.196208 |
| IoU≥0.5／≥0.75，均按全部来源阳性分母 | 1/3／1/3 | 2/8／2/8 |
| 仅有效定位框的条件平均 IoU | 0.783702（1 框） | 0.784833（2 框） |
| 调用数／reported tokens／模型请求时延 | 3／64,086／32.34 秒 | 8／170,804／256.41 秒 |
| 完成恢复与真实后端缓存绑定 | 已通过；17 个文件 SHA256／大小／mtime 不变，新增调用／tokens 为 0 | 已通过；27 个文件 SHA256／大小／mtime 不变，新增调用／tokens 为 0 |

完整结果见[统一视觉基线摘要](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-evaluation-review-v1/live-summary.json)、[校准摘要](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-evaluation-review-v1/calibration-summary.json)和[保留材料摘要](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-evaluation-review-v1/holdout-summary.json)。两组各有 2 次 no_target；这是相对来源阳性参考的漏检，不是独立确诊的医学结论。保留材料的 4 次弃答不计正确阴性，也没有“应当弃答”真值可供验证。

只看 2 个有效保留框，条件平均 IoU 约 0.7848；但模型仅为 8 个来源阳性参考中的 2 个输出框，全 8 例分母的平均 IoU 为 0.1962，判定覆盖率也只有 50%。条件指标不能掩盖其余 no_target 和 abstain。阈值只是原参考框的几何描述，不是临床合格线。

总计 **11 次调用、234,890 reported tokens**，其中 input 233,810、output 1,080；模型请求合计时延 **288.746992 秒**，不等于完整流水线墙钟时间。两组均为 `codex-cli 0.166.0`，模型身份记录为 `Codex default (unresolved)`；未解析到底层固定模型版本，不能声称模型版本固定或两组用了不同／独立模型。美元费用为 null，不推算单位生产成本，也不把它解释为零成本。

校准恢复没有新推理调用，既有 17 个文件的字节、大小和修改时间均保持不变；[保留材料完成恢复回执](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-evaluation-review-v1/holdout-resume-verification.json)也确认全部 27 个文件 SHA256、大小和 mtime 不变，进程退出 0，新增调用／tokens 为 0。23 个既有冻结输入和 161 个实现／测试文件对照未变。

[独立真实运行复核](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-evaluation-review-v1/independent-live-review.json)的阻断项为 `[]`。对应[独立审计脚本](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-evaluation-review-v1/independent_live_audit.py)只用标准库，不导入本轮评分器或执行器；从原 polygon 自行重推参考框、从原始 answer 自行解析并计算 IoU，另核对全部 11 次真实缓存、账本、事件和命令标记。该复核支持工程与来源相对指标的正确性，不是对原始医学标签的独立确认。

首次校准启动前自动审批未放行，未发起模型调用。补充公开来源、CC BY 4.0、原作者去标识化及既有 Codex 使用授权的证据后，同一动作经复审放行，没有绕过审批或要求用户另行授权；简要记录见[审批复核记录](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-evaluation-review-v1/approval-review.json)。

运行协议、分 split 结果、统一摘要、独立审计和恢复证据均在同一验收目录保存，并绑定同一父清单与新实现。共享资产另外登记了[新外置评估回执](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/benchmarks/graz-localization-reference-v1.detection-evaluation-v1.json)，原参考包和旧方法的验收回执没有改写；索引只为两个现有 GRAZ 条目增加本方法记录及保留图像已使用标记，没有新增训练数据资产。没有阴性参考，临床特异度未测；没有训练实验，训练收益未测。工程实现通过与来源相对模型表现是不同结论，这些结果不足以支持无约束 AI 批量新标注。

下一阶段优先继续复用任务匹配且可追溯的可靠来源标签，补足独立临床评估参考和患者／检查身份缺口。现有训练规模仍为 **100 行**；11 条评估参考不并入训练，没有新增训练样本、启动训练或下载新影像，也没有完成对这 100 行来源标签的医学验证。
