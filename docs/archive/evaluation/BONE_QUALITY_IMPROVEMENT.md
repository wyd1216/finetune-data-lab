# 骨病例问答质量改进与验收

本轮先对已取得的病例图文进行有界质量重建，检验来源队列准入与保守问答生成；有合格样本后再考虑新的自动采集。生产仍使用 schema 4 的 XR＋CT/MRI 逐项证据问答，不增加人工逐例标注。目标是减少来源解释与生成方式造成的可避免失败，不以提高接受率替代质量验证。

固定来源试点完成 **1/4 条**；新的分页构建 v1 发现阶段筛选缺陷后停止，未交付或执行框架验收；修正后的 `runs/bone-quality-build-v2` 已完成 **1/10 条，partial**。试点和 v2 的全部实际训练样本分别通过 TRL 和 LLaMA-Factory 真实预处理。重叠来源池、重复运行及中间接受结果不相加为独立来源数量。历史两次 0/3 结果保持不变，见 [上一轮验收](BONE_COHORT_VALIDATION.md)。

## 来源队列 v3 的准确范围

本轮使用 `source-bone-centered-cohort-3`，仍只表达“来源报告的骨中心肿瘤影像观察队列”。原 XML、来源断言、AI 语义解释及规则派生决定分别保留。引用存在与规则一致性可复验，但不能由此证明解释完整、诊断正确或临床真值。

与旧版本相比，逐图关系可以保留独立有据的子集：只有一处病灶的唯一失败是缺少整图目标引用时，才允许去掉未绑定图片，并对剩余图片重新执行全部门禁。仅引用面板 A 仍不能覆盖整幅多面板图；删除图片后，旧的被删除图注不能继续支持保留病灶。病理、标本、目标一致性、解剖范围和竞争主张的冲突不能通过删图消除，共用图片的未解决冲突仍传播。

“原发骨起源未确立”与“没有来源支持的骨中心关系”分别表达。前者仅在病例正文有精确原句时保留为 `scope_notes`；它不提供骨位置证据，也不升级有保留或未知的骨关系。明确软组织原发继发骨受累、明确骨转移继续不属于此队列；标本不明、当前目标最终肿瘤性质不明和未解决冲突仍不放行。不采用疾病名、PMCID 或自由文本关键词豁免。

v1、v2 凭据按各自历史规则验证。新版本使用新提示／schema／规则绑定与运行指纹，不修改旧失败记录。阶段策略保持 `exclude_explicit_non_diagnostic`，未知治疗阶段仍为未知，不能推断术前或同次检查。生成图片须同时满足阶段和队列准入。

## 保守生成与一轮自动修订

新策略通过 `generation_policy: conservative-revision-1` 显式启用；未启用配置保持 legacy 行为。提示版本为 `medical-image-claims-conservative-revision-1`，进度版本为 `claim-revision-progress-1`。旧生成及两路评估提示原文不变，新策略单独绑定提示摘要、限制和重复判据。

每问要求 2–3 条短的原子陈述，每种所选模态都有实质观察；问题范围与答案同步聚焦。优先描述位置、形态、边界等可观察内容，避免把水肿和细微骨膜反应捆在一句中。图注提供 STIR/T1/T2 等序列名、造影协议、治疗阶段、病理或终诊信息，不等于这些信息能从当前图片独立判断。图注的精确支持仍必需，视觉是否可答另由视觉评估判断。

自动修订只在以下条件同时成立时触发：原候选结构有效、两路判断结构和逐项覆盖有效，但严格合并结果不接受。生成失败、结构错误、评估调用失败或缺少有效判断，不伪装成可修订的质量拒绝。

每个原候选最多修订一次。修订角色读取原始可用图注／图片、原问答及失败反馈，最多生成一条新问答，也可明确放弃。反馈是可能出错的模型意见，不是真值或新增证据。新问答重新解析精确引用、核验图片子集及模态，并完整重跑两路判断；旧通过分数不继承。只删一句而不重新评估、保留未被回答的问题、去掉必需模态或继续多轮追求通过均不允许。

新的证据评估与视觉评估都不接收历史反馈或分数。视觉评估仍可见当前候选答案，因此并非独立医学参考，也没有消除答案锚定的可能。最终每项陈述严格取交集，不能用其他项目的高分抵消不支持项。

重复候选按规范化后的陈述文本集合与顺序固定的所选原图摘要识别。只改问题措辞、标签、陈述 ID 或引用不能购买另一次相同观察的评估；此规则不声称识别所有语义改写。

## 预算、恢复与公开审计

修订与规划、队列提取、首次生成、两路评估共用总调用／token 预算。达到预算时停止并如实交付 partial，不另开修订额度。token 限制在调用间检查，不能充当单次响应硬上限或美元费用保证。

每次请求绑定策略、原候选、失败反馈、当前任务、来源关系／阶段／队列凭据、图片及公开模型标识。检查点逐调用保存响应和状态，恢复从已保存响应重建判断，不直接信任检查点中的 accepted 列表。已完成调用可复用；失败调用与预算中断分别记录，不能编造判断。不同策略／输入不能共用活动检查点。

运行报告分别记录 `initial_pairs`、`initial_accepted`、`revision_pairs`、`revision_attempts`、`revision_accepted`。原候选失败及其修订不是两个独立病例，初次产率与修订贡献应分别报告。被接受的修订样本公开审计还保留父问答、两路拒绝判断、父问答摘要及 `revision_round=1`；验收重新确认父问答确实未通过、新候选确有变化且都符合当前可用图片范围。完整请求缓存和失败过程留在运行目录。

结构、规则、恢复与隔离的定向回归为 **67 项通过**（修订、原逐项问答及队列整合测试，13.84 秒）。这是合成工程验证，不是独立医学质量成绩或真实修订增益证明；项目级最终回归另由本轮总验收记录。

## 固定来源试运行

配置为 [bone-quality-pilot.yaml](../../../configs/bone-quality-pilot.yaml)，新目录为 `runs/bone-quality-pilot-v1`。输入是上轮分页运行的固定父包，父 manifest SHA256 为 `56931441ae7ede35436af0e694aec8a7c32f0a13c48d231bf5b72066d5ae8bda`，共 5 个来源。旧接受问答不复用，无新来源下载；本次不能记作自动检索扩量或独立保留集验证。

目标为 4 条，最多 24 次模型调用、700,000 reported tokens，每来源最多 2 个首次候选。评估资料按 `identity-union-v4.json` 排除。实际 **1/4 条，缺口 3，train/validation/test 为 1/0/0**，停止原因为 `fixed_source_pool_exhausted`。该原因只表示固定父包用完，不是模型预算用完或公开资料耗尽。

5 个来源、18 张原始审计图中，1 例阶段筛后模态不足、未调用队列提取；4 例实际提取，其中 1 例 eligible、3 例 uncertain。唯一生成来源为 PMC8493501，生成并接受 1 条首次问答，使用 XR＋MRI 共 2 张训练图、2 项陈述。问题分别询问 X 线的病变位置和 MRI 的周围骨内信号变化，未要求具体 STIR 序列或细微骨膜反应。接受记录表示本次指定两路自动判断通过，不把模型支持当作独立视觉真值。

首次候选 1、首次接受 1；**修订尝试／修订候选／修订接受均为 0**。因此本试点验证了保守初次生成的实际执行，尚未验证自动修订的真实贡献，也不能把单次 1/1 候选通过率扩展为稳定产率。此前反复使用同一病例的尝试不增加独立病例分母。

实际 **8 次 Codex 调用、232,496 reported tokens**：规划 1 次、队列提取 4 次、生成 1 次、文本评估 1 次、视觉评估 1 次。队列提取为 130,665 tokens；本次总用量／合格样本为 232,496 tokens，但一个样本不足以可靠估计扩量成本。没有解析出不同的模型标识，也没有本轮独立医学验证。

包 manifest SHA256 为 `b5ecfbed359a3e7df5e654db155ac2063438a2d28792ffe1e612e6a5a54c1ec0`。运行过程及阶段指标保留在 `runs/bone-quality-pilot-v1`。新的自动采集使用 [bone-quality-build.yaml](../../../configs/bone-quality-build.yaml)，原始目标 10 条、最多 60 次调用／1,800,000 reported tokens、120 个候选／20 个来源／120 MB 下载；其后发生的中断和修正重建分别记录如下。

## 自动采集 v1 中断与 v2 修正重建

`runs/bone-quality-build-v1` 的采集阶段已完成：120 个候选、19 个来源、70 张原图、25,861,130 下载字节，来源采集停止原因是候选上限。后续处理发现 PMC11331226 中的 `CT-guided bone biopsy` 未被阶段 v1 识别为操作过程图片，可能在未知阶段准入下进入诊断性问答。主运行随后停止，**不对 v1 进行框架验收或发布，不将中间 accepted 列表作为交付结果**。停止时实际 24 次模型调用、727,312 reported tokens，所有已记录调用用量已知；原始响应、账本和失败现场保留，不改写为新规则结果。

阶段 v2（`pmc-case-phase-2`）补充受限的 bone／core／needle 修饰形式，重新识别引导活检过程。明确写作检查发生在活检之前的语句需分别处理，不能因为其中包含 biopsy 就把诊断性检查判为操作过程；独立出现的操作证据仍然生效。该实现是有界字面规则，不声称识别全部临床表达。旧阶段 v1 凭据按旧版本验证，新包绑定新阶段契约与缓存身份。

新增 `refine-collected` 入口解决“采集完成、后续生成中断但还没有交付包”的重建需求。它复用原始 `collected.json`、来源问题清单和完整有效 `TaskSpec`，不依赖旧 accepted 问答，也不把经过模型处理的 `records.json` 当作原始采集材料。原任务的查询、search_topics、疾病／模态／语言／人群以及 include/exclude 约束完整保留，仅允许显式调整 target；无需再次规划模型调用。

重建先取得父运行锁，并在子构建期间持有；模型调用前核验父 invocation 指纹、任务约束、采集记录自摘要，以及分页 state／receipt／下载账本之间的关系。采集必须已经停止、没有进行中候选或活动批次，缺失或篡改时拒绝。原始图片实际摘要／解码、图像来源映射、原始 JATS 和病例关系同时复验，父工件摘要进入新运行 provenance。这里的校验提供一致性与追溯，不独立认证出版者或医学语义。

没有 invocation 的新输出目录必须不存在或真正为空，不能预置旧 decisions、record_progress、agent_cache 或其他执行工件。有 invocation 的恢复仍受原任务／配置指纹约束，并且任何已有 collected／source_issues 必须与重新核验父源并执行字面筛选后的完整预期结果相同；给删空记录重算自摘要也不能绕过。旧 QA、判断、模型缓存和模型账本不复制，新运行使用单独预算及账本。新／旧重建、CLI 和分页整合的定向回归 **48 项通过**（14.01 秒），含 fresh 与中断／完成恢复反例。

本轮最终冻结源码的完整离线回归为 **1,237 项通过**（118.11 秒），见 [最终回归日志](../../../runs/bone-quality-next-review-v1/final-regression.log)。这一数字是整个工程测试集，不能与前述定向子集相加，也不作为医学准确率或真实生产成功率。

当前 v2 使用 [bone-quality-corrected.yaml](../../../configs/bone-quality-corrected.yaml)，通过下述入口从 v1 的已停止采集检查点重建：

```bash
.venv/bin/python -m finetune_data_lab.cli refine-collected runs/bone-quality-build-v1 \
  --config configs/bone-quality-corrected.yaml \
  --run-dir runs/bone-quality-build-v2 --target 10
```

日志写在新运行目录之外。provenance 标为 `fixed_collected_source_refinement`，新增下载量为 0；原先 19 个来源确由 v1 自动采集取得，但 v2 本身不是第二次自动发现或新增独立病例。v2 重新执行阶段、队列、问答和两路判断，不复用 v1 问答或模型响应。

v2 单独上限为 **36 次调用／1,050,000 reported tokens**；与主 v1 的 24 次历史调用合计最多 60 次，token 限制仍按调用间检查，不能作为硬性总量保证。实际结果与费用记录如下。

## v2 终态与实际产出

全部 19 个来源已处理。4 个来源在阶段筛后缺少必需模态，未执行队列提取；15 个实际提取中，1 个 eligible、13 个 uncertain、1 个因 `invalid_extraction` 记为 failed。后者是 PMC8493501，本次抽取校验失败不能解释为其医学内容被证伪，也不抹除试点的独立历史结果。439 条来源问题保留为来源筛选／处理记录，不等于 439 次模型或下载失败。

唯一接受样本来自 **PMC11331226**，训练输入为原索引 `[0, 2]`：fig1 的 XR 与 fig3 的 MRI，共 2 张图片、2 项陈述，询问骨质改变与病变范围。fig4 的 CT（原索引 3）由正文整图引用中的 `CT-guided bone biopsy` 标为 procedural 并排除；原病例中的术后／随访 XR 同样不进入这条训练样本。入选 XR／MRI 的阶段仍标为 unknown，同次检查未被证实，不推断术前。

本次首次候选 1、接受 1，修订尝试／候选／接受均为 0；**真实自动修订增益仍未测得**。最终 train/validation/test 为 **1/0/0**，目标 10、缺口 9、状态 partial，停止原因为 `fixed_source_pool_exhausted`。整包有 70 张审计图，实际训练只引用 2 张，不能用审计图数代替训练量。

v2 已发布为共享版本 [bone-case-quality-v1](../../../../datasets/bone_tumor/releases/bone-case-quality-v1/README.md)。发布保持全部 **103 个文件、13,565,272 bytes** 的摘要不变，manifest SHA256 为 `bb18e6dd40306c78b9d012f770daf471fd32696b3ce928e12c3670b04621d9e4`；原运行的 `dataset` 路径保留相对符号链接。最终发布与外部验收入口为 [版本验收回执](../../../../datasets/bone_tumor/releases/bone-case-quality-v1.validation.json)。

指定自动检查通过、完整审计可复验；来源队列仍依赖可出错的语义抽取，不能由 1 个通过候选推断全来源准确率、稳定产率、临床可靠性或联合诊断能力。进一步的工程证据见 [阶段规则修复核验](../../../runs/bone-quality-next-review-v1/phase-v2-validation.json)、[来源审计](../../../runs/bone-quality-build-v2-validation/source-audit.json)及其 [摘要回执](../../../runs/bone-quality-build-v2-validation/source-audit-receipt.json)。这些复核零新增模型调用，不生成独立医学真值。

| 运行 | 实际模型调用 | reported tokens | 结果范围 |
| --- | ---: | ---: | --- |
| 固定来源 pilot | 8 | 232,496 | 1/4，历史试点单独保留 |
| 自动采集主 v1 | 24 | 727,312 | 发现阶段缺陷后停止，未交付 |
| 固定已采集来源 v2 | 18 | 587,375 | 1/10，完整重新判断 |
| 本轮合计 | **50** | **1,547,183** | 包括失败与修复代价，不叠加样本量 |

v2 的 18 次调用为队列提取 15 次、生成／文本评估／视觉评估各 1 次，没有新 planner 调用；队列提取使用 509,518 tokens。v1＋v2 主流程合计 42 次、1,314,687 tokens；只报告 v2 每条用量会遗漏之前的实际试错成本。小规模结果不适合推算生产费用，美元费用未配置／测量。

完整用量与来源重合分母见 [生产成本报告](../../../runs/bone-quality-build-v2-validation/production-costs.json)。终态 [恢复复验](../../../runs/bone-quality-build-v2-validation/resume-check.json)通过：新增模型／网络／DNS 请求均为 0，未创建推理 runner，数据包清单、用量账本和结果保持不变。

## 训练预处理验收方式与边界

固定来源试点已先通过正式 `verify_export`，再按实际全部 train 条数运行 `verify-frameworks --max-samples 1`，输出到包外的 `runs/bone-quality-pilot-v1-validation/frameworks`。两路均实际通过，分别处理 **1 条真实训练样本、2 张图片、41 个答案监督 token、516 个图像相关 token**，图像 tensor 形状均为 `[2, 3, 896, 896]`。validation/test 均为空，没有未覆盖的非空训练划分。

完整 token 序列、答案边界和各项屏蔽通过，未发生正常路径截断；合成 AB／BA 反序检查及长度 8 的危险截断检测另行通过。两路 worker 退出码均为 0，未加载模型权重、未启动训练。包内冻结报告仍保留导出时的 `framework_preprocessing=not_run`；最终框架结论由绑定同一 manifest 的包外报告证明，不改写历史字节。

框架 [总报告](../../../runs/bone-quality-pilot-v1-validation/frameworks/report.json) SHA256 为 `452d4e11becdd0d2abfd612757f4adb623f1ba914f7354b1c14fca02514f7009`；逐项复验和工件摘要见 [独立回执](../../../runs/bone-quality-pilot-v1-validation/frameworks-verification.json)，SHA256 为 `7473a0dba8cb660080e17dd3d227ef711b62a7073ce6000101d3aad0d5f59049`。复验再次确认 schema 4 有效、审计通过、读取 2 张训练图且 manifest 未变。

修正后的 v2 包同样已独立执行 `--max-samples 1`，输出为 `runs/bone-quality-build-v2-validation/frameworks`。两路各处理全部 **1 条、2 张图、41 个答案监督 token、516 个图像相关 token**，tensor 均为 `[2, 3, 896, 896]`，完整序列、屏蔽、边界、顺序与危险截断检测均通过；validation/test 均为空。数字与试点恰好一致，但使用不同样本及独立报告，不能互相替代。

v2 [框架报告](../../../runs/bone-quality-build-v2-validation/frameworks/report.json) SHA256 为 `b979d4f1d5a220e544e8875ae4117e190e99df67a8e4e32392513a8d1b1b93fa`；[逐项复验回执](../../../runs/bone-quality-build-v2-validation/frameworks-verification.json) SHA256 为 `05a805b2103fe2b327a68b983c82dd4c51b09448753407b668bd66da7c70b332`。再次确认 schema 4 有效、审计通过、读取 2 张训练图、manifest 未变。未加载模型权重、未启动训练，也未测训练收益。已停止 v1 没有执行框架验收。

沿用固定本地环境，不安装依赖、不训练：

| 组件 | 已有路径／版本 |
| --- | --- |
| TRL | `../hf-finetune-lab/.venv/bin/python`，TRL 1.16.0，Transformers 5.20.2 |
| LLaMA-Factory | `../llm-finetune-lab/.venv/bin/python`，LLaMA-Factory 0.9.5，Transformers 5.6.0 |
| MedGemma processor | `medgemma-1.5-4b-it/91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b` 的既有本地快照 |

验收走两框架真实加载／processor／collator 路径，核对训练图片顺序、完整 token 序列、答案监督边界、prompt／image／padding 屏蔽及截断。合成 AB／BA 和危险截断材料只检查结构，不计入真实医学样本。报告需绑定本次 manifest，并核对真实样本数、图片引用数、监督 token 和实际版本。当前命令只预处理 train split；其他划分若非空须单列未测。

具体命令见 [框架验收计划](../../../runs/bone-cohort-integration-review-v1/framework-plan.md) 和 [通用说明](FRAMEWORK_VALIDATION.md)。工程交付、指定自动检查通过、框架预处理通过、独立医学验证和训练收益分别报告。模型间一致或修订后的接受率不单独证明医学正确、泛化或联合诊断能力。
