# 历史配方的版本兼容与复验

按来源或任务查对应小节。这里记录同一来源在不同配方中的语义差异，以及续批、恢复和比较结果时容易漏掉的条件。链接中的数量、预算、授权和已完成状态均属于原批次。复现时保留原配置与指纹，改变监督目标、提示、显示方式或评估方法时另建版本和运行。新任务的范围以当次授权和所选契约为准。

## 病例诊断与续批

- [病例诊断首批](../recipes/BONE_CASE_DIAGNOSIS.md)使用 `run-bone-diagnosis`、`case-diagnosis-1`（schema 8）。预测目标是来源作者明确的终诊，病理确诊优先，临床终诊分层。疑似、鉴别或冲突不能修成终诊。无需推理模型先独立诊断正确。保留原始图文、精确引句、抽取和分次复核。纯影像与增加诊断前背景两种视图共用病例和划分。背景限有据的年龄、性别、症状、病程与主诉部位。终诊、病理、治疗、结局和来源身份不得泄露到输入。
- [续批](../recipes/BONE_DIAGNOSIS_EXPANSION.md)使用 `expand-bone-diagnosis`、`case-diagnosis-continuation-1` 与 `diagnosis-original-jats-1`。来源识别规范化不修改引句或位置。继承父链全部冻结身份和已接受病例，含拒绝图像在内的已采集图像都参与查重。排除已曝光的开发和测试文献。新规则仅允许重检其覆盖的未采集结构或许可拒绝一次，不能重购已失败的语义判断。保留原许可证版本和署名。
- [非商业研究层](../recipes/BONE_DIAGNOSIS_RESEARCH.md)的授权仅涉及独立的 `case-diagnosis-research-1`、`data_scope=noncommercial-research`。CC BY-NC 和 CC BY-NC-SA 逐例保留许可、署名、处理说明与派生许可，不混入 CC BY／CC0 交付。研究包与父包有重叠，不相加计数。v1 优先保留集，v2 引入章节契约 v2，v3 使用 `configs/bone-diagnosis-research-screened.yaml` 做下载前整篇筛选。该筛选配方只续接采集阶段因预算未组装的训练病例。各版配额、实际消耗和验收范围见原记录。

## PMC 观察、队列与引用

- [来源基线](../sources/BONE_SOURCE_BASELINE.md)只做元数据与监督审计。临床任务指定 `population=human`。MultiCaRe 仅提供线索，重新核对原文版本、许可、病例、图号和媒体。先冻结文献及 DOI 连接组。文献组、同一患者、同次检查、同一病灶和治疗阶段各需各自证据。未知患者数保持未知。
- [病例图注问答](../evaluation/BONE_CASE_CLAIM_VALIDATION.md)的 `image-claims-1`（schema 4）要求 XR 加 CT/MRI，每项陈述绑定所选图像和图注字符范围，每图有支持陈述，逐项取两路评估交集。[临床观察试产](../recipes/BONE_CLINICAL_TRIAL.md)的 `image-claims-2`（schema 5，`pmc-single-case-4`）允许单图，仍须有完整绑定的病灶观察。不要把辅助分类、图块或病例视图计作新的独立诊断病例。
- [阶段和整图](../evaluation/BONE_FIGURE_GATE_FIX.md)按对应版本复验。叙述顺序和缺少术后词均不能证明术前。严格术前策略排除未知，阶段 v2 区分活检图和活检前诊断图。`configs/bone-clinical-safe.yaml` 启用 `whole-figure-radiology-1`，在队列调用前排除不合格混合面板，导出时重验各门槛的图片交集。整图不裁剪、不重新编号。旧配置默认关闭该项，恢复时用原配置。
- [队列准入](../evaluation/BONE_COHORT_VALIDATION.md)用原始 XML、逐图引证和来源断言重推。正文和病理只供审计，不传给图注问答生成、支持评估或训练。v2 按断言与术语去重，v3 允许逐图子集但不能把面板引用扩展到整图。确定性引用修复最多一次，限同一证据定位范围，保留原响应和非引用语义，修后完整复验。[实体与属性](../recipes/BONE_ENTITY_REFINEMENT.md)的队列 v5 不复用 v4 修复或响应。分开报告来源不足、绑定限制、调用失败和未评估。
- [分页采集](../sources/PMC_PAGED_COLLECTION.md)恢复须核对游标、候选、请求和累计账本，区分预算停止、下载失败与已观察结果耗尽。[新来源续批](../recipes/BONE_CLINICAL_CONTINUATION.md)继承完整任务、seed、排名及分组，排除父链已考虑的全部文献和相连 DOI，含拒绝与预算中断。
- [固定来源重建](../evaluation/BONE_CASE_CLAIM_VALIDATION.md)用 `refine-cases` 复验父包。采集完成而生成中断可用 [`refine-collected`](../evaluation/BONE_QUALITY_IMPROVEMENT.md)，先锁定父运行并复验采集终态、账本和原件，不重新下载或沿用问答、判断和模型缓存。[保守修订](../evaluation/BONE_QUALITY_IMPROVEMENT.md)对结构有效但被拒的候选最多修订一次，重新独立评估所有陈述。[逐项回归](../evaluation/BONE_CLAIM_REGRESSION.md)使用对应生产契约，不能沿用旧单图成绩。

## BTXRD 来源监督和几何评分

[来源质检](../evaluation/BONE_TUMOR_QUALITY.md)先于抽样。在全量来源上复算像素身份、标签和配对，结构缺陷、标签冲突或解剖疑义整组隔离。按版本读取 `eligible.jsonl`，仅有 `source_structure_valid` 不足以准入。下列早期配方缺可靠患者身份，整个来源同组且仅用于训练。RRG 的监督和划分另查对应数据卡。

| 任务 | 不能混用的条件 |
| --- | --- |
| [来源分类](../recipes/SOURCE_SUPERVISION.md) | schema 3 保存源字段、映射和审计。原正常类的全零解剖字段不证明骨骼缺失。FracAtlas 的区域和投照参考不支持肿瘤诊断验收。 |
| [来源定位](../recipes/BONE_LOCALIZATION_BUILD.md) | schema 6 接受单矩形与同标签、完整被包含的合法多边形对，复核未旋转原图、尺寸和方向。按连续图像边界向外量化至 0–1000，误差单位是网格。仅使用已验收的整图变换。 |
| [存在性和条件定位](../recipes/BONE_SOURCE_DETECTION_PILOT.md) | schema 7 从验证过的母包重推阳性。阴性要求原表明确正常、相关旗标为零、质量与原图检查通过且像素组单例、无区域。[缺标注、空掩膜或弃答不能派生阴性](../sources/BONE_NEGATIVE_SUPERVISION_READINESS.md)。旁路参考不进问题。 |
| [定位评分](../evaluation/BONE_LOCALIZATION_BASELINE.md)与[三状态评分](../evaluation/BONE_SOURCE_DETECTION_EVALUATION.md) | 分开处理四整数框与三状态答案。全参考 IoU 效用与有效预测条件均值分报。三状态中 unresolved 不进正确率和 IoU 分母，非决策不算真阴性或假阳性。保留覆盖率、无效、空输出、弃答、错误与缺测。 |

[千条扩量](../recipes/BONE_SOURCE_DETECTION_SCALE1000.md)的行数只属于该任务。[批量预处理](../evaluation/FRAMEWORK_VALIDATION.md)使用 `verify-frameworks --max-samples N --batch-size B` 控制样本上限和批大小，按固定整图配置保留顺序和尾批，报告逐批形状。批次合计不代表分配过同样大小的单个张量。

## GRAZ 参考与评估隔离

- [类别可见性](../sources/GRAZ_BONE_REFERENCE.md)、[来源定位](../evaluation/BONE_LOCALIZATION_BASELINE.md)和[三状态评估](../evaluation/BONE_SOURCE_DETECTION_EVALUATION.md)分别冻结协议和缓存。保留原患者和划分，多对象例不合框、不换样本。固定 PNG16 转换及数值摘要，不直接截断为 RGB。来源阳性参考无法测特异度。
- 默认只评校准集，保留集须显式指定。三状态 `answer-blind-source-detection-evaluation-1` 每参考一次请求、零重试，专用 worker 保留 `project_doc_max_bytes=0`，不得把参考、身份或坐标带入评估上下文。已用的保留患者只可按原身份回归，不能再称未曝光盲测。
- [患者预留](../sources/BONE_PATIENT_REFERENCE_RESERVE.md)使用 `graz-new-patient-evaluation-reservation-1` 与 `graz-patient-positive-reserve-1`。按完整 CSV 的患者、图像和检查键排除重叠，下载图像哈希不能代替患者预留。已有探针与储备仅供评估。

## CT 来源、显示和候选资格

旧身份清单 v5–v7 用于对应历史运行。v8 仍需配合患者、前缀和原生体素排除。PNG 匹配不覆盖任意重编码、DICOM 或 NIfTI，原字节匹配也不证明患者独立。

- [BSTT_CT](../evaluation/CT_REFERENCE_VALIDATION.md)限固定发布与二维工程验收。[Spine-Mets 原件](../sources/BONE_SPINE_CT_ORIGINAL_PROBE.md)的索引冲突保持隔离，[派生参考](../recipes/BONE_SPINE_CT_DERIVED_REFERENCE.md)采用 `spine-ct-derived-reference-1` 与 `spine-whole-vertebra-ct-localization-trial-1`，保留原索引和患者预留。整椎体分割不能当作肿瘤轮廓。
- [SEG 引用审计](../sources/BONE_LESION_SOURCE_READINESS.md)在下载 CT 前核对原 Series、Patient、Study 和完整 SOP 引用，不用交集或相似重建补配。引用通过不授予生产资格。[ULS 开发样例](../recipes/BONE_ULS_CT_LOCALIZATION_TRIAL.md)保留整个 `bone_00002` 前缀和官方 test。原生体素或像素配对不证明毫米、HU 或全 CT 检出能力。
- [固定批次](../recipes/BONE_ULS_CT_BATCH10.md)的 `uls-fixed10-source-supervised-voi-candidates-1` 与 `uls-voi-candidate-batch-framework-preprocessing-1` 分开验收。缺 mask 的 CT 仍参与重复组排除。保留 `candidates.jsonl`、`training_eligible=false` 和零合格训练行。临时 train 视图不改变资格。未知消耗不重购。
- [无提示筛查](../evaluation/BONE_ULS_CT_QUALITY.md)使用 `uls-voi-answer-blind-development-quality-1`。[中心点条件](BONE_ULS_TARGET_CONTRACT.md)使用 `uls-source-seeded-center-plane-voi-candidates-1`，合法输入包含显式点。[点条件评估](../evaluation/BONE_ULS_SEEDED_QUALITY.md)单独绑定运行、提示和缓存。两种筛查均保留全部参考分母，每图一次、零重试。层面与条件同时变化，不能作单变量比较。
- [数值显示审计](../evaluation/BONE_ULS_DISPLAY_CONTEXT_AUDIT.md)的 `uls-fixed-voi-numeric-display-context-audit-1` 只输出离线统计。[全范围显示](../recipes/BONE_ULS_TAIL_DISPLAY.md)的 `uls-source-seeded-full-range-display-1` 另立单图版本，按完整有限 VOI 确定线性范围，退化区间拒绝。分别报告裁剪、饱和和量化误差。新图重做身份排除与预处理，不能沿用旧图的外发授权、模型响应或验收结论。
