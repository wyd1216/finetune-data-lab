# 数据交付与训练格式约定

本项目交付单轮医学图像问答及来源参考定位 SFT 数据。训练可见内容只有按顺序排列的图片、问题和目标答案；原始报告、支持证据、生成配置及实际存在的模型评估记录保存在旁路文件中。AI 生成问答、原始标签监督和来源参考定位分别使用下述契约，自动检查通过不等同于医学专家验证。

## 来源参考定位的 schema 6

`build-localization` 使用独立 `btxrd-source-localization-1` 配方和 `SourceLocalizationSample`。它从既有原始区域标注确定性派生答案，无生成模型或虚构的 AI 判断。输入仅为原始 JPEG 与固定定位指令；来源疾病标签、原始几何和质量结论仅保存于旁路。该配方不产生良恶性、亚型、病理确诊或阴性无病灶标签。

先完整复验 BTXRD 来源质量索引及全量原始表，再逐 shape 审计区域 JSON。首版只接受恰好一 rectangle 和一 polygon、字面标签相同且原表激活、合法 polygon 完整在 rectangle 内；多 shape 的实例关系未知，不做框合并或自动分组。像素重复别名组在首版排除，不把排除视为医学错标。患者／检查身份未知，全部 BTXRD 同组且只交付 train；空 validation/test 不能称患者独立验证。

连续像素边界约定为左上角原点，`x∈[0,width]`、`y∈[0,height]`，不是最后像素索引约定。目标答案为紧凑 JSON 整数数组 `[xmin,ymin,xmax,ymax]`，范围 0–1000；最小边向下、最大边向上取整，以保持对原框的包含。每轴逆映射误差严格小于该轴尺寸／1000，不保证小于一个原始像素。原值不 clip、不修复，尺寸、原图名、方向、坐标或标签绑定不符即隔离。

包中包含原始 JPEG、所选原始 `annotations/<sha256>.json`、`source_metadata/` 下的原始表／来源行／来源 manifest、全来源 `localization_quality.jsonl`，以及 `sources.jsonl`、`accepted.jsonl`、`audit.jsonl` 和两种框架的适配文件。审计保存原始标注摘要、原值及 shape 索引、几何契约和坐标往返收据；`verify-export` 重读原始表、图与 JSON，重新派生答案和全部所选 receipt，不仅校验摘要。摘要不提供外部真实性认证；未交付图的全来源质量结论仍需运行原件复算。

真实训练预处理单独使用 `medgemma-whole-image-localization-1` profile：整图按两轴缩放至 896×896，关闭 pan-and-scan、裁剪、旋转、填充及 LLaMA-Factory 的额外像素预算缩放；记录原始／处理空间框、逆变换与量化误差，并将实际 batch 像素与独立整图缩放结果比较。答案边界、图像／提示／padding 屏蔽及截断检查沿用真实框架路径。该验收只覆盖记录中的 profile；任意其他训练配置须重新验证坐标同步。几何检查、框架兼容、独立医学标注准确率和训练收益分别报告。

定位评分使用独立 `reference-localization-metrics-1`。预测按样本 `id` 绑定，未知／重复 ID 阻断；四整数答案严格解析，越界／退化框不自动修复。无效、空输出、弃答、执行错误和缺测分别统计；固定全部参考分母的平均 IoU 与有效预测条件均值同时交付。0.5／0.75 是描述性几何阈值，参考回放不是模型成绩。`graz-source-localization-benchmark-1` 是独立 evaluation-only 原 polygon 派生参考，保留来源内患者划分，不能继承旧类别可见性任务成绩；其校准与 BTXRD 医学标签验证分别报告。详见[质量基线](../evaluation/BONE_LOCALIZATION_BASELINE.md)。

## 存在性与条件定位的 schema 7

`build-detection` 使用独立 `btxrd-source-detection-1`、`supervision_mode=source_detection`。`qa.answer` 为紧凑 JSON 对象：阳性 `{"state":"localized","bbox":[xmin,ymin,xmax,ymax]}`，来源正常对照 `{"state":"no_target"}`；框继承原 schema 6 的连续边界和 0–1000 外向量化。`{"state":"abstain"}` 仅用于推理，当前不生成此类训练标签。无目标／弃答不能附加 bbox，即使为 null；旧坐标数组也不属于新答案格式。

`positive_reference/` 携带完整已验证 schema 6 母包和原图／标注，正例顶层路径增加该前缀，不重复存图。正常对照 JPEG 另存 `images/`，从母包的完整原 XLSX、来源记录和原清单重推其明确原标签、完整像素组与质量资格，并实际核对所选 JPEG／像素／尺寸／方向。顶层 `accepted.jsonl`、`sources.jsonl`、`audit.jsonl`、`selection.json` 及两框架适配器全部重推；验证不依赖外部源目录或审计缓存。所有资料仍是来源参考，不能据此宣布临床阴性或患者独立验证。

监督中的 `reference_state` 使用 present／absent，只有 present 保留原 geometry_receipt、原标注摘要及母样本关联；absent 只保留原表／来源／质量依据，不制造空几何。全部样本为同一 BTXRD 来源组的 train。真实训练预处理使用独立检测 profile，对全部正负图检查实际整图缩放像素，仅对阳性检查框变换，答案监督必须覆盖完整状态对象。详见[混合试产](../recipes/BONE_SOURCE_DETECTION_PILOT.md)。

`score-detection-package` 先复验 schema 7，再解析模型的结构答案、转换到下述来源相对评分状态。推理解析允许合法 JSON 空白和键序，仍拒绝重复键、额外字段、null、布尔／浮点坐标及退化框；被拒绝的旧数组不会重新解释为有效定位。缺测、错误和弃答单列，不把它们当作无目标。

`benchmark evaluate-detection` 是独立的 GRAZ 来源阳性评估，不将同一答案语法视为相同医学任务或参考真值。为兼容 Codex 严格对象 schema，模型传输响应只有字符串字段 `answer`，其中才是上述完整三状态 JSON；外层包装不进入训练答案。正文结构／几何错误保留为 invalid，空字符串为 empty；外层响应或执行错误记 error，均不购买修复重试。新运行保存原始 answer、传输响应、实际缓存／事件／账本、构造命令及后验评分，完整恢复重推并复验这些凭据。参考全部为 present，absent=0，因此特异度及阴性参考表现保持未测，不能由无目标预测或弃答创建新参考。患者身份和原框仅在审计／评分侧；来源范围、默认模型身份未解析、隐式宿主上下文和预训练重叠的限制另行披露。

## 来源相对的阴性与弃答评分

`score-detection` 使用独立 `reference-detection-metrics-1`，不修改 schema 6 或旧定位评分语义。参考 JSONL 每行包含 `id`、统一的 `target_scope`、`reference_state=present|absent|unresolved` 和非空 `reference_evidence` 对象。只有 present 包含 `reference_bbox`；absent／unresolved 不接受空框、null 或坐标字段。参考内容由提供者声明；评分器验证格式并记录原文件摘要，不证明来源参考或医学真值正确。

预测 JSONL 使用 `id`、`state=localized|no_target|abstain|error`。只有 localized 有 `answer`，其内容是严格 JSON 字符串形式的四整数坐标；其余状态必须省略答案／框字段。无效、空输出和缺测单列。`no_target` 是明确无目标的决策，`abstain` 是没有作出决策，不能互换；旧视觉定位的 `bbox=null` 也不能静默映射为阴性。

只有明确 absent 参考上的 no_target 才记来源相对真阴性；localized 记来源相对假阳性，弃答／无效／错误／缺测均不计为正确阴性。unresolved 参考仅审计，不进入正确率和 IoU 分母。固定全参考效用、条件决策指标及各类覆盖率同时报告，不能凭弃答后的低假阳性率宣称性能好；定位 IoU 仅在 present 参考上统计。

BTXRD 正常类的无肿瘤对照、图像中无任何骨异常、患者无癌，以及“应当弃答”是不同的监督目标。`audit-bone-supervision` 只登记前一种来源候选并复核元数据；不自动生成新 SFT、不验证新图像当前像素或独立医学标签，也不把患者／检查身份未知改成已知。新的阴性定位训练配方必须另行实现与验收。

## 交付目录与版本

每次运行将数据包发布到运行目录下的 `dataset/`：

```text
dataset/
├── images/<sha256>.png 或 .jpg
├── source_images/<original_sha256>.webp（发生转换时）
├── trl/train.jsonl
├── trl/validation.jsonl
├── trl/test.jsonl
├── llamafactory/train.jsonl
├── llamafactory/validation.jsonl
├── llamafactory/test.jsonl
├── dataset_info.json
├── accepted.jsonl
├── sources.jsonl
├── audit.jsonl
├── task.json
├── report.json
├── README.md
└── manifest.json
```

图片按交付文件的实际格式和字节 SHA-256 命名，重复文件只保存一次。训练数据的 `images` 字段、来源记录顶层 `images` 引用及 `metadata.image_provenance[].original_path` 均相对于数据包根目录，整个 `dataset/` 可一起移动；不要单独复制 JSONL。多图样本的数组顺序与图像标记顺序一致。空划分仍保留对应的零字节 JSONL 文件。

WebP 来源转换成 PNG 后用于训练，转换前的原始字节另存于 `source_images/<original_sha256>.webp`。来源元数据记录原始格式、转换方法以及转换前后摘要；保持原样的 PNG／JPEG 的 `original_path` 直接指向交付的 `images/` 文件。导出前检查原始字节摘要，发布清单包含原始文件，验证器同时检查文件清单和逐条来源摘要。原始 WebP 仅用于追溯，加载训练数据不需要再次解码它。

`accepted.jsonl` 保存样本 ID、证据 ID、划分、图片引用、生成的 QA、证据引用及合并后的评估结论。`QA.labels` 是生成的任务标签，不是经过医学验证的监督标签。`sources.jsonl` 保存原始证据、来源 URL、来源许可证、原始划分和隔离信息；其图片引用同样可移植。

传统 AI 问答流水线使用 `manifest.schema_version=2`：`audit.jsonl` 必须为每条已接受样本保留恰好一条审计记录，包含样本／来源／划分、两路原始判断及合并判断、四种推理角色的模型标识、提示词版本、QA 摘要、按顺序排列的字节及像素摘要，以及有效任务摘要。`task.json` 保存实际生效的 `TaskSpec`，包含命令行覆盖后的任务约束。任务和 QA 摘要以 UTF-8、键排序、紧凑分隔符和不转义 Unicode 的规范 JSON 计算 SHA-256。审计结构版本为 `audit_schema_version=1`；不同于外层数据包版本。逐主张病例问答显式使用下述 schema 4，不复用 schema 2 的单个 `evidence_quote`。

导出只允许公开的报告及模型身份字段，模型标识包含 `backend`、`model`、`model_resolution`、`adapter_version`；不导出端点、密钥、环境变量及完整设置。来源 URL 的用户信息、签名查询参数和片段被剥离，原始图片字节摘要仍保存。审计与有效任务均包含在文件清单中；验证器重新计算受审计字段的关联并校验双路判断的合并逻辑，修改受绑定内容而只更新文件摘要仍会触发错配。此检查不认证发布者，也不能识别同时伪造全部源内容及审计记录的行为。完整运行日志仍保存在 `decisions.jsonl`，但复查已交付样本不再依赖它。所有这些旁路文件均不进入训练输入。

验证器仍支持没有 `audit.jsonl`／`task.json` 的旧版 `schema_version=1` 数据包；旧包不因此获得独立审计验收。直接调用 `export_dataset()` 的旧接口保留这一兼容行为；新流水线总是显式传递 `audit_records`，即使结果为空。

`report.json` 的运行信息在 `metadata` 字段中，另有 `counts`、`sources` 和 `images`。`manifest.json` 记录所有交付文件的摘要，排除清单自身。摘要用于完整性检查，不提供来源签名。数据包先在临时目录验证再原子发布，已存在的版本拒绝覆盖。

新的 PMC 单病例包显式声明 `metadata.pmc_pairing_mode=single_case`。每条 PMC 来源必须携带 `case_linkage`：原始 XML 的 URL／SHA256、唯一病例章节定位、正文 figure 引用、原始图注、每张图的模态及顺序绑定、病例证据摘要。病例记录保持 `patient_id=null`，仅表示原文明确叙述同一病例，不宣称跨文献患者身份已核准。原始 XML 另保存在运行来源目录；`verify_case_linkage(record, article_xml=...)` 可据其重算引用和正文。交付验证器检查随包保留的证据、图片身份及内部关联，不能用摘要独立证明外部来源的真实性。

病例包必须使用 schema 2 或 schema 4 及逐样本模型审计，每条病例样本的审计额外绑定 `case_linkage_sha256`。显式病例模式缺少关联凭据、图序变更或审计摘要不一致均拒绝；schema 2 的 `mixed` 明确标识同时存在普通图注与病例来源，当前 schema 4 仅支持 `single_case`。历史无病例模式字段的包继续按原契约只读验证。病例正文、病史与病理参考不进入训练输入；同一来源的 AI 任务标签也不因此成为病理确诊标签。

`pmc-single-case-2` 将生成证据进一步限定为已选影像的原始图注（`generation_evidence_policy=selected_figure_captions_only`）。含影像引用的整段正文也可能混入病理或最终诊断，因此 `selected_paragraphs` 仅表示关联参考段落；其全部引用必须保留，不能删去病理图引用伪造纯影像段落。`figure_reference_bindings` 逐个记录全部病例图引用及原文定位；`omitted_figures` 保存未纳入图的图注、定位及原因，不能表示已经下载或用于训练。`pmc-single-case-1` 的原规则保留用于冻结包只读验证，新旧版本不得混用生成或评估缓存。

`pmc-single-case-3` 保留 v2 证据结构，改变整图模态资格：明确的临床／术中照片、离体标本及核医学图片不再因同时出现 XR／CT 字样而获得受支持模态标签。来源连接器在下载前调用同一门禁；v1/v2 验证继续使用各自原规则，不能以“旧包可读”声称通过新规则。`pmc_required_modalities` 可声明每例必含的模态；骨病例配置为 `[XR]`，同时仍须满足两模态最低要求，采集及导出／验证均检查。病例关联本身不证明影像来自同一次检查、同一治疗阶段或同一病灶；这些事实不得仅由同病例关系推断。

PMC 的 `metadata.attribution` 保存文章 front/article-meta 的原始署名、版权、许可和 DOI 字面值及 XML 定位，带源 XML 摘要，属于公开出处旁路信息。许可准入支持属性 URL 及 ALI `license_ref` 文本 URL；正文引用的许可证不得提供整篇授权，具有单图特殊权限声明的 figure 仍保守排除。该字段不替代许可允许列表，也不证明所有第三方权利均已确定。

任务规格的可选 `search_topics` 是字面病种／主题列表，默认空。PMC 的 `pmc_search_strategy=topic_title` 由连接器将主题渲染为固定 `[ti]` 字段，再使用原 `queries` 作为全文后备；默认 `task_queries` 保持旧行为。每个分支共用候选及下载预算，搜索日志和来源元数据记录 `query_strategy` 与 `effective_query`。标题匹配只用于检索，不能代替病种、病例和视觉证据验证。旧任务验证不补写新字段，保持原审计摘要。

`status=complete` 要求达到目标条数、训练集非空且运行状态通过；其他结果标记 `partial` 并保留数量缺口。目标条数是三个划分的接受样本总数。固定种子作用于来源分组；比例不是每次小规模运行的精确配额，因此验证集或测试集可能为空。患者标识只使用来源确实提供的字段；无患者标识时记录实际可实现的文档、检查和重复图像隔离粒度。

连接器提供的规范化公开文档标识 `pmcid:PMC12345` 和 `doi:10.1234/example` 可跨 Hugging Face／PMC 连接同一来源文档，即使图片重新编码后摘要不同。匿名患者、检查和局部文档 ID 仍限制在各自来源内。若连通组存在官方划分冲突，构建流程隔离整个组并记录所有证据 ID；最终导出验证依然严格拒绝冲突。

除了原始文件的 `sha256`，`metadata.image_integrity[]` 保存 `pixel_sha256` 及 `pixel_digest_version=exif-rgb-v1`。像素摘要先应用 EXIF 方向、转换为 RGB，再对 `exif-rgb-v1\0宽\0高\0RGB\0` 的 ASCII 头与连续 RGB 字节计算 SHA-256。宽高使用转正后的图像尺寸。相同显示方向、尺寸及 RGB 像素的 PNG 压缩方式或容器差异会落在同一连通组；有损重编码或视觉近似不被视为严格相同。此规则不声称相似图像属于同一患者。验证器从交付图片重新解码，不信任元数据中的像素摘要来决定划分隔离。

VQA-RAD 评估身份清单的 `images` 中保留字节 `sha256` 和相同算法的 `pixel_sha256`。生产采集在划分前检查两类摘要，只要任一图像命中，就排除整个患者／文档／重复图像连通组，防止通过相邻记录间接带入评估材料。清单及实际排除数量写入构建报告；像素或字节不一致的近重复不被此规则自动识别。

## 逐图证据与逐主张问答的 schema 4

显式配置 `qa_contract: image-claims-1` 启用 `manifest.schema_version=4`，同时记录 `claim_quality_version=image-claims-1`、`claim_audit_schema_version=1`、实际 `phase_policy` 与 `pmc_pairing_mode=single_case`。旧 schema 1–3 保持原验证规则，不能通过升级版本号继承新验收结论。schema 4 使用独立的 `AcceptedClaimSample` 和 `ClaimQA`，不与原始标签监督混装。

| 对象 | 关键字段与含义 |
|---|---|
| `ClaimQA` | `question`、`answer`、`labels`、`image_indices`、`claims`；至少两条主张 |
| `AnswerClaim` | `id`、`text`、`image_indices`、`evidence`；`text` 是完整答案中的一个连续片段 |
| `EvidenceSpan` | `figure_id`、`start`、`end`、`quote`；定位该图原始图注中的精确片段 |
| `ClaimVerdict` | `claim_id`、`evidence_supported`、`visually_answerable`、`answer_consistent`、`reason` |
| `ClaimJudgment` | 继承总体判断，并增加与主张顺序完全一致的 `claims` 判定列表 |

所有 `image_indices` 都是 **`sources.jsonl` 对应来源记录完整 `images` 的零基索引**，递增且去重；不是筛选后的附件编号。`sample.images` 必须恰好等于这些原索引选出的图片，顺序一致。例如原来源有 XR／CT／MRI 三张图，QA 选择 `[0, 2]` 时，训练样本只有 XR／MRI 两张图及两个图像标记。模型调用的附件映射另记录原索引，不能把第二个附件误当成原索引 1。

每条主张的图像索引必须有对应 figure 的证据；每张选中图必须被至少一条主张覆盖。该 schema 4 配方限定 XR 加 CT 或 MRI，至少两种模态各提供具体观察。`start`／`end` 是随包保存的 `case_linkage.figures[].caption` 中的 Python 字符索引，采用半开区间 `[start, end)`，不是 XML 字节或 token 偏移；对应切片必须逐字等于 `quote`。该 caption 沿用病例关联契约的空白规范化，不对照任意重写后的摘要定位。

模型返回的是 `ProposedQA(question, labels, claims)`，每条提议包含图号和字面引用；程序仅在引用唯一精确匹配时解析偏移，缺失或重复歧义即拒绝。分离的图注片段分别保存，不能拼成一个并不存在的长引用。最终 `answer` 必须严格等于各条 `claim.text` 以换行连接的文本，所选图索引由全部主张并集得到，防止出现没有主张覆盖的答案附句。

字面匹配只证明引用存在。文本证据评估还必须逐条判断引用是否支持整条主张；视觉评估逐条检查各自主张所指图片，不接收原始图注、引用及正文。任一必要主张条件不通过即拒绝整条 QA；视觉可回答性只取视觉评估的总体与各条结果，证据支持和答案一致性取两路总体及全部主张的交集，任务相关性取两路交集，问题质量取较低值且至少 4/5。总体高分不能抵消局部错误，缺判、重复主张 ID 或顺序错配均拒绝。此机制不能把病理或来源诊断变成图像可见监督，也不能证明模型判断正确。

### 阶段证据与未知状态

`sources[].metadata.case_phase` 保存 `pmc-case-phase-1` 收据，包含病例关联摘要、原 XML 摘要、每图阶段状态、图注及可明确归属图号的正文证据、所用规则摘要、各策略准入索引和 `receipt_sha256`。`verify_phase_receipt(record, receipt)` 从随包保留的来源文本重新推导，不只检查收据自身摘要。正面阶段词若只覆盖某个面板，不能证明整图都处在该阶段；明确排除阶段的面板会排除整张原图。叙述顺序不被当成检查时间。

- `exclude_explicit_non_diagnostic`：只保留规则判定为 `diagnostic` 或 `unknown` 的图；未知仍明确标为未知。明确操作、术中、术后、随访、历史、混合及冲突状态不准入。
- `strict_pre_treatment`：只保留明确来源措辞满足整图治疗前条件的 `diagnostic` 图，未知状态排除。

若阶段筛选后缺少 XR 或第二种模态，该来源不进入生成。默认配置保留未知，因此不能称为“全是治疗前诊断影像”。两种策略均记录 `same_encounter=not_established`；同病例、同次检查、同一病灶及来源断言的医学真值是不同事实。

### 独立审计与固定来源再构建

schema 4 的 `audit.jsonl` 恰好覆盖全部已接受样本。每行绑定完整公开来源内容的 `source_record_sha256`（排除本机路径）、`case_linkage_sha256`、`case_phase_sha256`、原来源图索引、选中图的有序字节／像素摘要、QA 和任务摘要、规则／提示版本、四角色模型身份、两路逐主张判断及合并判断。图片及图注、阶段、索引、模型或判断不一致时拒绝发布。完整来源图片仍保留为审计材料；TRL／LLaMA-Factory 只读取 `sample.images` 子集。

`report.json` 另列 `bundled_images`、`training_unique_images`、`training_image_references`，分别表示随包交付的不同训练格式图片、实际入选的不同训练图、所有样本的图引用总数；同一图可能被多条 QA 使用。转换前 WebP 旁路文件不额外计入这些训练格式图像数。零合格样本仍可交付来源及空审计，状态必须为 `partial`。模型检查、实际框架预处理及训练收益分别验收。

`refine-cases` 读取有 `task.json` 的已验证单病例包（schema 2／4），schema 1／3 输入给出明确的不支持错误。它只使用父包的完整来源记录，保留原字节与划分；重新规划有效任务、生成和评估，不复用旧 QA 或父运行模型缓存，也不新增来源检索和下载：

```bash
uv run --locked finetune-data refine-cases \
  ../datasets/bone_tumor/releases/bone-case-topics-v2 \
  --config configs/bone-case-claims.yaml \
  --run-dir runs/my-bone-case-claims --target 3
```

配置限定 30 次模型调用、800,000 reported tokens，阶段策略默认为保留未知的排除策略。语言、人群、疾病、模态、数量及字面 `include_terms`／`exclude_terms` 从父任务继承，`--target` 可覆盖数量；新有效任务保存在新包的 `task.json`。固定来源采集器逐个复查每张 figure 图注：每个必需词必须出现，任一禁用词不能出现；一张图不符合即拒绝整条病例来源，原因记录为 `parent_task_literal_constraint`。这些字面规则只来自父任务，不由新规划结果替换。

`--resume` 要求原参数、来源包和配置一致，并比对已保存来源图片与原始图片路径。中断后父包变址时，即使字节摘要相同，也明确拒绝复用陈旧的绝对路径检查点；应在新目录构建。旧首版固定来源运行若两项字面约束均为空、调用记录尚未保存这些空覆盖字段，恢复时保持原指纹兼容；非空约束不适用这一例外。父包在活动运行期间应维持原路径，不移动或改写。

`metadata.input_provenance` 记录固定来源模式、原来源数量、父 manifest／任务文件的字节 SHA-256、父 schema 版本、零新增来源下载及不复用父 QA 的声明，进入运行恢复指纹。这里的 `parent_task_sha256` 是文件字节摘要，不是样本审计中的规范 JSON `task_sha256`。父包摘要用于追溯，不是来源认证、发布者签名或独立医学验证；当前逐样本审计未另绑定整个 `input_provenance`，只验证新包不能独立证明外部父子关系。需要核对父包及单独验收回执。真实运行结果须另行记录，不能从合成回归或 schema 版本推断验收通过。

`bone-case-claims-v1` 已有一次真实 schema 4 验收：目标 3、接受 2、来源耗尽后 `partial`，4 张训练图和 5 条主张。全部 2 条通过 TRL 1.16.0／LLaMA-Factory 0.9.5 真实预处理，两者各加载 4 张图并保留 142 个答案监督 tokens；这仍不代表临床标签或训练收益已验证。对应 manifest SHA-256 为 `f962f82d53afb3cdd4d7e54c97d7ec087b8072389271b904fddbfecba245a13e`，完整验收见[逐主张病例验收](../evaluation/BONE_CASE_CLAIM_VALIDATION.md)。

## 可见骨病灶观察的 schema 5

显式配置 `qa_contract: image-claims-2` 使用 `manifest.schema_version=5`、`claim_quality_version=image-claims-2` 和 `claim_audit_schema_version=1`。它采用 `AcceptedClaimSample2`／`ClaimQA2`／`ClaimJudgment2`，允许 **至少一张 XR、CT 或 MRI 图像，以及至少一项原子可见病灶陈述**；不为满足数量强制添加第二项观察。问题限定骨病灶位置或可见征象，纯模态、投照、身体区域识别属于辅助任务；来源诊断、组织学亚型和良恶性标签保留为旁路参考，不能当作图像可见答案。AI 生成的 `labels` 仍是任务标签，不是医学真值。

schema 5 要求独立病例关联版本 `pmc-single-case-4`：来源须有明确单个人类病例关系、正文图号引用、原图与原始图注绑定，允许一张或多张支持的影像。它不把单病例编号解释为跨论文患者身份，不证明同次检查或同一病灶。单模态样本与有明确同病灶依据的跨模态子集分别统计。历史 `image-claims-1`／schema 4 保持 XR＋CT/MRI 和至少两项陈述的要求；不能只改版本字段转换凭据，schema 4 不接收新版病例关联。

精确图注字符范围、原来源图片索引、答案恰好覆盖全部陈述、每张训练图有陈述支持，以及双路逐项严格交集均继续执行。阶段筛选后至少留有一张合适影像；启用来源队列策略时，还必须通过原始 XML 的独立队列准入，不能用缺失或不确定凭据跳过该门禁。正文、病理、队列解释及阶段依据不进入生成或答案支持输入；视觉评估只接收所选图像、问题和候选陈述。指定模型的自动判断不构成独立医学验证。

`audit.jsonl` 绑定完整公开来源、病例／阶段及适用的队列收据、模型身份、提示版本、有效任务、QA、有序图片摘要和两路原始判断。启用队列绑定修复时另绑定 `cohort_execution_sha256`，保留初始与修复响应；启用保守修订时使用新版生成契约及提示身份，每个被质量拒绝的原候选最多修订一次，新陈述重新完整评估。原始证据与原响应不被改写，修订反馈不是医学参考标签。训练适配器仍只导出最终图片、问题和答案。

显式 `cohort_semantics: entity-attributes-1` 使用独立队列 v5 和执行 v3；QA 结构仍为 schema 5。凭据保留全部原断言、实体分组、精确引用的属性关系、逐属性决定与实体门禁投影；属性不能代替独立肯定实体、目标标本、骨关系或整图关系。仅支持可明确解析的局部属性句式，复杂混合结论继续隔离；来源解释和属性不得成为视觉标签。执行 v3 另绑定原响应、模型、请求／schema／实现摘要及 `cohort_execution_sha256`，只有一次初始逻辑调用，不复用旧绑定修复；底层有界重试仍计入模型预算，未知中断及已经消耗的逻辑调用不得重新采购。历史 v1–v4 语义和指纹保持不变。

schema 5 的固定来源重建接受经验证的同契约父包，完整保留父任务、原文、图像和既有划分；不重新规划或下载，不继承父问答、队列判断及模型缓存。父清单、原采集身份和旧用量保留在旁路出处中，新旧用量分别统计。本地 TRL／LLaMA-Factory JSON 验证直接构造本地 Dataset，不触发通用 JSON 下载计数请求；真实训练框架验收仍为独立步骤。

当前临床试产的 `metadata.collection_receipt.version=clinical-pmc-collection-2` 是可移植采集凭据。它记录冻结选择、原始采集回执、请求和状态摘要、实际 16 项实现文件摘要、来源身份、累计 HTTP／字节预算、停止原因及自身摘要，并与 `input_provenance` 复核；历史 `clinical-pmc-collection-1` 保留原 13 项实现身份和验证语义。两版均只允许选中的训练文档，明确 `holdout_documents_acquired=0`、患者身份未知且不推断；候选文献数、来源记录数和合格问答数分别报告。摘要证明包内绑定一致性，不替代运行原件、许可依据、发布者认证或医学真值。

`run-bone-trial --continue-from` 使用来源选择 v2：完整继承父任务和已冻结文献划分，排除父链全部已考虑来源及已知 DOI 连接组，再冻结下一批训练文献。父采集、预算、原件及模型账本只读复验，旧消耗与新批次分别披露；不复制旧问答／模型响应，也不重新划分保留文献。

schema 5 继续交付 TRL prompt／completion 和 LLaMA-Factory ShareGPT JSONL，支持每条样本不同的图像数量。工程导出验证与真实 processor／collator 验收分开记录；后者须绑定新 manifest，明确实际检查的训练条数和其他划分覆盖范围，不继承历史 schema 4 的验收结果。

### 显式整图门禁

`figure_policy: whole-figure-radiology-1` 适用于病例逐项问答，新增 `metadata.figure_policy`、`metadata.figure_contract` 和来源的 `metadata.whole_figure_gate`；不改变问答 schema 或历史病例关联解释。默认 off 时不增加这些字段，旧请求和凭据保持原身份。

门禁按完整原图注排除受支持的明确大体标本、显微或染色面板；一幅图有不支持面板时排除该整图的所有原 graphic，不裁剪或重新编号。收据绑定病例关联、原图注摘要、原图号／索引／摘要、精确阻断及有界背景忽略范围。它仅表达可重算的图注准入，不证明视觉分类、时间、病灶或医学真值。

在来源队列调用之前，整图可用图片与阶段取交集；生成再与来源队列交集。导出重算新契约／收据并验证所选训练图片，`audit.jsonl` 另绑定 `figure_contract_sha256`、`whole_figure_gate_sha256`。缺失或篡改收据、引用被排除图均拒绝；恢复遇新契约身份变化也拒绝。原始候选图可在旁路完整保留，不等于训练可用图。

## 原始标签监督的 schema 3

`supervision_mode=source_reference` 使用 `manifest.schema_version=3`，与 AI 问答 schema 2／4／5 分开保存，单个包不混装。`SourceSupervisedSample.qa` 只有问题和答案；`supervision` 保存配方 ID／版本／摘要、字面源字段、目标代码和原标签摘要，不包含 AI 判断。问题为固定模板，答案为确定性映射。

`audit.jsonl` 对应 `source_audit_schema_version=1`，逐条绑定样本、来源、QA、图像字节及像素、质量索引和原始表格定位。验证器从原标签重新推导样本与审计并逐字段比对。schema 3 无须虚构 `TaskSpec` 或 `task.json`，配方约束在 `report.metadata.source_supervision` 中保存。其 `automatically_evaluated=false`／`model_evaluation=not_run` 表示没有模型评估，不表示没有工程检查。

两个训练框架的 JSONL 格式和 `medical_vqa_train` 兼容注册名沿用如下。构建时的验收状态冻结；后续框架验收以绑定 manifest 摘要的旁路回执记录，不能就地改写已发布包。详见 [来源标签监督](../recipes/SOURCE_SUPERVISION.md)。

## TRL：对话式 prompt／completion

`trl/*.jsonl` 每行如下；这里为便于阅读展开显示。示例文字与占位图片摘要仅用于说明格式。

```json
{
  "prompt": [
    {
      "role": "user",
      "content": [
        {"type": "image"},
        {"type": "text", "text": "What shape is the bright mark?"}
      ]
    }
  ],
  "completion": [
    {
      "role": "assistant",
      "content": [
        {"type": "text", "text": "The mark is round."}
      ]
    }
  ],
  "images": ["images/<sha256>.png"]
}
```

每张图片对应一个 `{"type": "image"}`，实际图片通过同一行的 `images` 提供。图片路径字符串必须先转换为可解码图片；不能把未经路径处理的 JSONL 直接当作已经加载好图片的训练数据。

在本项目目录执行下列 CPU 检查。将 `package` 替换为实际交付目录的绝对路径；此示例不加载模型、不启动训练。

```bash
uv run --locked python - <<'PY'
from pathlib import Path
from PIL import Image
from finetune_data_lab.export import load_trl_dataset, verify_export

package = Path("/srv/controlled/runs/my-run/dataset")
verification = verify_export(package)
print(verification)
if verification["counts"]["train"] == 0:
    raise SystemExit("No training samples in this package")

dataset = load_trl_dataset(package, "train")
row = dataset[0]
assert set(row) == {"prompt", "completion", "images"}
assert row["prompt"][0]["role"] == "user"
assert row["completion"][0]["role"] == "assistant"
assert all(isinstance(image, Image.Image) for image in row["images"])
assert sum(part["type"] == "image" for part in row["prompt"][0]["content"]) == len(row["images"])
for image in row["images"]:
    image.load()
print("Loaded rows:", len(dataset), "first image sizes:", [image.size for image in row["images"]])
PY
```

`load_trl_dataset()` 使用本地 JSONL 行构造 `datasets.Dataset.from_list(...)`，将路径解析到数据包根目录，再以 `datasets.Sequence(datasets.Image())` 转换 `images`，不触发通用 JSON 加载器的下载计数请求。返回的 `datasets.Dataset` 采用 TRL 文档中的视觉对话式 prompt／completion 结构。后续训练仍需在训练环境配置兼容的视觉语言模型、processor、chat template 与 TRL 版本；本项目的 CPU 检查覆盖数据加载和格式，不声称已完成训练。[TRL SFT 官方文档](https://huggingface.co/docs/trl/sft_trainer)

## LLaMA-Factory：ShareGPT 与有序图片

`llamafactory/*.jsonl` 同一记录的表示为：

```json
{
  "conversations": [
    {"from": "human", "value": "<image>What shape is the bright mark?"},
    {"from": "gpt", "value": "The mark is round."}
  ],
  "images": ["images/<sha256>.png"]
}
```

多图问题在用户内容开头放置相同数量的 `<image>`。根目录自动生成的 `dataset_info.json` 含三个独立注册项：`medical_vqa_train`、`medical_vqa_validation` 和 `medical_vqa_test`。训练项精确映射如下：

```json
{
  "medical_vqa_train": {
    "file_name": "llamafactory/train.jsonl",
    "formatting": "sharegpt",
    "columns": {"messages": "conversations", "images": "images"},
    "tags": {
      "role_tag": "from",
      "content_tag": "value",
      "user_tag": "human",
      "assistant_tag": "gpt"
    }
  }
}
```

在 LLaMA-Factory 的模型训练配置中使用：

```yaml
dataset_dir: /srv/controlled/runs/my-run/dataset
media_dir: /srv/controlled/runs/my-run/dataset
dataset: medical_vqa_train
val_size: 0.0
train_on_prompt: false
# 仅当该划分非空时启用：
# eval_dataset: medical_vqa_validation
```

`dataset_dir` 用于查找注册文件和训练 JSONL，`media_dir` 用于解析图片路径；当前官方字段是 `media_dir`。`val_size: 0.0` 保留本项目已完成的来源分组，不在训练阶段重新随机拆分。模型路径、LoRA 参数和视觉模板由训练项目配置。测试集不加入训练集。[官方数据格式](https://github.com/hiyouga/LLaMA-Factory/blob/main/data/README.md)、[官方数据参数](https://github.com/hiyouga/LLaMA-Factory/blob/main/src/llamafactory/hparams/data_args.py)

现有 `hf-finetune-lab` 的 GSM8K／IU X-Ray 专用加载器可能绑定固定字段、版本或提示词。本数据包提供框架级格式兼容；接入这些历史入口需要显式新增数据配置或适配器，不能直接假定它们支持任意新记录。本项目不修改历史训练数据和训练仓库。

## 自动评估与验收来源

真实 Codex 后端通过独立 CLI 调用完成规划、生成和评估；API 后端使用配置的模型端点。文本证据评估与接收图片、问题、答案及有效任务约束的视觉评估分别执行，随后取严格合并结果。视觉评估不接收来源图注／报告。视觉可回答性只由能看到图片的视觉评估器决定；其余关键布尔项取两路交集，问题质量取较低值。原始报告不进入最终训练问题。使用 Codex 时，独立临时工作目录和关闭相关工具减少评估上下文交叉；临时工作目录本身不等同于操作系统文件读取隔离。

评估输入隔离、评估模型不同和独立医学验证是三件不同的事。当前默认通过独立输入的两次调用实现第一项；未显式配置不同模型时，不宣称实现第二项。自动判断及软件格式验收均不能替代第三项。构建报告分别记录工程交付、自动质量检查和训练预处理验收状态；训练收益需要另外的训练实验。

固定材料、模拟模型及 mock subprocess 的测试只证明工程行为。包含 `validation_mode=fixture` 的运行、单元测试中的模拟判断和纯合成图片不得作为真实医学模型验收结果；需要检查 `report.json` 的 `metadata.validation_mode`、`metadata.backend`、`metadata.model_usage` 及真实运行记录。`complete` 表示工程目标完成，不代表专家审阅、临床有效性或医学答案绝对正确。

来源许可证逐条保留，交付包数据卡使用 `license: other`，不会替混合来源重新授予统一许可证。交付的来源文本、图片、模型响应和逐例评估记录应存于受控数据目录，Git 仓库只保存代码、配置与明确标识的合成测试材料。

可选的 Data-Juicer 公共规范化接口可独立复验，命令使用已锁定的 CPU 依赖，包含其初始化所需的 Ray；测试期间禁止子进程自动安装任何额外依赖：

```bash
uv run --locked --extra curation pytest -q tests/test_quality_export.py -k real_data_juicer
```

未安装 `curation` extra 的常规测试将跳过这一项。该集成使用真实 Data-Juicer 代码与明确的合成图文材料，验证文本规范化、原文保留和严格图片设置恢复，不调用医学模型。
