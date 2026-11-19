# 设计草稿：逐图、逐主张的骨病灶多模态问答

状态：**仅设计，尚未实现或验收**。2026-11-01，只读核对当前代码与 `runs/bone-case-topics-v2/`，未联网、调用模型或修改冻结运行。

推荐新增配方 `bone_case_visual_findings_v1` 和独立样本契约，以同病例的两种影像描述病灶部位、骨质改变及周围组织关系。每项观察绑定具体图像和原始图注片段；至少两个模态各有一项具体观察。继续使用现有 Python 编排、来源、后端与训练格式，不扩成通用平台，也不增加临床／病理上下文输入。

## 实际问题与范围

topics-v2 为 5 个来源、10 条候选，接受 3 条、拒绝 7 条，目标 10、状态 partial。以下为既有自动判断记录，不是新的医学复核：

| 实际记录 | 暴露的问题 | 契约必须做到 |
|---|---|---|
| PMC4195949 两条候选 | 分别摘取 XR、CT 图注内的非连续片段，再拼成一个 `evidence_quote`；全局子串检查两次失败，均未进入模型评估 | 多个独立精确 span，各自在自己的图注中核验；不放宽为任意模糊匹配 |
| PMC7781546 XR＋CT 候选 | 文本判断通过；视觉判断不支持把 CT 可见的点状钙化同时归给 XR | XR 与 CT 分成独立主张，各自只看相应图像判断 |
| PMC7781546 CT＋MRI 候选 | MRI 复合图分辨率不足以支持全部细节；实际仍向每次调用附上整例 5 图 | 只传所需图像；未知／看不清的主张不得靠其他主张通过 |
| PMC8493501 两条候选 | 一条增加“更清楚”的比较性判断；另一条有来源支持，但视觉不能核实全部骨膜／皮质细节 | 区分独立观察与比较主张，逐项检查限定语和可见性 |
| PMC6413457 两条接受样本 | 分别问 XR＋CT、CT＋MRI，但两条均携带整例 3 图 | 每个样本有独立图像子集，不默认 `sample.images == record.images` |
| PMC12538768 一条接受样本 | XR 牙根变化与 CT 管壁变化分别有具体观察 | 可作为新配方的工程候选；旧整体通过不能直接升级为逐主张通过 |

当前 `QA` 只有一个 `evidence_quote`；`validate_qa` 检查归一化字符串是否为整个 `record.evidence` 的连续子串。它并非错误，但表达不了非连续引用，也不记录哪句话属于哪张图。相邻完整图注偶尔可以拼接通过，不能据此认为多引用映射已成立。

当前 `process_record` 的生成与视觉评估使用全部 `record.images`，`AcceptedSample` 也继承全部图像。导出与复验明确要求样本图序等于整个来源图序；因此新方案需要独立契约分支，不能只改提示词或悄悄删除多余图片。

冻结依据：`decisions.jsonl` SHA256 `1cd516af74f50e7f177f4d53d5339a3fc066460ac7ba7928119b2daf9891b038`；`records.json` SHA256 `6350bbf59f558250877954348226722523811467f0e3735b088f3dda9a9a59f5`；`result.json` SHA256 `8fa396f2f6f8394f021ffa1f7fd06c3ab1f032c597e30ddbbf4dc1181f9a4cb1`。

## 1. 来源证据块：先建立真实图像归属

保留 `EvidenceRecord` 和 `case_linkage` 原契约。新增可重建的旁路 `FigureEvidenceBlock`，首版只接受当前已通过来源门禁的 figure caption，不加入病例正文、病理段落或讨论：

```text
FigureEvidenceBlock
  id: 内容派生标识
  evidence_id: 原 EvidenceRecord.id
  source_xml_sha256: 原始 XML 字节摘要
  case_linkage_sha256: 原病例关系凭据摘要
  figure_id: 原始 JATS figure ID
  figure_locator, caption_locator: 原始结构定位
  source_image_indices: 原 EvidenceRecord.images 中的零基索引
  modality: XR | CT | MRI，从已核验的 image_bindings 取得
  text: 图注规范文本
  text_sha256: text 的 UTF-8 摘要
  text_policy: caption-whitespace-v1
```

`caption-whitespace-v1` 明确采用现有图注抽取的空白规范方式；它是原始 XML 的可重建文本表示，不是原 XML 字节偏移。必须保留原文 XML、定位与字节摘要，不能只信模型提交的图注。

首版每个候选图只用一个原 figure 文件；一个 figure 含多个无法分别归属的 graphic 文件时，该 figure 不进入本配方，不能把整段图注自动授予每个文件。复合面板仍是一个原文件，不裁剪；引用面板字母时保留原限定并接受可读性检查。

图注本身也可能有确诊、病理、治疗或结局措辞。`evidence_kind=figure_caption` 只说明来源类型，**不证明其中所有文字都可用作视觉监督**。首版只允许具体影像观察；确诊／病理亚型、转移真值、治疗成败和隐含患者事实不可成为主张，即使有原文引用。

## 2. 调用前确定最小图像集合

新增确定性 `ImageBundle`，每个包首版为 **两张原 figure 文件、两个不同模态**。从同一已核验病例按稳定图序枚举，最多两个候选包／病例，复用现有预算与来源组调度；不先把整例图片交给生成器再请求它选择。

```text
ImageBundle
  id, recipe_version, evidence_id
  source_image_indices: [原记录索引 A, 原记录索引 B]
  images: 上述索引选出的有序 ImageRef
  bindings: [{image_index, source_image_index, figure_id, modality, image_sha256}]
  evidence_block_ids: 仅所选图片对应的图注块
```

**唯一索引约定**：主张中的 `image_indices` 是 bundle 内零基索引；`source_image_indices` 才是原记录索引。提示与答案中的“图 1／图 2”由程序将 bundle 索引加一生成，不能直接使用论文 Figure 编号。两种索引的映射写入审计和样本 ID。

来源门禁 `pmc_required_modalities` 与样本要求是不同层次。新增配方项 `sample_required_modalities`，本轮“X线＋CT／MRI”任务显式设为 `[XR]`，同时 `min_observed_modalities=2`。需要 CT＋MRI 任务时，可另设为空列表，仍须满足两个模态；不能用来源中存在但未参与答案的 XR 满足样本约束。旧 PMC6413457 的 CT＋MRI 接受结果保持旧规则解释，不追溯改写。

不据此宣称同次检查或治疗前筛选。主张保留图注中的时间限定；存在明确时间／治疗阶段差异时，不生成无条件合并或疾病进展结论。若业务下一步要求专门的诊断前材料，还需要单独的阶段准入设计。

## 3. 模型输出与持久化契约

建议新增 `ClaimQA`，不向旧 `QA` 添加默认为空的可选字段：

```text
ClaimSpan
  block_id, figure_id
  image_indices: [bundle 内索引]       # v1 长度恰为 1
  start, end: 图注 text 的 Unicode 码点区间 [start, end)
  quote: 必须等于 block.text[start:end]

VisualClaim
  id: bundle 内唯一标识
  image_indices: [bundle 内索引]       # v1 单图、单项观察
  modality: 必须等于该图已核验的模态
  observation: 中文具体观察
  aspect: location | extent | bone_change | margin | cortex |
          periosteal_reaction | extraosseous_component | signal_or_attenuation
  source_spans: 1..2 个 ClaimSpan，来自同一绑定 figure
  qualifiers:
    anatomical_scope, sequence, degree, polarity, uncertainty, temporal_context

ClaimQA
  contract_version: visual-claim-qa-1
  question_template: bone-lesion-by-image-1
  claims: 2..4 个 VisualClaim
  labels: 可选任务标签，不作医学真值

AcceptedClaimSample
  id, evidence_id, split
  recipe_id, recipe_version, bundle_id
  source_image_indices, images
  qa: ClaimQA
  question, answer: 程序渲染结果
  claim_judgments: 按 claim_id 绑定的两路判断
```

模型可以先提交 `block_id + quote`，程序只在该块中找到**唯一**出现位置时填入偏移；多次出现需明确有效偏移，否则拒绝。不在其他图注中搜索替代，不用相似匹配替代精确 span，也不把多个不连续片段粘成一个引用。

`qualifiers` 保留实际原文支持的范围，不能自动补程度词、侧别或阴性。未提及不是阴性，未看清不是不存在。每个 `observation` 应只有一项可判定事实；“边界、皮质、骨膜、水肿均……”须拆为多个主张，超出四项时缩小候选任务。

首版不开放自由生成的额外总结句、病理诊断或“更清楚／更敏感／因此……”比较结论。问题由固定模板按模态和指定评估方面构造；答案按主张顺序渲染为“图 1（X线）：……；图 2（CT）：……”。每个有医学含义的答案分句都必须对应一个主张，避免末尾新增未审计推断。它仍是影像病灶评估任务，不退回部位或模态分类。

后续确需“CT 钙化对应 MRI 信号缺失”等关系时，另加版本化 `cross_image_relation`，要求两个基础观察与明确的关系证据；首版不通过把同一主张挂到两个图像上模拟这一能力。

## 4. 逐项判定及最少调用

结构验证先于付费阶段：

1. 验证病例、原始 XML、图注块、图像索引、figure 关系及摘要；每个引用均为所属块的精确片段。
2. 每个 bundle 图片都须被至少一个主张使用；不得引用未传入图片，也不得附带未使用图片。至少两个模态各有具体病灶观察，要求的 XR 亦须有实际观察。
3. 问题不包含参考图注、病理、确诊、论文标题或答案属性；仅有模板、模态和需要描述的方面。来源原注释／箭头保留，不宣称无提示定位。

**文字路可批量，一次返回逐主张结果**：只允许每项使用绑定 span 及其图注上下文，返回 `claim_id, supported, qualifiers_preserved, visual_observation_only, reason`。主张 ID 必须完整、无重复；缺失项不按通过处理。病例关系与任务范围可另提供已有来源凭据供 `scope_status` 判断；不得因为图注没有病理结论就否认已核验的病例关系，也不得用来源疾病名称替代主张的图像依据。

**视觉路按图片分组调用**：每次只附一张所选原图，以及归属该图的主张；不附其他图片、原文、quote、病例诊断或病理。返回 `claim_id, visible_supported, assessable, qualifiers_consistent, reason`。这样另一张更清晰的 CT 不能替 XR 提供“可见钙化”证据。所有调用仍使用既有 `visual_judge` 角色，但请求缓存必须绑定具体图片及主张集合。

每个双图候选的基线开销为 **1 次生成＋1 次逐项文字评估＋2 次逐图视觉评估**，复用已有后端与预算。无须为每个主张单独启动一次模型；与原来 3 次整例调用相比通常增加一次，但输入图片范围更小，实际用量须测量，不能预设更省。

接受条件由程序计算：

```text
accept = structural_checks
         AND scope_status == pass
         AND all(text_check[claim] == pass AND visual_check[claim] == pass)
         AND observed_modality_count >= 2
         AND sample_required_modalities ⊆ observed_modalities
         AND every_attached_image_has_a_supported_claim
```

一个关键主张失败或不可判断，整条候选拒绝，不能平均分抵消。首版不自动删除失败细节后沿用旧通过票；若以后增加修复，必须生成新候选 ID、重新渲染问题／答案并重验所有受影响判断。先保持流程可解释且有界。

以上仍是模型自动检查，不是独立医学真值。候选答案可见的视觉评估偏差仍存在；“先作答再比对”的额外方法应单独实验，而非将本次结构改进当作已解决。

## 5. 版本、恢复与训练交付

建议新增 **dataset schema 4**：schema 3 已用于原始来源标签监督，不可复用；schema 1／2／3 的读取与审计规则保持原语义。

| 分支 | 样本类型 | 审计 |
|---|---|---|
| schema 2 | 现有 `AcceptedSample` | 原 `AUDIT_SCHEMA_VERSION=1`；单 quote、整例图像规则不变 |
| schema 3 | 现有 `SourceSupervisedSample` | 原来源标签审计不变 |
| schema 4 | 新 `AcceptedClaimSample` | 独立 `CLAIM_AUDIT_SCHEMA_VERSION=1`，不可伪造旧整体判断 |

schema 4 的审计至少绑定：task／recipe／contract／prompt 版本；源 XML、case linkage、证据块摘要；原索引→bundle 索引映射；所选图像字节与像素摘要；每个 claim、span、两路结果及模型身份；渲染器版本和最终 question／answer 摘要。以独立新运行执行，恢复指纹加入这些新版本。进度键改为 bundle ID＋候选内容摘要，不再仅按 EvidenceRecord.id 恢复。旧模型响应不得补写缺失逐主张票后当作新版缓存。

交付仍采用现有 TRL prompt/completion 和 LLaMA-Factory sharegpt 格式，输入为所选图片＋渲染问题。证据、病理、来源标题与判断只在审计旁路；训练 completion 为渲染答案。**schema 4 才允许** `sample.images` 为来源图片的确定有序子集，并严格验证 `source_image_indices`；schema 2 继续验证全图一致。

为独立重建 span，schema 4 包保留涉及的原始 XML 到 `source_documents/{sha256}.xml` 并列入 manifest，附可重建的证据块索引。病例所有原图仍可作为旁路来源资产保存，但训练图像计数只统计样本实际引用的子集。校验时从源 XML 重建 caption，不能仅接受重写摘要后的派生 quote；内部摘要仍不是外部出版社身份的独立证明。

建议实现入口保持小：

```python
build_figure_blocks(record: EvidenceRecord, article_xml: bytes) -> list[FigureEvidenceBlock]
plan_image_bundles(record, blocks, recipe) -> list[ImageBundle]
validate_claim_qa(bundle, blocks, candidate: ClaimQA) -> list[Issue]
process_claim_bundle(bundle, blocks, task, settings, runner, progress_path) -> ClaimDecision
render_claim_qa(bundle, candidate: ClaimQA) -> tuple[str, str]
```

`pipeline` 按明确配方分支调用；`export_dataset`／`verify_export` 增加 schema 4 分支。无需替换现有 `EvidenceRecord`、来源连接器、推理服务或训练框架。

## 6. 最小验收顺序

先做合成回归：两个非连续 quote 正确各自匹配；错 figure／错图序／错模态／重复或越界 span 拦截；正文病理不进入 caption 证据块；任一主张失败导致整条拒绝；缺一模态观察、装饰图、额外总结句均拒绝；删除或篡改原文后不得仅靠重算派生摘要通过。

再用冻结 topics-v2 做离线结构回放：PMC4195949 两条只能证明原始片段可分别定位，不能追认视觉通过；PMC7781546 的 XR 钙化主张仍须独立检查；旧接受样本转换后先标为 **未按新规则评估**。原 schema 2 包的验收结果、manifest 和缓存一律不改。

随后执行显式预算内的新配方小样本运行，逐条报告每模态观察、逐主张淘汰原因、真正附图数、调用／tokens。两个训练框架必须用真实预处理检查所选图序、图像标记、答案边界和截断，不能仅用 JSON 或 Pillow 加载代替。

独立质量回归需使用未参与规则开发的病例原始参考；对模态归属、限定语、非连续证据、答案泄漏构造可确定错误的反例。报告来源病例组和主张分母，不把 5 例开发材料叫作独立医学基准。形式上每模态有一条观察只能证明证据覆盖，**不能单凭这一点宣称已经证明非冗余跨模态推理、诊断收益或训练收益**；需要额外消融和独立评估。
