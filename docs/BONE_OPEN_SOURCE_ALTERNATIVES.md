# 骨肿瘤相关公开来源：替代申请渠道的使用建议

核验日期：2026-11-04。可以继续使用其他来源，**Rambam 申请不应成为公开数据建设的唯一前置条件**。现有 BTXRD 千条来源监督训练包保持冻结；以下是新的任务子集候选，不把不同患者的影像拼成同病例多模态，也不把 CT／病理标签移植为 X 光诊断真值。本轮只取得或复核元数据，没有新增训练图、模型调用或训练。

## 来源排序与可用范围

| 建议 | 来源与官方入口 | 可支持的任务 | 获取状态与边界 |
| --- | --- | --- | --- |
| **第一优先：先做 CT 小样本接入** | [Spine-Mets-CT-SEG](https://www.cancerimagingarchive.net/collection/spine-mets-ct-seg/) | 脊柱 CT 的椎体来源类别、可见病灶与空间参考；55 位来源患者。 | 官方公开 TCIA 下载路径，CC BY 4.0。本轮实际取到临床表、序列 digest 和下载 manifest，患者关联一致；影像和 SEG 内容尚未下载验证。整椎体分割不能当精确肿瘤轮廓。 |
| 第二优先：骨 CT 病灶分割扩展 | [ULS23 Part 1](https://zenodo.org/records/10035161) | 744 个骨 CT 病灶 VOI 的原始分割监督。 | Zenodo 公开影像入口，标注由官方挑战仓储提供；744 是病灶数，不是患者数。CC BY-NC-SA 4.0，须结合实际使用范围核对条件；骨病灶不自动等于原发骨肉瘤。15.9 GB 分卷包不作为首轮整包下载。 |
| 病理独立子集 | [Osteosarcoma-Tumor-Assessment](https://www.cancerimagingarchive.net/collection/osteosarcoma-tumor-assessment/) | 骨肉瘤组织图块的已有分类参考。 | TCIA 公布 1,144 图块／4 位患者，CC BY 3.0，有公开 Aspera／PathDB 入口。本轮实际 CSV 复核为四个原标签；没有取图或确认逐图患者映射。不是 1,144 位患者或同病例 XR＋病理。 |
| 后续 CT 正例扩展 | [Spinal-Multiple-Myeloma-SEG](https://www.cancerimagingarchive.net/collection/spinal-multiple-myeloma-seg/) | 脊柱骨髓瘤溶骨病灶分割与多重建 CT。 | 来源公布 67 患者、72 次 CT、CC BY 4.0 和公开下载路径；该队列排除了无脊柱溶骨病灶者，不能从空切片／mask 造阴性。原片尚未取得，不先下载约304 GB全集。 |

上述公开页面没有要求先向 Rambam 发邮件，但本轮没有把“公开入口存在”写成“影像已成功下载／可直接训练”。来源声明与本地实际取得内容在[TCIA 核查](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-alternative-source-selection-v2/tcia-review.json)及[CT 来源核查](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-alternative-source-selection-v2/ct-mri-review.json)分别保留。

## Spine-Mets 的实际新证据

本轮直接从官方读取[临床 XLSX](https://www.cancerimagingarchive.net/wp-content/uploads/Spine-Mets-CT-SEG_Clinical.xlsx)、[序列 digest](https://www.cancerimagingarchive.net/wp-content/uploads/Spine-Mets-CT-SEG_v1_2024-nbia-digest.xlsx)和[下载 manifest](https://www.cancerimagingarchive.net/wp-content/uploads/Spine-Mets-CT-SEG_v1_2024.tcia)，不是只引用论文样本数：

- 临床表 55 个唯一 Case，字典明确 Case 是 Patient ID；与 digest 的 55 个 Patient ID 完全一致。
- digest 有 55 个 CT＋55 个 SEG、55 个 StudyUID、110 个 SeriesUID；每位患者恰有一个 CT 和一个 SEG、属于同一 StudyUID。manifest 恰好覆盖这 110 个唯一序列。
- **9 位来源患者的 `Vertebrae with Lesions` 明确写着 `No lesions observed`**，不是根据空白 I／J／K、空 mask 或没有框推断；同一行未列出相冲突的分型或备注。这些患者仍有原发癌症背景。
- 因此应保留为“来源报告未观察到脊柱病灶”的 **CT 候选**，不能称患者无癌、全身无骨病灶、已验证的临床阴性，亦不能补作 X 光测试样本。CT 覆盖范围、治疗阶段、SEG 内部引用及原始监督含义尚待原件核验。

最小的上述候选在 digest 中列出 CT＋SEG 共 **195,270,682 bytes（约186.2 MiB）**。这是元数据声明的原件总量；本轮没有下载，也没有证明 SEG 内部确实引用该 CT／逐层 SOP。下一轮可以先选固定候选核验原件，不必下载20 GB全集。完整独立原件表格复算见[审计记录](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-alternative-source-selection-v2/spine-independent-audit.json)。

## 两个不能只看简介的候选

**Pelvic Bone Tumour CT：先不列作首选。** [旧开放版本6426349](https://zenodo.org/records/6426349)仍列有约1.85 GB归档及 CC BY 4.0；但官方 latest 指向[6459842](https://zenodo.org/records/6459842)，该版本 API 实际返回 `restricted`、空文件列表且未给许可字段。不能把旧版开放状态转述为最新版可直接取用；原患者映射和标注依据也未验收。此判断不抹除旧版事实，不绕过最新版的访问限制。

**骨肉瘤病理标签：保留混合类。** [官方 CSV](https://www.cancerimagingarchive.net/wp-content/uploads/ML_Features_1144.csv)实际 1,144 行：`Non-Tumor` 536、`Non-Viable-Tumor` 263、`Viable` 292、`viable: non-viable` 53。后53行不应按网页三类汇总直接变成纯活肿瘤。网页的4位患者也不能仅凭文件名前缀重建可靠逐图患者映射。

## 与当前项目的衔接

推荐保留 BTXRD 的 XR 训练路线，另起版本化的 Spine-Mets CT 任务：**先核对原临床标签及患者关系 → 固定患者整体 → 有界取得一到两位患者的完整所需 CT／SEG → 检查方向、层面、间距和内部引用 → 派生可追溯二维图像／任务参考**。不能因元数据匹配就跳过原件空间验证，或从临床备注生成图像未能支持的结论。

现有预算、缓存、身份／重复检查和空间核验方法可复用；当前并没有通用 DICOM／SEG 生产适配器。新任务要按真实格式最小接入，保留旧 schema 7、旧来源与缓存语义。公开 CT 和病理子集可推进多模态医疗数据准备，但原发骨肿瘤 XR 的独立正负评估、同患者 XR＋CT/MRI 配对及训练收益仍需各自证明。

本轮没有补写医学标签或修改既有数据。Rambam 申请作为并行可选线索保留，已给出的发送授权仍有效；本次来源检索没有发送邮件或接受新访问协议。
