# 骨肿瘤影像报告生成数据获取

目标为 1,000 次检查包。一次检查包含报告覆盖的完整影像序列与同次检查原报告。按匿名患者编号划分训练、验证和测试。病理结论、图注和病例问答可追溯至相应来源，均不计入原报告配对数。

首批已下载 72 次 PET/CT 检查、144 个源体数据，原件占 5,786,989,462 字节。59 次检查通过可复现筛选并实现中文原报告配对，其中训练 49、验证 5、测试 5。10 次因骨转移表述不明确隔离，3 次因依赖既往对照片隔离。全部体数据通过源成员完整性校验，已发布清单通过原报告逐字一致、患者分组和 JSONL 加载复验。原发骨肿瘤的完整配对目前为 0 次。本批为单中心、原报告骨转移富集子集，三维训练预处理与独立医学复核待验收。 [数据卡](../../../../datasets/bone_tumor/releases/petwb-bone-rrg-v1/DATA_CARD.md) · [验收回执](../../../../datasets/bone_tumor/releases/petwb-bone-rrg-v1.validation.json)

公开来源续批 v2 增加 8 次检查，原报告明确给出股骨、椎体、骶骨、肱骨、棘突或肋骨转移。另有 3 次解剖部位关键词命中因疑似而隔离。v2 复用 v1 原件并冻结原划分，累计 67 次合格配对，训练 57、验证 5、测试 5。两个保留分区文件与 v1 字节一致，共校验 160 个三维体文件。新增影像原件约 0.68 GB。 [v2 数据卡](../../../../datasets/bone_tumor/releases/petwb-bone-rrg-v2/DATA_CARD.md) · [v2 验收回执](../../../../datasets/bone_tumor/releases/petwb-bone-rrg-v2.validation.json)

## 已有公开来源

- PETWB-REP 的 v2 包含去标识 PET、CT 原始体数据及匿名检查号，v3 提供修复后的中文原报告。按原报告结论中的骨转移表述筛选，保留原文和双模态原件，以独立骨转移子集发布。发布清单给出下载、隔离、划分和工程验证的实际结果。训练端需接入三维体数据。定量 SUV 报告需要进一步核实发布者提供的 SUVbw 派生体数据及其与模型输入的对应关系。[影像与元数据](https://zenodo.org/records/18670487) · [中文原报告](https://zenodo.org/records/19649618)
- ViMed-PET 的六套公开压缩分卷已逐份读取全部 2,757 份报告。排除官方医学测试的 80 个来源组后，通过混合语种规则发现 52 个较明确的骨转移术语候选。进一步核实骨部位与转移的关联，隔离 13 个表述不充分的检查，下载并复验其余 39 次检查的 78 个 PET、CT 源体文件。配对体文件占 7.37 GB，传输选中的压缩成员约 2.87 GB。仅提取原报告所见和印象，候选按 CC BY-NC-SA 4.0 的非商业研究用途保存。当前跨年份患者映射及三维预处理待核实。[作者论文](https://papers.nips.cc/paper_files/paper/2025/hash/a9f5ebadfbf7b6b10d685c385713b35a-Abstract-Datasets_and_Benchmarks_Track.html) · [发布入口](https://huggingface.co/datasets/dacthai2807/ViMed-PET) · [候选数据卡](../../../../datasets/bone_tumor/candidates/vimed-pet-bone-metastasis-research-v1/DATA_CARD.md) · [验收回执](../../../../datasets/bone_tumor/candidates/vimed-pet-bone-metastasis-research-v1.validation.json)
- VietPET-RoI 的 600 行是 200 位患者的分区域样本，覆盖六种其他原发肿瘤。AutoPET-RG-Lym 的 135 例是作者请专科医生重新撰写结构化报告的淋巴瘤基准。两者按各自的范围与许可另行统计。 [VietPET-RoI](https://aclanthology.org/2026.acl-long.903/) · [AutoPET-RG-Lym](https://huggingface.co/datasets/jwppku/AutoPET-RG-Lym)
- 公开骨肉瘤纵向档案的 136 次检查来自一位患者。网页中部分检查附有印象，完整的同次原报告尚待核实。现有 BTXRD 和 PMC 诊断包提供标签或病例文章，分别用于定位、分类和病例诊断任务。[骨肉瘤纵向影像档案](https://osteosarc.com/imaging/dicom/) · [BTXRD 数据论文](https://doi.org/10.1038/s41597-024-04311-y)

### CancerVerse CT

CancerVerse 3.5.1 的公开索引可匿名下载。该版本的 24,422 个 CT 体文件来自 22,344 次检查、14,599 位来源患者。通过匿名检查号关联同次检查的所有已发布期相和报告，通过 LFS SHA256 验证原始体文件。报告按发布者提供的去标识版本保存，各中心的医院原始语言版和翻译过程尚未核实。发布者尚未公开 MICCAI 评估的官方划分，项目采用按来源患者分组的本地划分。源数据按 CC BY-NC-ND 4.0 用于本机非商业测试和自研，衍生包限于本地使用。[发布者数据页](https://huggingface.co/datasets/BodyMaps/CancerVerse) · [官方划分说明](https://huggingface.co/datasets/BodyMaps/CancerVerse/discussions/7) · [许可全文](https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode.en)

原发骨病灶优先保留本次影像明确描述的软骨肉瘤、软骨类良性病灶和单列的椎体血管瘤。42 次检查出现软骨或骨肿瘤名称等关键词，后续依据报告核对病例和病灶范围。骨转移从 2,734 次关键词命中检查中找到 608 次具有明确部位证据且未被疑似规则拦截的报告，其中 67 次通过本次影像筛选，541 次含既往检查比较。首轮采用较宽筛选的 564 次比较检查中，通过来源日期和患者编号只找到 1 次可唯一关联的既往检查，仍需确认对照协议。另发现 42 次报告明确写出无骨转移且无既往比较依赖的检查，可作为后续独立阴性参考候选。上述筛查数据均按检查号计数。[数据论文](https://papers.miccai.org/miccai-2026/paper/0562_paper.pdf) · [版本去标识说明](https://huggingface.co/datasets/BodyMaps/CancerVerse/discussions/8)

实际获得 135 次检查、140 个 CT 体文件，共 19.55 GB。原发病灶 69 次包含软骨肉瘤 1 次、内生软骨瘤 3 次、骨软骨瘤 1 次及椎体血管瘤 64 次。原发的本次检查划分为训练 54、验证 8、测试 4，另有 3 次比较候选。骨转移 66 次的划分为训练 59、验证 1、测试 6。体文件摘要、发布者报告文本、同检期相及来源患者分组已独立复验。两批数据放在共享候选目录中，数据目录权限为 0700。三维训练预处理与独立医学复核待验收。[原发与骨转移验收](../../../../datasets/bone_tumor/candidates/cancerverse-bone-nc-v1.validation.json) · [椎体血管瘤验收](../../../../datasets/bone_tumor/candidates/cancerverse-vertebral-hemangioma-nc-v1.validation.json)

续批 `cancerverse-primary-bone-addon-nc-v1` 完成 13 次检查的原报告配对与 13 个 CT 体文件下载，占 1,532,900,786 字节。9 次椎体血管瘤进入划分，其中 7 次训练、2 次扩展测试。另有 4 次待核候选，包括 2 次椎体血管瘤和 2 次骨内脂肪瘤。它们形成两组，组内报告仅有日期差异，来源患者标识各不相同，检查关联还不能确认为独立。日期规范化仅用于筛查，报告原文逐字保存。新批与两批父资产的检查号、来源患者和 CT 文件摘要均无重复。原冻结分区文件按父资产摘要复核通过。[续批清单](../../../../datasets/bone_tumor/candidates/cancerverse-primary-bone-addon-nc-v1/manifest.json) · [续批验收](../../../../datasets/bone_tumor/candidates/cancerverse-primary-bone-addon-nc-v1.validation.json)

累计已收集原发病灶 82 次，其中 75 次进入本次检查划分，分别为训练 61、验证 8、测试 6，距 1,000 次目标尚差 925 次。7 次仍列为研究候选，包括 3 次依赖既往检查和本轮 4 次身份待核。进入划分的恶性原发检查仍只有 1 次。三维训练预处理与独立医学复核待验收。骨转移数据沿用原清单统计。

续批可在 `finetune-data-lab` 目录重现。使用新的运行路径和新的发布路径，两批父资产须位于发布路径的同级目录。中断时沿用本次运行路径复核筛选指纹，已完成的 CT 经摘要校验后复用。下载前通过官方匿名文件索引核对文件字节数，首批上限为 2 GB。

```bash
.venv/bin/python scripts/build_public_cancerverse_bone.py \
  --source-metadata runs/cancerverse-bone-source-v1/CancerVerse_dataset_metadata.csv \
  --run runs/cancerverse-primary-bone-addon-nc-v1-replay \
  --publish ../datasets/bone_tumor/candidates/cancerverse-primary-bone-addon-nc-v1-replay \
  --primary-addon --download-limit-gb 2 --workers 8 --native-hub
```

从 `finetune-data-lab` 运行下方命令可以重现实验。每次构建使用独立运行目录和新发布路径。下载使用 ZIP 范围请求，按检查保存校验回执，中断后可在原运行目录续传。提交到共享目录前会复核每项已下载检查的文件名、源 CRC32、NIfTI 体素长度与本地 SHA256。结果清单中的 `status=partial` 记录 1,000 检查目标的缺口。

```bash
.venv/bin/python scripts/build_petwb_bone_rrg.py \
  --run runs/petwb-bone-rrg-v1 \
  --publish ../datasets/bone_tumor/releases/petwb-bone-rrg-v1 \
  --workers 16
```

## 原发恶性病例与其他模态的续查

本轮继续核对可匿名获取的来源，要求原发骨病灶、完整发布影像及同次临床原报告同时具备。公开影像或带报告的通用骨关节队列仍可提供后续线索。没有第二个来源同时通过这三项预检，本轮没有从下列队列试采影像。

| 来源 | 核验结果 |
|---|---|
| RSNA 膝关节 MRI 挑战 | 主办方公布了大规模膝 MRI 与临床报告配对，数据入口为 Kaggle。已公开的目标覆盖常见膝关节异常，骨肿瘤类型、数量与匿名可下载性尚未核实。 [主办方说明](https://www.rsna.org/media/press/2026/2669) · [数据入口](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection/data) |
| Osteosarcoma Explorer | 发布目录描述 10 位高等级骨肉瘤患者的多序列术前 MRI 及病理切片，未列同次临床放射学原报告。 [发布目录](https://datacommons.swmed.edu/cce/ose/downloads.php) |
| 骨肉瘤纵向公开 DICOM 档案 | 覆盖一位患者的 CT、MRI、PET/CT 与 X 光。部分条目显示临床摘要或印象，未找到可配对的完整临床放射学原报告。 [影像清单](https://osteosarc.com/imaging/dicom/) |
| MosaicMRI 与 MURA | MosaicMRI 的文件说明列出肌骨重建数据和采集标签，下载需申请。Stanford MURA 发布的是带正常／异常标签的肌骨平片。两处均未核实有符合本项目的同次骨肿瘤原报告。 [MosaicMRI](https://www.mosaicmri.ai/) · [MURA](https://aimi.stanford.edu/datasets/mura-msk-xrays) |

## 原发骨肿瘤的申请入口

| 来源 | 公开证据 | 需数据持有方确认 |
|---|---|---|
| 广西大学六中心原发骨肿瘤影像库 | 2,127 份病例，涵盖 X 线、CT、MRI。可通过单位公布的邮箱 qingfeng@gxu.edu.cn 联系陈庆锋教授。 | 按模态统计可导出的同次中文原报告，确认可共享中心、匿名患者标识以及数据使用条件。 [论文](https://www.lcfsxzz.com/CN/Y2024/V43/I10/1782) · [机构联系信息](https://prof.gxu.edu.cn/teacherDetails/b18a820e-00d4-4768-8515-af37125f0b02) |
| Graz 膝及肩部软骨性肿瘤 MRI | 膝部 651 位患者，肩部 93 位患者，研究用同次原报告与影像核对。膝部论文提供通讯作者 Maria Anna Smolle 及合理申请入口。 | 原报告和完整 MRI 可否获批、两队列患者去重、报告语言和授权范围。 [膝部](https://link.springer.com/article/10.1186/s40644-023-00572-9) · [肩部](https://pmc.ncbi.nlm.nih.gov/articles/PMC10661778/) |
| 五中心原发骨肿瘤平片队列 | 1,356 位患者，2,899 张平片，可向通讯作者合理申请。 | PACS 原报告是否仍能按原始检查号配对，各中心患者重叠和使用范围。 [原始论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC7689511/) |
| 韩国 SNUH-BoneTumor | 19,757 张解剖裁剪平片，用于分类训练。作者注明可合理申请。 | 需全幅检查、临床原报告和患者映射。裁剪图像数无法直接换算成报告数。 [论文](https://www.nature.com/articles/s41746-026-02826-9) |

首批请求 10～20 次检查样例，以及不含直接标识符的全量配对概况。字段包括匿名患者编号、匿名检查编号、模态、序列或投照、影像字节数、报告语言、报告可用状态、检查阶段和来源中心。原报告优先提供所见及印象。后续目标按合格检查数计算，模型验证按患者整体划分，有可用中心时保留来源独立测试。

### 广西队列联系稿

主题：申请原发性骨肿瘤影像与原报告配对数据，用于非商业研究

陈庆锋教授您好：

我是 Beijing Xinglv Technology Co., Ltd. 算法部的 Yudong Wang。我们正在研究骨肿瘤影像报告生成，希望依据您团队发表的六中心数据研究，了解是否可以申请用于非商业研究的去标识同次检查影像及放射科原报告。

我们希望先了解各中心、各模态可配对的检查数量，以及能够提供的报告语言和字段。如果条件允许，拟先获取 10～20 次去标识的完整检查及对应原报告，核验序列、检查配对、患者划分和数据体积。可使用已有 PACS/RIS 导出，无需新增标注。若样例核验通过，再按您方数据协议申请用于模型微调及独立验证的后续批次。

烦请告知数据申请流程、机构或伦理文件要求以及贵方建议的合作方式。我们愿按您方要求限制访问和使用范围，保留来源署名，并提供数据完整性核验结果。

Yudong Wang  
Beijing Xinglv Technology Co., Ltd. / 算法部  
yudongwang117@starxmate.com

### Graz 队列联系稿

Subject: Research access inquiry for paired MRI and original reports on cartilaginous bone tumors

Dear Dr. Smolle,

I am Yudong Wang from the Algorithms Department at Beijing Xinglv Technology Co., Ltd. We are preparing a non-commercial research study on radiology report generation for bone tumors. Your knee and shoulder MRI studies on enchondromas and atypical cartilaginous tumors appear relevant because the study used paired clinical reports and MRI examinations.

Could you advise whether the institution would consider providing de-identified original reports and complete corresponding MRI sequences under a data use agreement? We would first request aggregate availability and, if permitted, a pilot of 10–20 examinations with anonymized patient and study identifiers. Existing clinical reports are sufficient for the pilot. The intended scope is model fine-tuning and patient-disjoint evaluation for research.

Please let us know the appropriate application route, including any collaboration, ethics, or data governance requirements. We would follow the institution’s access, attribution, and use conditions.

Kind regards,  
Yudong Wang  
Beijing Xinglv Technology Co., Ltd. / Algorithms Department  
yudongwang117@starxmate.com
