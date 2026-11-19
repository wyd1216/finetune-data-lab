# 骨肿瘤任务：来源调研与监督信号选择

核验日期：2026-11-01。以下将原始发布事实与本项目建议分开；检索结果不是已下载、已验收数据量。

## 首批选择

**先接入 BTXRD 原始发布，复用既有标注，构建“X-ray＋问题文本”的骨病变分类／定位监督。** 它能检验自动获取、字段适配、证据保真和训练包交付；还不能代表同一患者 X-ray、CT、MRI、病理联合评估的完整任务。对具体病例的分期、治疗、预后及自由影像报告，不从有限分类标签扩写。

| 优先级 | 原始来源及已核实事实 | 本项目用途与边界 |
|---|---|---|
| 1：首批 | [BTXRD 数据 DOI](https://doi.org/10.6084/m9.figshare.27865398.v1)：JPEG、图像级标签、LabelMe JSON；[原始论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11739492/) 报告 3,746 图像（正常 1,879、良性 1,525、恶性 342）。 | 来源标注约束的分类与定位问答。不能将图像数称为患者数；没有同患者 CT/MRI 配对或完整报告。 |
| 2：CT 扩展 | [BSTT_CT 原始论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13672288/) 报告骨与软组织肿瘤肺转移：59 患者、61 CT 扫描、779 结节；[Zenodo 18862454](https://zenodo.org/records/18862454) 提供 MHD/RAW、注释及预处理 NumPy，CC BY 4.0。 | 适合后续肺转移检测／定位；须新增体数据、空间坐标和患者关联验收。不能用结节标签生成原发骨肿瘤分型，也不能按切片随机划分。 |
| 3：病理扩展 | [TCIA Osteosarcoma-Tumor-Assessment](https://www.cancerimagingarchive.net/collection/osteosarcoma-tumor-assessment/)：1,144 张 1024×1024 JPG tile、4 位患者、CC BY 3.0；标签为非肿瘤、活肿瘤、坏死，每图由一位病理专家标注。官方图像入口标示 Aspera；CSV 有独立下载。 | 适合独立的病理组织分类任务。保留患者／切片分组；先核验公开文件能否恢复映射。不能把它与 BTXRD 拼成同患者多模态病例，也不能由单个 tile 推导患者级坏死率。 |
| 4：转移性骨病变扩展 | [TCIA Spine-Mets-CT-SEG](https://www.cancerimagingarchive.net/collection/spine-mets-ct-seg/)：55 患者、CT/DICOM-SEG、临床 XLSX、20.36 GB、CC BY 4.0；有椎体分割及正常／溶骨／成骨／混合分类。 | 可复用患者和椎体级参考；需验证临床表与影像、SEG 空间对应。其任务是脊柱转移瘤，不可直接当原发骨肿瘤标签。 |
| 补充：文献图文 | [PMC 开发接口](https://pmc.ncbi.nlm.nih.gov/tools/developers/) 支持程序化获取开放子集。 | 用于有明确图文配对的补充问答。逐文检查许可、图注、正文病例对应、多面板及重复图片；“图注提及某病”不等同该图全部区域均有病灶，也不等同单图可确诊。 |

## BTXRD 原始包可复现入口

以下来自本次直接请求 [Figshare 官方 API](https://api.figshare.com/v2/articles/27865398)，不依赖转存站说明：

```yaml
article_id: 27865398
version: 1
doi: 10.6084/m9.figshare.27865398.v1
published_date: 2024-11-20T13:15:24Z
license: CC BY 4.0
license_url: https://creativecommons.org/licenses/by/4.0/
file_id: 50653575
file_name: BTXRD.zip
download_url: https://ndownloader.figshare.com/files/50653575
size_bytes: 840474929
computed_md5: 59132a5036d030580ccade8add8f13df
```

下载器应保存原始 API 快照、校验压缩包大小与 MD5，并另存 SHA256。解包后以实际文件结构验证表格、图像和注释的对应关系；论文写 `dataset.csv`，不能据此写死压缩包内表格后缀。

数据记录许可与论文文本许可是不同对象。当前 [HF 转存页](https://huggingface.co/datasets/MedOtter/BTXRD) 同时出现 CC BY-NC-ND 和 CC BY 的表述；优先使用原始托管记录，保留原始来源和署名。该记录混合来源的逐图权利链未在本次逐项审计，不能把 API 许可字段扩大解释为所有上游材料均已独立审计。

## 来源标注与分组的真实含义

原始论文说明：`center=1` 合并三家中国医院；`center=2` 为 Radiopaedia，`center=3` 为 MedPix。医院病例依据病理或两位放射专家判断，未给每图列出确诊方式；作者承认部分病例缺少病理信息。同一病灶可能有不同投照。论文表格未提供患者／病灶 ID，技术验证采用图像随机 8:2 划分。[原始论文及字段表](https://pmc.ncbi.nlm.nih.gov/articles/PMC11739492/)

由这些事实导出的项目约束：

- `image_id` 只作来源记录 ID；不得伪造 `patient_id`，也不得用年龄／性别拼成患者 ID。
- 先保留来源标注原值，再做有版本的规范映射；不把每条类别标签宣称为病理真值。
- 原始类别、框和多边形是监督证据；生成模型可以改写任务表达，不能增加源文件没有的侧别、征象、恶性程度、分期或处理建议。
- 保留原始细分类别拼写，尤其含糊类别及 `other bt`／`other mt`；没有明确依据的中文医学名映射应保持原文并标记待规范化。
- 没有可靠患者／病灶映射时，首批推荐只交付 `train`，验证／测试为空并披露缺口。若以后按来源中心隔离，必须写明实际粒度及跨公共来源重叠风险，不能称患者级验证。
- 字节／规范化像素重复必须合组；感知近重复只能生成审计候选，不能单独证明同患者或替代多视图病例关联。

## 后续模态接入判断

本次检索没有核实到能直接下载并保持同病例 X-ray＋CT＋MRI＋报告配对的原发骨肿瘤开放包。这是本次核验范围的缺口，不是“不存在”的断言。用户目标应拆成可验证任务配方，逐步接入；不为满足“多模态”字样拼接不同患者。

[QIN-SARCOMA](https://www.cancerimagingarchive.net/collection/qin-sarcoma/) 是 15 名软组织肉瘤患者的纵向 DCE-MRI，当前页面注明 2026 年 4 月转为公开、CC BY 4.0；它可作为 MRI 工程参考，但不是原发骨肿瘤训练主来源。[CPTAC-SAR](https://www.cancerimagingarchive.net/collection/cptac-sar/) 有跨组学患者 ID 语义，但当前各版本影像数量不同，具体骨原发病例范围仍需核验，不能采用第三方索引数字直接下载并贴骨肿瘤标签。

BSTT_CT 的 [官方元数据 API](https://zenodo.org/api/records/18862454) 本次显示：`Image.zip` 6,848,782,253 bytes、`Preprocessed.zip` 448,166,247 bytes、`Annotation.zip` 253,732 bytes、`Annotation.csv` 80,280 bytes、`Segment.zip` 21,389,285 bytes。先读取小型注释／病例映射，再决定有界下载量。此处尚未执行体数据下载或转换验收。

## 对流水线迭代的建议

本次最有价值的增量是**结构化原始标注复用路径**：获取原始包 → 检查标签／配对 → 保存 source annotations → 由可验证规则构建任务问答 → 分开记录可选 AI 改写与评估。应使没有报告、但有可靠参考标签的来源也能进入流水线，避免强迫模型先虚构报告。

验收分别披露：下载与结构验证、标签一致性、划分隔离粒度、模型是否实际调用、框架预处理结果以及任务覆盖缺口。规则一致性不是独立医学验证；当前任务成果不得据此声称已证明诊断效能或微调收益。
