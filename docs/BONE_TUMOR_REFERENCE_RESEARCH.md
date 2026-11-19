# 骨肿瘤任务的独立参考材料核验

核验日期：2026-11-01。此文记录原始来源、实际文件检查与项目判断；不把检索命中或下载成功当作医学验收。原始影像、注释和逐条检查结果留在 `runs/bone-reference-discovery-v1/`，不提交 Git。

## 本轮结论

尚未核实可直接投入使用、许可明确且能证明与 BTXRD 病例独立的外部骨肿瘤 X-ray 良恶性参考集。不能拿同一来源随机拆图，或拿病理／肺转移检测结果代替该项验收。

已取得 **BSTT_CT 的一个原始 CT 序列及既有结节标注**，并通过影像—标注空间对应检查。它是下一步“外部参考、CT 肺结节定位”的实际工程材料。其临床范围为骨与软组织肿瘤患者的肺转移病灶，与原发骨病变良恶性分类是不同任务。

推荐分别维护：

- **原发骨病变 X-ray 独立质量基准：仍未验收。** 继续寻找参考集或可靠病例对应，不能为交付基准而降低来源要求。
- **FracAtlas 外部解剖／投照回归：优先接入。** 原始 CSV 明确提供这两类参考，但疾病域为骨折；不能把该项通过写成骨肿瘤诊断通过。固定版本的文件配对差异须先处理，见下文。
- **BSTT_CT 外部参考定位基准：已取得一个序列，待接入可复现派生、反例构造及实际评估。** 冻结整来源为 evaluation-only；单序列结果只能说明该小样本上的行为。
- **BTXRD 来源标签配方：来源监督保真与一致性测试。** 不是外部医学准确性评估。

## 1. BSTT_CT：有界获取并验证了原始参考

原始来源：[Zenodo 18862454](https://zenodo.org/records/18862454)，[官方元数据 API](https://zenodo.org/api/records/18862454)，[论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13672288/)。Zenodo 数据许可为 **CC BY 4.0**；论文自身许可不同，不能混用。

论文说明病例来自 West China Hospital，标注经历临床指导、标注人员训练及复核。它提供结节检测／分割监督；不能据此为未标区域创造临床阴性标签，也不证明单张 CT 图能鉴别原发骨肿瘤。

本轮直接读取官方元数据／文件得到：

| 文件 | 原始大小（bytes） | 已核实结构 |
|---|---:|---|
| `Image.zip` | 6,848,782,253 | 61 对 MHD／RAW，ZIP64 部分条目 |
| `Annotation.csv` | 80,280 | 779 行、61 个 seriesuid；`coordX/Y/Z`、`diameter_mm` |
| `Annotation.zip` | 253,732 | 61 个 `.seg.nrrd` |
| `Preprocessed.zip` | 448,166,247 | 61 组，每组 clean／extendbox／label／mask／origin／spacing NumPy 文件 |
| `Segment.zip` | 21,389,285 | 本轮未下载；不是本次原始结节标注输入 |

`Image.zip` 与 `Preprocessed.zip` 的官方文件端点实测支持 HTTP `Range`，返回 `206` 和完整 `Content-Range`。由 ZIP 目录选择单个条目，可避免整包下载。

本次选择最小压缩 RAW 条目，**不是按模型表现选择病例**：

```text
record: 18862454
series: 1.2.826.0.1.3680043.8.498.91674753145878773980699548468667059554
image endpoint: https://zenodo.org/api/records/18862454/files/Image.zip/content
raw compressed bytes: 20,759,302
raw uncompressed bytes: 34,078,720
dimensions xyz: 512, 512, 65
spacing xyz mm: 0.746094, 0.746094, 5
```

获取脚本总下载量 **21,116,290 bytes**，上限 100 MB。保存元数据快照、HTTP 范围／摘要、ZIP 成员 CRC32 和落盘 SHA256。两个注释文件还核验了官方 MD5；**未下载完整 Image.zip，故没有声称原始整包 MD5 已验证**。

`geometry-audit.json` 证明本序列的 MHD 与 NRRD 具有相同尺寸、原点、间距、方向；RAW 字节长度符合声明类型；35 个 CSV 参考中心均在体内且均落在原始标注掩膜。没有据此证明轮廓医学正确或诊断正确。

后续派生必须保存原始 slice index、完整物理坐标变换、窗宽／窗位或强度转换版本；图像只改变展示，不能把掩膜直接烧入输入后再测未提示的定位能力。原始 mask 可以构造“标注覆盖位置”测试，不能将任意换图或 mask 为零自动解释为临床负例。单个 5 mm 层厚序列不是跨设备、跨患者验证。

### 发现的接入风险

1. **预处理标签使用 NumPy object 数组。** 实测一个 `_label.npy` 的 header 为 `descr='|O'`、shape `(22, 4)`；`np.load(..., allow_pickle=False)` 正确拒绝。不得启用 pickle。此次获取使用 MHD／RAW、数值 CSV 与 NRRD，未执行下载代码。
2. **不能照搬预处理坐标公式。** [作者公开代码](https://github.com/Sober-7/Dicom_process) 包含 `abs(world-origin)` 的转换；公开 MHD 写出流程未设置方向矩阵。该实现不能替代逐序列的完整仿射核验。本次原始 MHD 与 NRRD 一致，才通过当前空间检查；这一事实不能外推到另外 60 个序列。
3. **患者分组仍缺证据。** 论文给出 59 患者／61 扫描，CSV 只有 seriesuid。不得把 seriesuid 直接当 patient_id；患者映射明确前，整来源只用于评估，校准／保留集也不宣称患者隔离。
4. **结节直径需独立核验语义。** 作者坐标提取代码存在以最大体素维度乘单一方向间距的计算。各向异性扫描不能仅据此宣称真实三维最大径已核准。本轮保存原值，不用它生成毫米测量真值。

## 2. 其他外部来源的实际核验结果

### FracAtlas：当前基础能力的外部参考

[原始论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC10404222/)、[固定 Figshare v7](https://api.figshare.com/v2/articles/22363012/versions/7)、[原始文件端点](https://ndownloader.figshare.com/files/65518038)。版本 7，文件 `FracAtlas.zip`，338,436,460 bytes，原始 MD5 `fe9da2c7c285915ebee69dfdab8fd396`，**CC BY 4.0**。

论文标明三家采集机构：Lab-Aid Medical Center（Brahmanbaria）、Anupam General Hospital and Diagnostic Center（Bogra）、Prime Diagnostic Center（Barishal），均在孟加拉。它们不同于 BTXRD 的广西医院与公共图库来源，但没有据此声称患者级绝对独立；还需进行实际图像重叠检查。论文未公开可靠患者 ID。

本轮从官方 ZIP 通过严格 HTTP Range 提取目录及 `FracAtlas/dataset.csv`，**原始 CSV 为 4,083 行**。字段：`image_id,hand,leg,hip,shoulder,mixed,hardware,multiscan,fractured,fracture_count,frontal,lateral,oblique`。CSV SHA256 为 `cd2c5f7b625b3989b3d57ab37862f809466b669a96c9b620b4f02a24aa95bd6c`，ZIP 成员 CRC32 为 `82309dcb`。

实际发现版本内部计数／配对差异：

- v7 网页描述 4,073 张；CSV 有 4,083 个记录，ZIP 的 images 目录有 4,085 个图像条目。
- CSV 引用均有同名图像，但 `IMG0003375.jpg`、`IMG0003376.jpg` 各在 `Fractured` 和 `Non_fractured` 下出现一次。仅靠 basename 配对会产生歧义；两个 ID 均在抽样前隔离，没有选择某个目录的文件替代。
- 排除歧义、`mixed=1`、`multiscan=1`，并要求四个部位标签恰一个为 1、三个投照标签恰一个为 1 后，获得 3,269 个**元数据层面的候选**。这个数量尚不表示图像已经全部下载或验证。

首个参考子集固定种子 42，仅用 `hand` 和 `leg` 两类，对 `frontal/lateral/oblique` 六个组合各取 4 张，共 24 张；抽样清单在影像下载前冻结。`hand→upper_limb`、`leg→lower_limb` 仅用于基础区域回归；`hip/shoulder` 暂不映射。投照保留源语义 `frontal`，不自动扩为 AP 或 PA。来源骨折与否不是骨肿瘤良恶性，也不能把 non-fractured 改写为“无肿瘤”。

实际获取 **24 张，23 张严格图像解码通过，1 张隔离，未补选替代**。`IMG0004308.jpg` 的原始 ZIP 成员 CRC 正确，但 JPEG 解码报告截断；不启用宽松加载修复它。图像压缩字节合计 363,854，包含本次 ZIP 目录等请求为 1,912,808 bytes。23 张合格图覆盖六个组合：五组各 4 张，`leg:lateral` 为 3 张。未进行模型调用。

24 个原始记录及原值位于 `fracatlas-reference-records.jsonl`，23 条可用索引为 `fracatlas-reference-eligible.jsonl`，隔离记录另存；图像在 `fracatlas-images/`。`fracatlas-selection.json` 是下载前清单；`fracatlas-acquisition.json` 保存成员校验、HTTP 范围、各清单摘要与 BTXRD 比较记录。23 张可解码图没有与既有 BTXRD 字节／像素身份匹配；截断图只有字节摘要，不冒充已完成像素排重。整个 ZIP 未全量下载，原始整包 MD5 未验证。

所有参考及其派生内容保留为 evaluation-only，记录原始行、行号、源版本、成员路径／CRC、字节与规范像素摘要。既有 BTXRD 全量索引含 3,746 个字节身份与 3,744 个规范像素身份；另外两个非支持格式来源早已隔离。排重必须注明这个实际覆盖范围；没有像素匹配不等于没有同患者、重编码或近重复图像。

MURA 需要按官方访问条件注册申请，本轮没有使用转存站绕过，也没有将它列作已取得的参考。

### TCIA Osteosarcoma-Tumor-Assessment

[官方集合](https://www.cancerimagingarchive.net/collection/osteosarcoma-tumor-assessment/)、[下载元数据](https://www.cancerimagingarchive.net/api/v1/downloads/43051)、[原始 CSV](https://www.cancerimagingarchive.net/wp-content/uploads/ML_Features_1144.csv)、[原始论文](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0210706)。集合为病理图像，4 位患者；CC BY 3.0，要求引用数据 DOI `10.7937/tcia.2019.bvhjhdas`。每张图由一位病理专家给出标注，不是每图双专家共识。

实际 CSV HTTP 200，880,995 bytes，1,144 行。`classification` 有 **四个原值**：`Non-Tumor` 536、`Non-Viable-Tumor` 263、`Viable` 292、`viable: non-viable` 53。不能把最后 53 条默默映射为纯活肿瘤。病例前缀可见 `Case 3/4/48` 与 `P9`，需与发布说明／图像逐项核对后才建立分组，不仅凭字符串推断。

官方图像入口仍要求 IBM Aspera Connect；PathDB 元数据访问本次超时。**本轮未取得这些图像，也未建立病理基准。** 这是后续病理能力候选，不适合代替 X-ray 诊断基准。

### Islamabad 11 张外部 X-ray

[作者资料仓库](https://github.com/yasirhafeez840/Dr_Shahabuddin_Siddiqui) 列出 7 良性、4 恶性病例及对应掩膜，并注明贡献医生。[相关论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13642675/) 将它用于外部病例验证。

本轮检查 GitHub 元数据 `license=null`，文件树没有许可文件；README 要求引用的 DOI 指向另一篇神经疾病综述。公开可读不等于已确认派生和分发许可。**未下载影像，未将其视作验收基准**；患者／病理依据及与既有公开图库的重叠也未完成核验。

### 其他候选

- [Zenodo 10663746](https://zenodo.org/records/10663746) 的软骨性骨肿瘤 X-ray 研究公开文件为约 12.8 KB 的 XLSX；本轮没有确认其包含可配对影像，因此不算图像参考集。
- IIEST 的肿瘤影像经多篇论文转引，本轮未核实原始、许可明确且保留可靠参考／病例关系的下载包，不采用再转存来源凑数。
- MedPix、Radiopaedia 与 BTXRD 来源直接相关，不能仅因为从不同网址下载就称独立外部验证。字节／像素不重复也不证明病例无重叠。

## 3. 可实施的最小评估路径

先以 FracAtlas 的原始解剖／投照字段验证当前基础配方：依据确定的单标签构造正确答案及互斥错误答案，不从模型生成参考。整来源禁入训练；如在这 24 张内划分校准／保留材料，只能报告实际图像／重复组粒度，不能伪称患者隔离。

同时将已下载原始 CT 作为 **evaluation-only 的单序列空间配对验收**，实现并测试只读导入、范围／解压限额、严格数值格式、MHD↔NRRD 仿射匹配、引用 CSV 行与 mask。之后基于原始标注确定的目标位置建立小型定位／参考支持检查，分别报告实际分母和错误类型。

只有图像展示和参照来源核验通过后，才启动显式预算内的 Codex 评估。独立参照保存在评估数据中；模型输入不得夹带答案或原始掩膜。若比较“看到候选答案”与“先作答再比较”，固定同批病例及标准，单独计费／用量，不能凭自洽称临床可靠。

此路径补足新的外部参考与 CT 工程能力；**原发骨肿瘤 X-ray 医学独立验证、患者级隔离、成规模多模态联合评估仍是独立未完成项**。
