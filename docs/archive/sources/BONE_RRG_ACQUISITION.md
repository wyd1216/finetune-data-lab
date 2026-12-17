# 骨肿瘤影像报告生成数据获取

目标为 1,000 次检查包。一次检查包含报告覆盖的完整影像序列与同次检查原报告。按匿名患者编号划分训练、验证和测试。病理结论、图注和病例问答可追溯至相应来源，均不计入原报告配对数。

首批已下载 72 次 PET/CT 检查、144 个源体数据，原件占 5,786,989,462 字节。59 次检查通过可复现筛选并实现中文原报告配对，其中训练 49、验证 5、测试 5。10 次因骨转移表述不明确隔离，3 次因依赖既往对照片隔离。全部体数据通过源成员完整性校验，已发布清单通过原报告逐字一致、患者分组和 JSONL 加载复验。原发骨肿瘤的完整配对目前为 0 次。本批为单中心、原报告骨转移富集子集，三维训练预处理与独立医学复核待验收。 [数据卡](../../../../datasets/bone_tumor/releases/petwb-bone-rrg-v1/DATA_CARD.md) · [验收回执](../../../../datasets/bone_tumor/releases/petwb-bone-rrg-v1.validation.json)

公开来源续批 v2 增加 8 次检查，原报告明确给出股骨、椎体、骶骨、肱骨、棘突或肋骨转移。另有 3 次解剖部位关键词命中因疑似而隔离。v2 复用 v1 原件并冻结原划分，累计 67 次合格配对，训练 57、验证 5、测试 5。两个保留分区文件与 v1 字节一致，共校验 160 个三维体文件。新增影像原件约 0.68 GB。 [v2 数据卡](../../../../datasets/bone_tumor/releases/petwb-bone-rrg-v2/DATA_CARD.md) · [v2 验收回执](../../../../datasets/bone_tumor/releases/petwb-bone-rrg-v2.validation.json)

## BTXRD 平片试产记录

以下为历史批次。三个版本逐步扩展同一来源的图像与标注，当前版本选择见[共享 RRG 数据说明](../../../../datasets/bone_tumor/rrg.html)。

`build-btxrd-findings` 复用本地原始图像、质量索引和单病灶定位筛选。从 1,485 张候选图中固定抽取 100 张，覆盖骨肉瘤 40 张、其他来源恶性 20 张、良性 40 张。训练输入为原始整图和统一指令。来源分型用于抽样和追溯，生成事实限于骨病灶、框中心所在分区和轮廓覆盖的分区。

本批 7 种事实组合共调用 Codex 7 次，使用 213,470 tokens。2 组逐句核验通过，支撑 38 条训练记录。其余 5 组覆盖 62 张图，使用按同一事实生成的模板。保守的语法校验会隔离一些意思相近的表达。100 条训练记录共有 7 种目标文本，覆盖整图病灶位置描述。两套框架共分别通过 13 批全量预处理，逐图验证了 896×896 整幅缩放、监督边界和无截断。离线恢复复验 238 个文件，内容及修改时间一致。患者与检查数量未知，全部图像作为训练用途。 [数据卡](../../../../datasets/bone_tumor/releases/btxrd-findings-v1/DATA_CARD.md) · [验收回执](../../../../datasets/bone_tumor/releases/btxrd-findings-v1.validation.json)

`build-btxrd-report` 在同一批 100 张 X 光片上补齐英文 Findings 与 Impression。默认报告由原试产的 Findings 和根据标注框中心汇总的简短 Impression 组成。两节作为训练目标，输入仍为图像和固定指令。

`labels.jsonl` 按 `source_id` 与报告配对，可复用投照、图像级解剖、身体区域、病灶原始及归一化框、轮廓、来源分型和来源参考印象。图像级解剖标签描述影像覆盖，病灶所属解剖、患者侧别、实际尺寸、侵犯、病理分级和病灶总数缺少可靠依据时使用 `null`。原始字段与标注出处保存在同一记录。 [报告数据卡](../../../../datasets/bone_tumor/releases/btxrd-report-v2/DATA_CARD.md)

`build-btxrd-report-1000` 从既有质量与定位门禁通过的 1,485 张图中，以固定种子保留全部 297 张合格的来源恶性图，再选取 703 张良性图。千张包包含 v2 的全部 100 张，净增 900 张，覆盖全部 9 个源病种。BTXRD 没有可靠的患者与检查身份，这批图均用于训练。

Findings 根据源表中的投照、身体区域和影像覆盖范围补充描述。Impression 使用投照和标注框中心的纵横图像分区，共形成 27 种表述。344 张图的轮廓覆盖支持在 Findings 中补充跨区描述。全部 1,000 条结构化记录包含原标注框、轮廓、轮廓边界和图像内面积占比，并保留带来源归属的诊断参考印象。图像内左右方向标明为 `image-left` 或 `image-right`，患者侧别及实际病灶尺寸继续保留为缺失。 [千张数据卡](../../../../datasets/bone_tumor/releases/btxrd-report-scale1000-v1/DATA_CARD.md)

首批、同批报告和千张包的构建命令分别为 `build-btxrd-findings`、`build-btxrd-report`、`build-btxrd-report-1000`。复查历史结果可直接用 `finetune-data verify` 读取对应共享包。

## 骨肿瘤 RRG 构建效率实测

在同一台机器上，用本地 MedGemma processor、相同的两个 CPU 线程和每批 4 张图像，对改动前后分别运行真实 TRL 与 LLaMA-Factory 预处理。每个框架每轮使用新的临时缓存，依次启动，耗时包含进程启动。HME 采用全部 32 张评估片。BTXRD 从 3,000 张训练包中取同一连续分片，起始行索引为 1,497（从零起算）。

| 实际处理范围 | 前后各运行 | 双框架原耗时 | 双框架新耗时 | 耗时下降 |
|---|---:|---:|---:|---:|
| HME 验证与测试，32 张 XR | 3 轮，中位数 | 56.77 秒 | 30.18 秒 | 46.8% |
| BTXRD 训练分片，32 张 XR | 1 轮 | 54.02 秒 | 33.03 秒 | 38.8% |

HME 原来每个小批都重新准备数据。日志显示，LLaMA-Factory 对 32 行累计分词 144 行次，TRL 累计转换 256 行次。现在每个框架只准备 32 行，各批仍逐图检查像素、图序、报告答案监督边界与截断。两组实测中，优化前后所有框架质量回执字段相同，代码摘要单独比较。较早的采集日志缺少分阶段时间，整条联网流水线的加速比仍待实测。分片与断点恢复分别参考了 Hugging Face Datasets 和 aria2 的做法。[Hugging Face Datasets 行选择与分片](https://huggingface.co/docs/datasets/en/process) · [aria2 续传与完整性校验](https://aria2.github.io/manual/en/html/aria2c.html)

用 HME v5 原件离线重放采集和构建时，先核对患者划分，38 张候选中有 2 张可以在下载前排除，节省 266,294 字节。其余 36 张参加图像身份检查，4 张因标注计数冲突隔离。模拟在一张 2,066,957 字节的图像下载途中断开，恢复时只取剩余 494,093 字节，并通过发布方整图 SHA-256 校验。再次执行已完成的采集新增 0 次请求。重建得到验证集 22 张／12 位患者、测试集 10 张／7 位患者，51 个影像、标签、导出及来源文件与原包逐字节一致。

本地运行回执位于 `runs/rrg-efficiency-v1/summary.json`。后续 HME 采集会逐次记录元数据阶段和文件阶段的实际耗时、尝试次数和接收字节。扩大临床原报告队列时，可用每小时新增的合格独立检查数衡量来源产率，并单列标注合成报告的产量。

### 在下载 CT 和 MRI 前估算产量

PETWB 先在 490 次检查的中文原报告上应用既有规则，再用 ZIP 中央目录核对同次 PET、CT 和附带的元数据。若被筛除的检查与合格检查有同模态、同长度、同 CRC 的体文件，两者都进入字节核验。最终身份按 SHA-256 判定。缺少必要的比对原件时，相关检查保留待核状态。

| 在冻结来源上回放 | 旧入口处理量 | 新入口处理量 | 交付核对 |
|---|---:|---:|---|
| PETWB 首批，冷启动时所需影像范围 | 72 次检查，5.770 GB | 59 次检查，4.723 GB | 训练 49、验证 5、测试 5，三份清单逐字节一致 |
| PETWB 续批，从初版复用 | 继承 72 次，另取 8 次 | 继承 59 次，另取 8 次 | 累计训练 57、验证 5、测试 5，三份清单逐字节一致 |
| CancerVerse 常规 CT，单次训练来源预检 | 读取 17 个保留集影像文件，共 2.381 GB | 从已校验清单取得相同摘要，影像读取 0 字节 | 同样筛出 102 个已有候选和 20 个拟获取的对照，预检与身份复核清单逐字节一致 |

GB 按十进制计。PETWB 首批节省的 1,047,473,603 字节来自逐检查的实际 ZIP 范围；续批继承这同一笔节省。回放用本地原件复核字节、来源和患者划分。新的生产运行在 `yield.jsonl` 中记录分阶段耗时、首次在本次运行落地且合格的检查数，以及每小时产量。全部复用缓存时，速率字段留空。

新来源可用 `finetune-data rrg inspect-idc` 扫描本地 IDC 索引。它按来源、患者和检查分组，沿分割或放疗轮廓记录中的实际序列引用核对 CT／MR 和指定标签。索引中的 Study UID、同检查出现的标注对象、明确指向目标图像的标注分别计数。六个集合的实测中，Soft-tissue-Sarcoma 有 51 位患者、102 个 MR Study UID、204 对直接引用目标序列的 `GTV_Mass` 轮廓，匹配的影像与轮廓合计约 2.08 GB。这些数据属于四肢软组织肉瘤，可作为邻近任务的结构化监督候选。TCGA-SARC 的 508 条分割记录指向显微病理图像。本轮预检将同检原报告的可配对数量记为未知。[IDC 索引字段](https://idc-index.readthedocs.io/en/latest/indices_reference.html) · [Soft-tissue-Sarcoma 原始数据说明](https://www.cancerimagingarchive.net/collection/soft-tissue-sarcoma/)

PETWB 的 `--plan-only` 生成检查队列和预计字节数，移除该参数即可按同一份冻结计划执行。IDC 预检支持按集合名片段查找来源，按每 GB 预计覆盖的候选患者数列出核验顺序。正式采集还需核对疾病范围、既有患者预留和轮廓几何。

```sh
.venv/bin/python scripts/build_petwb_bone_rrg.py --source-cache runs/petwb-bone-rrg-v1 \
  --run runs/petwb-planning --plan-only
.venv/bin/finetune-data rrg inspect-idc --index /path/to/idc_index.parquet \
  --seg-index /path/to/seg_index.parquet --rtstruct-index /path/to/rtstruct_index.parquet \
  --collection-contains sarc --target-label GTV_Mass --output runs/mr-source-preflight.json
```

本次两版发布的对照摘要、索引版本和实际回放结果保存于 `runs/rrg-source-efficiency-v2/acceptance.json`。

### 历史脚本与复现

2026-12-10 整理时，将两次性能对照使用的脚本、优化前源码快照、DOLCHID 与骨髓瘤的一次性交付及进度检查脚本归入本地 `runs/rrg-script-archive-20261210/`。其中的 `README.md` 说明了原路径、版本与隔离恢复方法。历史回执仍在各自的运行目录。部分旧脚本直接写入交付目录或更新共享索引，日常核验请使用当前构建脚本的只读验证入口。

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

## 独立评估扩充与备用来源

CancerVerse CT 骨转移评估从原患者划分中的 7 个检查候选复查。5 次有可追溯的现检骨病灶证据，按既定分区新增验证 1 次、测试 4 次。另 1 次病灶判断依赖 PSMA 功能影像，1 次只从既往病灶语境关联骨折，均隔离。新增目标保存 Findings、Impression、结构化来源标签与精确证据片段。疗效、既往比较和其他器官发现留在原报告中。新版评估共 27 个来源患者组和 37 个完整体文件，22 条父版记录逐条对照一致，三维框架预处理仍待验收。 [v2 数据卡](../../../../datasets/benchmarks/bone-rrg-3d-holdout-v2/DATA_CARD.md) · [v2 验收](../../../../datasets/benchmarks/bone-rrg-3d-holdout-v2.validation.json)

DOLCHID 作者报告 262 位患者，各有一份术前 CBCT 及对应病理。首批固定 24 位来源患者，验证与测试各 12 例。从初轮保留的 26,164,440 字节继续下载，将大的 ZIP 成员分段传输后按原顺序拼接。共取得 48 个冻结的官方影像与掩码成员，归档范围为 3,289,364,640 字节。成员通过 ZIP CRC 核验，原件按 SHA256 入册，成套复验涵盖全部 24 个影像—掩码配对、病灶切面、报告与标签。每个分区含 8 例成釉细胞瘤和 4 例牙源性囊肿。数据保留完整体文件，报告对应掩码选定的单张轴位片。 [数据卡](../../../../datasets/benchmarks/dolchid-rrg-cbct-holdout-v1/DATA_CARD.md) · [验收回执](../../../../datasets/benchmarks/dolchid-rrg-cbct-holdout-v1.validation.json) · [DOLCHID 官方发布](https://doi.org/10.6084/m9.figshare.30156622.v1) · [来源论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13187427/)

| 备用来源 | 配对与访问核查 | 预期用途 |
|:---|:---|:---|
| [Spinal-Multiple-Myeloma-SEG](https://www.cancerimagingarchive.net/collection/spinal-multiple-myeloma-seg/) | 实际下载并校验 IDC 索引，确认 67 位患者、72 次检查、576 个 CT 和 144 个分割序列，均为 CC BY 4.0。每检一套常规 CT 合计约 37.2 GB，DICOM 分割约 6.6 GB。抽样的常规 CT 与分割文件可匿名访问。 [IDC 下载入口](https://portal.imaging.datacommons.cancer.gov/collections/spinal_multiple_myeloma_seg/) | 已完成 67 位来源患者的 CT 病灶标注引导评估，验证 34 例、测试 33 例，骨髓瘤单列。 |
| [Spine-Mets-CT-SEG](https://www.cancerimagingarchive.net/collection/spine-mets-ct-seg/) | 全源 55 位患者，影像和临床标注表均为 CC BY 4.0。从 IDC 匿名镜像下载了 49 位通过元数据预检的患者，约 18.9 GB。 | 脊柱骨转移标注引导 RRG 评估，验证 16 例、测试 21 例。空间参考为受累整椎体，来源未提供肿瘤轮廓。 |
| [Osteosarcoma Explorer](https://datacommons.swmed.edu/cce/ose/downloads.php) | 发布页列出 10 位四肢高分级骨肉瘤患者的多序列术前 MRI。文件入口本次跳转到机构登录，发布页未列出逐检放射学原报告。 | MRI 候选。匿名获取和报告监督均待核查。 |

骨髓瘤首批保留 67 位来源患者的划分表，按传输量从各组选择 12 位，每人保留一次检查。1 例配对可直接解析的常规 CT，23 例配对作者用于病灶标注的 40 keV 重建。核验包括每帧病灶掩码的物理位置，最大配对位置残差约 0.00006 mm，以及从原 DICOM 重算全部 24 例的体素、报告和标签。最终按来源患者分组，训练分区为空。报告覆盖标注支持的脊柱溶骨性病灶。 [数据卡](../../../../datasets/benchmarks/myeloma-rrg-holdout-v1/DATA_CARD.md) · [验收回执](../../../../datasets/benchmarks/myeloma-rrg-holdout-v1.validation.json) · [TCIA 来源与方法](https://www.cancerimagingarchive.net/collection/spinal-multiple-myeloma-seg/)

扩展版沿用全部 67 位 IDC 影像患者的冻结分组。首版的 24 例报告、标签和原件及派生体文件通过字节一致性核验。新增 43 位患者，每人保留一次检查，验证新增 22 例，测试新增 21 例。从原始 DICOM 逐例复算了 67 条配对和报告。1 例直接核对来源 SOP，66 例核对同患者、同次检查、同参考坐标系及逐帧物理网格。最大配对位置残差约 0.00009 mm。两组患者标识无重叠。 [扩展版数据卡](../../../../datasets/benchmarks/myeloma-rrg-holdout-v2/DATA_CARD.md) · [扩展版验收](../../../../datasets/benchmarks/myeloma-rrg-holdout-v2.validation.json)

Spine-Mets 在下载前排除两位开发患者、一例来源病变类型冲突及三例受累节段缺分割的患者，并冻结病例分区。49 套 CT 与 SEG 下载完整，12 例因空间门槛隔离。37 例发布数据从原始 DICOM 和来源标注表逐例复算，核对 UID、逐帧物理网格、派生体素、报告和结构化标签。原始 SEG 保留原件和维度索引问题记录，派生掩码按原 CT SOP 与物理网格对齐。6 例来源对照仅依据明确的原表记录，阳性掩码描述受累整椎体的范围。[数据卡](../../../../datasets/benchmarks/spine-mets-rrg-holdout-v1/DATA_CARD.md) · [验收回执](../../../../datasets/benchmarks/spine-mets-rrg-holdout-v1.validation.json)

IDC 索引下载地址、SHA256 和分来源筛选索引保留在运行目录。MRI 和其他 CT 备用来源的病例数按后续实际交付计。

### 平片独立评估与常规 CT 扩充的来源预检

| 来源 | 实际核验 | 当前用途 |
|:---|:---|:---|
| GRAZPEDWRI-DX v2 | 官方 CSV 与 Supervisely 标注 ZIP 均通过 MD5。20,327 张影像的标注全部能按文件名连接元数据。`bonelesion` 覆盖 24 位患者、42 张图，`boneanomaly` 覆盖 95 位患者、192 张图。 | 按匿名患者 ID 建立儿童腕部征象报告评估。提供来源明确的骨病灶、骨异常和骨折标签。目标疾病诊断和肿瘤阴性标签留空。[数据](https://doi.org/10.6084/m9.figshare.14825193.v2) · [论文](https://doi.org/10.1038/s41597-022-01328-z) |
| 伊斯兰堡原发骨肿瘤病例系列 | 作者发布 11 组平片与掩码，7 例来源良性、4 例来源恶性。病例编号按两类分别编号，尚未核实患者映射和同检报告。 | 保留为原发骨肿瘤平片候选，患者级验证与测试规模暂计零。[作者发布](https://github.com/yasirhafeez840/Dr_Shahabuddin_Siddiqui) · [研究论文](https://www.frontiersin.org/journals/digital-health/articles/10.3389/fdgth.2026.1926330/full) |
| 其他原发骨肿瘤平片来源 | BTXRD 的原始来源已包括 MedPix 和 Radiopaedia。湘雅的骨肿瘤与骨感染队列公开了来源记录，影像文件受限。已有五中心原发骨肿瘤研究的文件也需申请。 | 独立评估仍需确认患者分组、原报告或标注依据，以及与 BTXRD 的病例重叠。[BTXRD 数据论文](https://doi.org/10.1038/s41597-024-04311-y) · [湘雅来源](https://zenodo.org/records/13858808) · [五中心论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC7689511/) |
| Pelvic Bone Tumour CT | 已通过 Zenodo API 核实公开访问和 CC BY 4.0。ZIP 中央目录有 11 个训练 CT 与同名掩码、1 个无对应影像的训练掩码，以及 10 组来源测试数据。训练掩码样本存在不同前景值，公开档案缺类别表、同次报告和可靠患者映射。 | 记录为骨盆 CT 候选。须先确认掩码语义、来源患者和参考依据才可进入监督数据。[Zenodo 发布](https://zenodo.org/records/6426349) |
| Merlin、EAY131、TCGA-SARC | Merlin 原图和报告需完成研究数据使用申请。既有 EAY131 的骨肿瘤候选须确认成像是否覆盖原发部位。TCGA-SARC 公开 CT/MR 与患者映射，官方包缺逐检查放射学报告。 | 作为不同部位或中心的候选，逐来源依据与样本数独立记录。[Merlin 数据论文](https://www.nature.com/articles/s41586-026-10181-8) · [EAY131](https://www.cancerimagingarchive.net/collection/eay131/) · [TCGA-SARC](https://www.cancerimagingarchive.net/collection/tcga-sarc/) |

腕部评估从四个原图 ZIP 读取所需成员，累计保存约 123 MB 官方字节范围。冻结分区中 72 位患者全部配对通过，共 146 张图，已和完整 BTXRD 的 3,746 张原图比较文件和解码像素摘要。原始 16 位 PNG、标注坐标和显示图逐例可追溯。[腕部验收](../../../../datasets/benchmarks/graz-wrist-rrg-holdout-v1.validation.json)

常规 CT 训练用本地 CancerVerse 已配对候选 120 次，并下载 20 次有明确现检证据的骨转移对照。对照冻结下载清单为 2,540,551,338 字节。140 次候选最终通过 122 次，10 次处于重复组，6 次缺少可独立使用的本次骨转移措辞，2 次无法明确区分器官与椎体病灶。原发队列中软骨肉瘤来源病例的训练印象限定为当前 CT 直接支持的左肩胛骨软骨样肿块。所有发布数据只用于本地非商业研究。[CT 验收](../../../../datasets/bone_tumor/releases/bone-rrg-ct-training-research-v1.validation.json)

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

## XR 多区域版本复现 {#xr-v2}

本地数据的计数、范围和许可见[共享数据说明](../../../../datasets/bone_tumor/rrg.html)。从数据工程仓库根目录运行。已登记版本可直接复验，下列命令不改写共享包。

```bash
PKG=../datasets/bone_tumor/releases/btxrd-xr-rrg-v2
RUN=runs/btxrd-xr-rrg-v2
.venv/bin/finetune-data rrg verify "$PKG"
.venv/bin/python scripts/build_btxrd_xr_v2.py --verify "$PKG"
.venv/bin/python scripts/prepare_btxrd_template_view.py
.venv/bin/python scripts/audit_bone_rrg_exams.py
```

第一项核对清单、报告、审计决定与两个训练导出。第二项从固定父版、质量索引、v8 排除身份及原图重新计算，比较整个目录的逐文件摘要。初建时省略 `--verify "$PKG"`，候选包写入 `$RUN/package`。构建采用原始坐标，逐对复用单框几何检查。按原始标签和轮廓包含关系形成二分图，排除任一已选边后仍可完成匹配的图进入隔离。存在近重复的图一并隔离。临床病灶数保持未知。

框架验收使用已有离线处理器和两个项目的解释器。首次登记前使用候选包路径作为 PKG，输出目录为 `$RUN/framework`。共享版本复验使用独立目录。

```bash
.venv/bin/python -m finetune_data_lab.framework_validation --package "$PKG" \
  --processor ../../models/snapshots/medgemma-1.5-4b-it/91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b \
  --output "$RUN/framework-recheck" --max-samples 3500 --batch-size 4 --timeout 1500 \
  --trl-python ../hf-finetune-lab/.venv/bin/python \
  --llamafactory-python ../llm-finetune-lab/.venv/bin/python
```

`register_btxrd_xr_v2.py` 仅用于获准首次登记的固定版本。脚本核对两套框架全量预处理回执，从来源重建并比对清单摘要，已有版本拒绝覆盖。框架原回执中的 package 是登记前的工作路径，以清单摘要核对当前共享包。

旧 `template-view` 与后续预留的 320 张校准图重叠 45 张，v1 定向组重叠 23 张，随机组无重叠。旧模板和定向组仅供追溯。新建训练视图先按 [XR v3](#xr-v3) 的清单排除校准图，再取对应的 v2 报告。

`prepare_btxrd_template_view.py` 将新视图写入 `$RUN/template-view-v2`，重复执行时核对已有文件。它从合格图中无放回抽取 256 张对照、192 张单区域图和 64 张多区域图。对照名额按完整阴性文本频数的平方根分配，图像以共享 v2 为相对根目录。这个视图尚未用于训练。

`exams.json` 分别核对 CT、PET/CT、CBCT 选层及多视图 XR 的训练与验证输入。PETWB 先比对分区文件与冻结索引的摘要，再核对重复收录检查的编号、影像顺序与摘要、两段报告。验证体文件时检查 NIfTI 维度、间距和完整体素长度。该审计不执行三维模型预处理或训练。

### 外部来源准入

本次继续核查 [MURA](https://arxiv.org/abs/1712.06957)、[MRKR](https://github.com/blackboxradiology/MRKR) 及 [SNUH-BoneTumor](https://www.nature.com/articles/s41746-026-02826-9)。MURA 的正常／异常分类和 MRKR 的诊断编码无法直接提供同次原报告与目标病灶定位。SNUH 需要机构逐案审批。本轮未新增可核实患者分组、使用权限及同次原报告的独立 XR 来源。既有来源复核见 `runs/bone-xr-new-supervision-v1/SOURCE_AUDIT.md`。后续接入需逐检查核对原件、图像顺序、患者分组和用途，保留作者划分，按病种和部位分别评估。已有 HME、GRAZ、DHA 评估患者继续排除在训练之外。

### XR 同图训练对照 {#xr-ablation}

从固定 v2 证据中按 v1 随机组的图像和顺序派生三份本地训练视图。每份均为同一批 512 张图，阳性和来源对照各半。三个视图不能拼成独立数据集。图像相对于共享 v2 根目录解析。没有新采集、外部标注或共享版本发布。患者及检查身份仍未知。

- `bridge` 保留 v2 报告并换回 v1 训练指令。
- `compact` 保留该指令，阳性先回答病灶有无和一个中心格。阴性仅限原标注支持的目标骨肿瘤范围。移除视图、解剖和坐标串，只用于局部任务实验。
- `varied` 逐图沿用 compact 答案。8 种问法各分配 32 张阳性和 32 张对照，按类别独立打乱。新增问法不直接取自开发集。

首次构建执行第一行，已有视图从第二行开始。清单固定构建脚本、两个来源及全部导出文件摘要。预处理使用两个项目现有解释器和隔离的临时加载目录。每批 7 条，最后一批 1 条。验收逐条检查完整图像、监督边界、掩码和截断。

```bash
.venv/bin/python scripts/build_btxrd_xr_ablation.py
.venv/bin/python scripts/build_btxrd_xr_ablation.py --verify
PROC=../../models/snapshots/medgemma-1.5-4b-it/91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
../hf-finetune-lab/.venv/bin/python scripts/validate_btxrd_xr_ablation.py trl "$PROC"
../llm-finetune-lab/.venv/bin/python scripts/validate_btxrd_xr_ablation.py llamafactory "$PROC"
```

本地视图和六份全量预处理回执在 `runs/btxrd-xr-ablation-v1/`。每份均覆盖 512 条，两框架对应的监督 token 总数一致。训练及开发评测见 [HF 对照实验](../../../../hf-finetune-lab/tasks/bone_xr_rrg/README.md#xr-ablation)。预处理通过不提供医学验证。

### XR v3 候选与小框对照 {#xr-v3}

本地工程包位于 [runs/btxrd-xr-rrg-v3/package](../../../runs/btxrd-xr-rrg-v3/package/DATA_CARD.md)，状态为 `partial`。复用已核验的 [XR v2](#xr-v2) 原图、标注和排除规则，继承 BTXRD 的 CC BY 4.0。无新增采集、标注、外部调用或共享目录发布。患者和检查身份未知，按整来源隔离。没有独立医学复核。

从 v2 的 3,188 张合格图中重建并排除先前预留的 320 张，其中 160 张来源对照仅供 HF 校准。核对来源清单、v8 文件及像素身份、训练视图与校准名单摘要。剩余 2,868 张仅供训练，含 1,517 张阳性和 1,351 张对照。保留 1,817 个原始区域，828 个框面积严格小于图面积的 1%。该定义描述图上覆盖面积，无法换算病灶的物理尺寸。

生成输入只含图和指令。每图配一份合成英文 Findings 与 Impression。阳性仅描述一个标注框中心所在的 3×3 格，多框时选面积占比最小者，同面积按原顺序取首个。对照仅否定目标骨肿瘤。所有框、轮廓、面积分层及选中区域索引保存在 `evidence.jsonl`，只供审计和训练分区的辅助定位监督。不同版本及视图互有重叠，禁止累加计数。

| 训练视图 | 阳性 / 对照 | 全部框均小的图 | 有小框的图 | 多框图 | 小框 / 总框 | 选中中心在中央格外的图 |
|---|---:|---:|---:|---:|---:|---:|
| v3_same | 256 / 256 | 127 | 127 | 0 | 127 / 256 | 153 |
| v3 | 256 / 256 | 176 | 208 | 64 | 270 / 378 | 192 |

`views.json` 记录有序来源编号。v3_same 保持 v1 随机组和 v2 同图组的图像及顺序。v3 保留全部对照和 144 张阳性，换入 48 张单小框、32 张多小框和 32 张大小框共存的图，优先覆盖非中央位置。两组对应位置的指令与阳阴标签一致。每种指令各 16 张阳性和 16 张对照，共 16 种问法。抽样固定为 42，训练随机性另行控制。

首次生成只执行一次构建。已有包从复验开始。复验重新计算预期字节、全部图像和框架导出，拒绝文件缺漏、额外条目和摘要漂移。

```bash
.venv/bin/python scripts/build_btxrd_xr_v3.py
```

```bash
RUN=runs/btxrd-xr-rrg-v3
export OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
.venv/bin/python scripts/build_btxrd_xr_v3.py --verify
.venv/bin/finetune-data rrg verify "$RUN/package"
.venv/bin/python -m finetune_data_lab.framework_validation --package "$RUN/package" \
  --processor ../../models/snapshots/medgemma-1.5-4b-it/91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b \
  --output "$RUN/framework-recheck" --max-samples 2868 --batch-size 8 --timeout 1500 \
  --trl-python ../hf-finetune-lab/.venv/bin/python \
  --llamafactory-python ../llm-finetune-lab/.venv/bin/python
```

[包复验](../../../runs/btxrd-xr-rrg-v3/verified.json)与[实际预处理](../../../runs/btxrd-xr-rrg-v3/framework/report.json)均通过。两框架各处理 2,868 张原图，分 4 片共 360 批，各有 70,096 个监督 token。整图像素、回答起点、图像、提示及填充掩码通过核验，无截断。重复验收时指定新输出目录。[HF 训练与验证](../../../../hf-finetune-lab/tasks/bone_xr_rrg/README.md#xr-v3)只训练了上述 512 张视图。
