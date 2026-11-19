# BSTT_CT v2 离线空间配对验收

验收日期：2026-11-01。本次从已冻结的官方原始材料构建并复验了一个 **evaluation-only** CT 空间参考包。结果为 `spatial_pairing_verified`：12 张原始层面派生 PNG、12 张独立参考掩膜、35 个原始 CSV 中心及完整物理映射。**所选 12 层仅覆盖 20 个中心的最近体素层，其余 15 个中心仍保存在参考记录中。** 本次模型调用与网络请求均为 0。

这项结果证明受支持输入的工程配对及显示转换通过检查；尚未执行定位模型评估，不证明医学标注正确、患者级独立性、骨肿瘤诊断能力或训练收益。相关来源调研见 [BONE_TUMOR_REFERENCE_RESEARCH.md](../sources/BONE_TUMOR_REFERENCE_RESEARCH.md)。

## 来源、版本与完整性范围

原始来源为 [Zenodo 18862454](https://zenodo.org/records/18862454)，元数据快照来自[官方 API](https://zenodo.org/api/records/18862454)，数据许可 **CC BY 4.0**。该材料是骨与软组织肿瘤队列中的肺部 CT 结节参考，不能替代原发骨病变 X-ray 良恶性基准。[原始论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13672288/)

```text
source directory: runs/bone-reference-discovery-v1/
published directory: ../datasets/benchmarks/bstt-ct-spatial-v2/
legacy alias: runs/benchmarks/bstt-ct-spatial-v2/
acceptance receipt: runs/bstt-ct-spatial-v2-validation/acceptance.json
publication receipt: ../datasets/.publication/bone-case-20261101/bstt-ct-spatial-v2.result.json
benchmark exclusion entry: ../datasets/benchmarks/identity-union-v2.json
series UID: 1.2.826.0.1.3680043.8.498.91674753145878773980699548468667059554
importer/package version: bstt-ct-spatial-reference-2
display conversion version: source-intensity-linear-window-1
source group: bstt_ct:zenodo:18862454:dataset
patient_id: null
```

本次读取单个已取得序列；选择依据是压缩 RAW 条目最小，未按模型表现选择。原始 `Image.zip` 为 6,848,782,253 bytes，本次此前采集仅使用受校验的 HTTP Range 和成员 CRC32／SHA256；**没有验证完整 Image.zip 的 MD5**。两个注释文件已核对官方 MD5。准备包保留元数据、采集回执、MHD、RAW、完整 `Annotation.csv`、`Annotation.zip` 和本序列原始 NRRD，不依赖包外绝对路径。

| 原始文件（UID 为上列完整值） | SHA256 |
|---|---|
| `zenodo-record.json` | `ece65f32785dc0850407fcea37e77635578cf1988a9857dc772d70f4fbbd60f6` |
| `acquisition.json` | `9703fcd23f0e0e6d11e4c215cd3432c1f99b874c226c72cecb629dca0fbd164a` |
| `Annotation.csv` | `5afe865bc168d9755397d8626f11f78c3fa919a8e53608ba5301b2a3834bc185` |
| `Annotation.zip` | `6d6a518cb747c13645c553fdd338b520833cd4b14b0261be127ce6aeef5903fe` |
| `<UID>.mhd` | `5d2f79adfb7c82fc9a1bfa203ec221c3f21317afd4c10485ce7a7b86d5d41539` |
| `<UID>.raw` | `ac84d0fb2572456a7b0dffb6a34e73b099abed605a8928de9be3f3d3eb727ecb` |
| `<UID>.seg.nrrd` | `d06dc089243f7e6063bf787dfa1ee937cf110e81cdd0631cc06373e94cea6fac` |

MHD 成员为 394 bytes、CRC32 `48cd82cc`；RAW 为 34,078,720 bytes、CRC32 `2dea2460`。NRRD 对应 `Annotation/<UID>.seg.nrrd`，22,213 bytes、CRC32 `539b77b1`，其内容与原始 ZIP 成员逐字节一致。采集与本次离线转换是两个阶段，离线准备的 0 网络请求不代表此前原始材料没有下载开销。

## v2 修复与方向解释

v2 修复 MHD `TransformMatrix` 的序列化读取：MetaIO 将方向轴以 **列主序** 写入，解析使用 `reshape(3, 3, order='F')`。此前原型及测试材料都误按行主序处理；新测试按真实格式写出非对称旋转和转轴矩阵，并验证 CSV 世界坐标、NRRD 方向与体素坐标同时一致。[ITK MetaIO 文档](https://github.com/InsightSoftwareConsortium/ITK/blob/main/Documentation/docs/learn/metaio.md)、[ITK MetaImageIO 实现](https://github.com/InsightSoftwareConsortium/ITK/blob/main/Modules/IO/Meta/src/itkMetaImageIO.cxx)

本次真实序列的方向矩阵是单位阵，因此该修复不改变已生成 v1 的真实层面像素，但仍须升级解析版本以避免未来旋转序列出错。`runs/benchmarks/bstt-ct-spatial-v1/` 保留为被 v2 取代的本地草稿，本次没有改写其文件。

MHD 的 `AnatomicalOrientation=RAI` 与 NRRD 的 `space=left-posterior-superior` 在此单位方向矩阵下并不冲突。MetaIO 的缩写取方向对的起始字母：Right→Left、Anterior→Posterior、Inferior→Superior；NRRD LPS 描述对应正方向。核验依据同时包括约定与完整数值仿射，未仅凭缩写相似作判断。[MetaIO 方向枚举](https://github.com/Kitware/MetaIO/blob/master/src/metaTypes.h)、[缩写实现](https://github.com/Kitware/MetaIO/blob/master/src/metaObject.cxx)、[ITK 方向约定说明](https://docs.itk.org/projects/doxygen/en/latest/classitk_1_1AnatomicalOrientation.html)

这只确认已发布 MHD／NRRD 的空间声明相容；本次没有原始 DICOM，未独立确认扫描仪方向元数据或解剖侧别真值。

## 实际配对与显示检查

| 项目 | 实测结果 |
|---|---|
| RAW 类型、数组顺序 | little-endian int16；`z,y,x`，x 连续 |
| 维度 xyz | `512, 512, 65` |
| 间距 xyz（mm） | `0.746094, 0.746094, 5` |
| 原点 LPS（mm） | `-181.627, -316.627, -1185.1` |
| MHD／NRRD 轴步长最大差 | `2.499999999239222e-7 mm`，小于 `1e-6 mm` 容差 |
| MHD／NRRD 原点最大差 | `4.547473508864641e-13 mm` |
| 源 CSV 中心落在体内且对应原始 mask | `35/35` |
| 所选层上的最近体素中心 | `20/35`；其余 15 个未丢弃 |
| 导出 PNG 与重算窗转换逐像素一致 | `12/12` |
| 独立掩膜 PNG 与源 NRRD 对应层逐像素一致 | `12/12` |
| 模型输入路径与参考旁路路径相交 | `0` |

从排序后的 CSV 中心最近体素 z 层面中均匀确定选择 12 层，源 z 索引为：

```text
18, 20, 24, 30, 34, 37, 38, 40, 42, 45, 48, 54
```

世界坐标通过完整逆仿射转换；最近体素使用 round-to-nearest、ties-to-even。部分连续坐标位于层间，所以“覆盖 20 个中心”指最近体素层归属，不声称其连续物理坐标恰落在层中心。`references.json` 保留连续坐标、最近体素、原始 CSV 字面值和行号；`slice_mapping.json` 保存图像四角、像素步长和参考关联。

显示仅采用固定源强度窗：level `-600`、width `1500`，转换为 `floor(255 × clip((value + 1350) / 1500, 0, 1) + 0.5)`。**源数据的绝对 HU 校准尚未确认**，未补设 rescale slope/intercept，也不把这些数值称作已验证 HU。没有裁剪、缩放、重定向、重采样或掩膜叠加。

本次另只读查看了 `images/slice-0038.png`：512×512 灰度 CT 显示可见，未见掩膜或坐标烧录。该观察只用于显示验收，没有作临床诊断。模型输入仅为 `images/` 中未加标记的图像；原始完整 mask、逐层 mask 和坐标均单独保留，不得作为未提示定位任务的隐藏答案输入。

## 复现命令与回归

在项目根目录使用已锁定的环境执行。以下准备命令记录原始验收操作；发布后原 `runs/` 路径是共享包的兼容别名，重建须改用新的空目录。复验命令直接指向最终共享位置：

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m finetune_data_lab.cli prepare-ct-reference \
  --raw-dir runs/bone-reference-discovery-v1 \
  --output runs/benchmarks/bstt-ct-spatial-v2 \
  --max-slices 12

PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m finetune_data_lab.cli verify-ct-reference \
  ../datasets/benchmarks/bstt-ct-spatial-v2

PYTHONDONTWRITEBYTECODE=1 .venv/bin/pytest -q tests/test_ct_reference.py
```

准备与复验均返回 `spatial_pairing_verified`、exit 0。准备命令拒绝覆盖已有目录，重建时须指定另一个新目录。复验从包内源材料重新推导空间关系、参考记录、图像及掩膜像素，并检查全文件摘要，而非只读取先前的成功状态。

回归结果为 **31 passed in 0.29s**。覆盖列主序旋转／转轴、CSV 世界坐标和 NRRD 的对应，严格数值、类型、端序与体积限额，解压越界／尾随数据，未知结构、路径与摘要回执，坐标越界、mask 不支持的中心，以及重写摘要后仍须拒绝的图像掩膜叠加和参考输入泄漏。未执行下载代码或 NumPy pickle，也未引入 SimpleITK。

本次准备环境：NumPy `2.4.6`、Pillow `12.3.0`。解析模块 SHA256 为 `1ce6374ec706e3731a70f004f133dabaa4fbb988a9a3c7ade80ae3ecbba25110`。包有 **36 个文件，共 36,405,663 bytes**，包含清单自身；其中 35 个其他文件由 manifest 逐个绑定。

| 验收产物 | 文件字节 SHA256 |
|---|---|
| `manifest.json` | `d86ec7ed6211e63b4128c2873d1ffdc8a887986b419d8175c94a9e44754b2ac3` |
| `preparation.json` | `740fbbebf32ff34539df04b770958b74775487f06d6e5d00e9f7bf77c86f9a33` |
| `identity_manifest.json` | `33faf20c67bdca8bfbfcfb7609cd2099217d86b87aa8a377a2a7fd1a57a75b30` |
| `references.json` | `91e2d1f3c4085ced046e9bf5094770c904a29fbf75fc6919df3c8e940480be16` |
| `slice_mapping.json` | `25e835ce2be88f38ef8bcd06f36eaca46e2ce74a780139e26cd8a6d90fd4d3dc` |
| 独立目录中的 `acceptance.json` | `e85f70dd4f901d0359ba00ac2ac1a5900ce0be5cbf2017600793077c4c72a843` |

manifest 的规范化文件列表摘要为 `3f3fbda751890e387ead1d254eaa2d936fb8ea57d3ce00dcb22cfd82a8f5e7a7`。该值与上表文件字节摘要含义不同；`preparation.json` 中参考列表的语义摘要也不是相应 JSON 文件字节摘要。

共享发布已完成，发布后 `verify-ct-reference` 再次通过。发布回执确认同一目录迁移、全部文件 SHA256 相等，36 个文件及 36,405,663 bytes 不变；发布 inventory SHA256 为 `27fff20345678cb5516968402b69c5f64e0617542d0e067e3086d8e4a042e924`。独立验收回执仍保留在项目 `runs/bstt-ct-spatial-v2-validation/`，未写入冻结包。

训练侧基准排除入口更新为 `../datasets/benchmarks/identity-union-v2.json`，包含 **142 个已解码图像身份：VQA-RAD 107、FracAtlas 23、CT 12**，并保存三个父清单摘要。该文件 SHA256 为 `53685f85771445ec8f607cabd768a45fec6dc0f4f0b5f68a93aafda3caef3441`。FracAtlas 另有 1 个不可解码图像的字节身份单列保存，不伪造像素身份。合并排除清单不扩大医学验证范围，也不证明不同图像之间不存在患者重叠。

## 验收边界

- 本次仅完成受支持格式的单序列空间配对及可复验显示转换，默认并持续为评估专用，不产生 SFT 或训练样本。
- 没有可靠患者对应；不将 series UID 视作患者 ID，也不据单序列拆层宣称患者隔离或独立样本量。
- mask 为零不代表临床阴性，未构造“无结节／无肿瘤”监督；直径保留原值，未独立验证三维物理直径真值。
- 目前没有模型定位、病灶检出或诊断的误接受／误拒绝结果；31 个测试与空间一致性不能替代这些验收。
- 共享包已发布到 `../datasets/benchmarks/bstt-ct-spatial-v2/`，原 `runs/` 路径仅为兼容别名。冻结包及其参考衍生物持续为 evaluation-only；后续变化须另建版本，不能直接编辑已发布内容。
