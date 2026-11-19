# 骨病灶来源：患者分组、原件引用与小规模实物验收

2026-11-04。本阶段实际取得**1个CT骨病灶VOI及原三维mask，原生体素配对通过**；另一个来源因引用不匹配隔离。新增可复用SEG引用门禁，完整2,645项回归通过。新增训练行0，沿用已有1,000条XR训练包；未启动模型推理或训练。

## 来源矩阵与任务适用性

| 来源 | 原监督和规模 | 身份／划分 | 实际准入结论 |
| --- | --- | --- | --- |
| [Spinal-Multiple-Myeloma-SEG](https://www.cancerimagingarchive.net/collection/spinal-multiple-myeloma-seg/) v1，DOI `10.7937/k4qv-hh78` | 67来源患者、72检查、576 CT重建序列、144 SEG；分别有整椎骨与溶骨病灶标注。CC BY 4.0，保留引用要求。 | 5组随访整体归患者；完整分组在下载前冻结。 | 固定训练候选的2个SEG已取得，但原CT引用无法匹配，继续隔离，不生成训练行。 |
| [ULS23 Part1](https://zenodo.org/records/10035161) v1.0.1及[官方标注仓库](https://github.com/DIAGNijmegen/ULS23) | 官方744个骨病灶VOI；固定仓库树实际697个标注文件，47项缺失；现存612 train／85 test。CC BY-NC-SA 4.0，用途适用性没有在本阶段判定。 | 151个文件名前缀不是已核实患者／检查；沿用官方划分，同前缀整体归组。 | 固定1个官方train病灶取得CT和原mask，体素／原生坐标一致；毫米单位未知，保留为开发参考，不进生产。 |

Myeloma适合来源定义的脊柱溶骨缺损定位，不自动支持原发骨肉瘤、病灶活性或良恶性判断。队列排除了没有脊柱溶骨病灶的患者，空层／空mask不能派生临床阴性；`1st line`也不证明扫描在治疗前。

ULS23是依据标注预先选取的病灶中心VOI，包含硬化和溶骨病灶，不能据此测全CT盲扫性能、临床阴性、原发起源或同患者XR＋CT/MRI。标签索引、来源前缀、病灶、患者及检查分别统计。原作者的专家标注与本流水线工程检查分别保存。

## 为什么先做这些检查

| 步骤 | 动机 | 验收标准及结果 |
| --- | --- | --- |
| 核验原始表、版本与监督 | 诊断队列或数据集名称不能证明影像上有目标病灶。 | 固定原网页、临床／采集表、digest、API及仓库树摘要；未知字段保留未知。 |
| 先冻结患者／来源组 | 同患者随访、重建和派生内容跨划分会泄漏。 | Myeloma按完整SHA256确定58 train、3 validation、5 test、1冲突患者隔离；全部72检查及720序列绑定。ULS保留官方划分及前缀组，不声称患者独立。 |
| 先小文件、后影像 | 在大体积下载前检查内部真实引用，减少错误配对和无效下载。 | Myeloma先取得2个SEG，源MD5、ZIP CRC及自身身份通过；未因同患者或40keV描述就下载CT。 |
| 检查原Series及逐张SOP | 同患者／同Study不足以证明标注对应某套CT。 | 病灶378、椎骨494个引用SOP，对公开8套CT各511个SOP的交集全部0；保持隔离。 |
| 独立复核 | 防止生产函数与报告共同遗漏同一错误。 | 原始TSV、XLSX及SEG头独立重算，不重复调用新门禁自证；原件、冻结文件及旧训练包摘要不变。 |
| 用范围下载取得单个候选 | 全ULS归档约15.88 GB，小试不需要整包。 | 原始尾部目录和已验证固定ZIP头确定单个压缩成员；只读取固定train候选，不换病例、不触碰官方test图像。 |
| CT与mask空间／像素检查 | 文件名一致或能解压不代表坐标与体素匹配。 | 必须独立读取原NIfTI的shape、数据类型、缩放、qform／sform、单位、mask值及边界；未取得原件不能输出通过。 |

## Myeloma：已发现且未掩盖的来源缺口

固定候选为`Myel_017`。下载前冻结完整患者划分、来源版本、最小候选排序与预算；保留验证／测试患者。原表中`Myel_046`与`Myel_047`的身份字段冲突，隔离实际046及冲突标识047，不虚构第68位患者或认定两者为同一人。

实际病灶SEG含54个`Lesion_N`／SCT `Neoplasm`段标签，另一SEG含15个整椎骨段标签；这不是已核实的54个非空或医学正确病灶。两文件原算法字段均为`AUTOMATIC / nnUNet`；网页介绍人工修订不能取代逐对象验证，也不能由该字段反推完全没有人工修订。

两份SEG均指向公开720序列中不存在的CT SeriesUID。之后用官方`getSOPInstanceUIDs`取得固定患者全部8套CT的完整清单，病灶687帧／椎骨903帧均没有匹配公开CT的源SOP。缺失Series查询为HTTP200空正文，保留原响应，不解释为已证明原CT不存在。该结果证明**当前证据无法建立配对**，不证明物理错位或医学标注错误。

独立头审查另记录病灶231／椎骨465个维度索引冲突组；它们不是错误病例数。SEG声明间距`0.6001016 mm`、采集表`0.45 mm`、网页`0.6 mm`分别保留，未下载CT就不声称测得实际CT间距。

此小试实际2次HTTP、249,638响应字节，解包53,111,346原始字节；随后SOP排障9次HTTP、346,155字节。未下载CT、解码SEG像素、调用模型或生成问答。来源调研另有7次直接HTTP／1,279,004字节及5次浏览操作；浏览工具不公开底层请求和传输量，不合并声称精确总下载量。

可复核入口：

- [患者分组与契约](../../../runs/myeloma-lesion-pilot-v1/contract.json)、[独立选择复核](../../../runs/myeloma-lesion-pilot-v1/independent-selection-audit.json)。
- [原SEG头](../../../runs/myeloma-lesion-pilot-v1/seg-header-audit.json)、[独立头审查](../../../runs/myeloma-lesion-pilot-v1/independent-seg-header-audit.json)、[完整SOP排障](../../../runs/myeloma-lesion-pilot-v1/metadata-debug/sop-reference-mapping.json)。
- [新门禁实物验收](../../../runs/myeloma-lesion-pilot-v1/reference-gate/acceptance.json)、[独立门禁复核](../../../runs/myeloma-lesion-pilot-v1/independent-reference-gate-acceptance.json)。

## 项目迭代：在下载CT前拦截不完整引用

新增独立版本`seg-ct-source-references-1`及命令：

```bash
uv run --locked --extra ct finetune-data audit-seg-references ORIGINAL_SEG.dcm \
  --series-metadata ORIGINAL_NBIA_SERIES.json \
  --sop-inventory SERIES_TO_ORIGINAL_SOP_LISTS.json \
  --output NEW_REPORT.json
```

该入口只读原件头，不解码像素、不联网或调用模型；输入清单、原件和实现都有摘要绑定。源Series、患者、Study、CT类型、全局／逐帧／递归引用及可选完整SOP清单不一致即隔离；不以SOP交集替换原Series。报告不能覆盖旧文件或经symlink写入。

成功仅表示`references_validated`；`production_eligible`始终为false，还须通过几何、像素、任务和交付验收。本轮两份真实SEG正确返回隔离及退出码2；旧报告覆盖被拒绝。61项专项及**2,645项完整回归通过**，旧`spine_geometry`和历史验证语义保持不变。

## ULS实物验收及扩量门槛

固定候选`bone_00002_lesion_01`是官方train，前缀`bone_00002`全部预留开发；患者／检查未知，不能称新独立患者。只获取一个CT成员和固定Git blob标注，不按图像结果换样。实物收据与空间结果由[最终阶段验收](../../../runs/bone-lesion-source-readiness-v1/acceptance.json)关联。

已取得CT原`.nii.gz` 12,372,787字节及原label ZIP 8,171字节；影像完整deflate EOF、原大小及中央目录CRC `c089b32a`通过，标注原Git blob及ZIP CRC通过。无需完整下载约15.88 GB归档。父链共8次尝试，观测响应体12,366,617字节；保守借记92,301,021字节包含既往未退款的80 MB，不把保守额度冒充实际网络量。更早来源元数据调研另计，含未知末chunk，不能据此宣称全阶段精确字节总量。

独立原件检查结果：

- 原始`dim=[4,256,256,128,1,1,1,1]`，是带单例第四轴的单体积；未改写为伪3D原件。
- CT和mask均float32、slope=1／intercept=0；两路qform／sform及CT／mask的原生RAS affine完全一致，角点差0。
- mask严格为0／1，8,356个前景体素，含端点索引框`[109,119,49]`至`[131,151,78]`，不触任何体积边界；这不证明医学完整性。
- `xyzt_units=0`，间距数值`0.774／0.774／0.8`仅为原生单位，不能称毫米。CT原数值范围`-8477…1671`，没有证明临床HU校准。
- 原生体素配对通过；毫米几何及生产门禁未通过，未导出训练包或运行本配方的真实框架预处理。首版严格3D检查拒绝及新版单例轴诊断分别留存，后者不覆盖前者语义。

原始配对作为[共享开发参考](../../../../datasets/benchmarks/uls-bone-voi-original-probe-v1/)归档；来源、标注和诊断结论分别保存。该前缀预留需要未来连接器显式执行；现有通用PNG／JPEG身份排除不能自动覆盖原NIfTI或可靠患者身份。

连接失败、源请求发出后的HTTP408和响应读取未知分别保存。原保守预算不退款；独立控制流审计仅对已证明GET发送前的TLS失败允许新版本有界重试，真正未知的范围继续禁止重购。最终单成员按已验证固定ZIP头的长度计算payload位置，再完整检验deflate、大小和冻结中央目录CRC；局部filename／extra未读取、全16 GB归档MD5未验证均明确保留。未因取得原件宣称通过训练预处理。

本轮下载探针也暴露了工程改进点：一律将异常计为全部剩余预算会让连接前失败和小型HTTP错误触发过度停机。持久化发送阶段与错误响应、复用已验证目录并减少小请求，已使固定候选实物取得成功；这些来源脚本仍是有界探针，不能宣称已经完成可复用的ULS生产连接器。

下一阶段建立以体素／二维像素坐标为准的独立CT定位配方，保持未知物理单位旁路，先完成真实训练预处理；不派生毫米尺寸或临床HU标签。随后从官方train冻结更多来源前缀的小批候选并执行开发预留排除，再有界扩量。不重复用单个病灶的相邻切片凑患者数，不加入临床阴性或诊断类别。Myeloma需要来源发布的可靠引用映射或更正版本，当前不继续无依据下载8套CT。临床独立评估、严格跨模态配对及训练收益仍未验收。
