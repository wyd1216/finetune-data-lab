# 阴性监督与患者分组：来源就绪审计

日期：2026-11-04。本报告记录来源就绪审计阶段：**该阶段新增训练样本为 0，当时既有定位数据为 100 条。** 审计完成了可复现的监督检查、患者范围检查及阴性／弃答分离评分；找到的 1,855 条无肿瘤对照候选和 GRAZ 的 17 张／10 位来源患者候选在该阶段均未转换为新训练数据。后续独立 schema 7 已完成 20 条混合试产及两框架验收，见[后续实施结果](#后续实施结果混合-20-条)，不改写上述零产出的历史事实。

## 为什么先做这一步

现有 100 条定位监督全部来自阳性原框。直接增加阳性条数不能检验模型是否会在没有目标时乱画框；把模型无法判断或缺少标注当成阴性，又会引入错误监督。本轮先回答三个问题：有没有明确的来源阴性标签、能否区分阴性与弃答、能否按可靠来源患者隔离未来评估材料。

| 步骤 | 动机 | 实际验收 |
| --- | --- | --- |
| 明确监督范围 | “来源正常类”“没有任何骨异常”和“患者无肿瘤”不是同一事实。 | BTXRD 仅登记原表定义的无肿瘤对照；未生成病理、随访或全病种阴性。 |
| 全量复算来源与质量 | 只看正常标签会遗漏同图冲突和重复别名。 | 重读原 XLSX、3,746 条来源、全部 1,867 份区域 JSON 和六个质量索引文件，重推质量门槛及完整像素身份分组。 |
| 固定可追溯候选 | 候选必须能回到原表和冻结来源，不能由模型猜标签。 | 每条保存原始肿瘤旗标、表行、来源／图像身份、原件与质量清单摘要、准入或排除原因。 |
| 分离评分状态 | 弃答和请求失败不能算作正确阴性。 | 新评分明确区分 localized、no_target、abstain、error、invalid、empty、missing；未确定参考不计正确率或 IoU。 |
| 扩展患者排除范围 | 同一来源患者的其他视角和检查也可能造成评估泄漏。 | 从既有 GRAZ 12 位患者扩展到其全部 39 张 CSV 图像，整体排除，原 4／8 分组不变。 |
| 验证恢复与兼容 | 审计重跑不能改变原件、候选或旧发布语义。 | 完成恢复／只读验证重推全部元数据，输出字节、大小及 mtime 不变；旧 schema 6 和原定位评分不变。 |

两个审计本身不读取或解码图像内容，不下载影像、不调用模型、不创建划分或 SFT。它们复用此前冻结的图像身份，**候选进入新训练包之前仍须实际核验所选原图及预处理**。评分控制另复验了既有 100 条定位包，不能把该复验混称为新阴性图像验收。

## BTXRD：明确来源正常类与候选量

依据[原作者论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11739492/)和本地固定 Figshare v1 的原 XLSX，正常类与肿瘤类是明确的全图参考类别。区域文件针对肿瘤记录；正常类没有区域文件只是配套事实，不能反过来用“没有 JSON”判阴性。作者的肿瘤标注一致性研究也不能自动推广为正常类准确率。

| 层级 | 实际数量 |
| --- | --- |
| 原始来源正常类 | 1,879 条；tumor／benign／malignant 及九个亚型旗标均为 0。 |
| 既有质量索引分区 | eligible 1,866、duplicate 11、quarantined 2。 |
| eligible 中的重复组代表 | 11 条；为与定位试点一致，连同别名保守排除整个重复组。 |
| 最终正常类候选 | **1,855 条／1,855 个记录的不同像素身份**，每条在全来源中为单例。 |
| 正常类的区域 JSON | 0；未将缺少区域作为正常类标签依据。 |
| 可直接复用的“应当弃答”标签 | **0**。 |
| 可靠患者／检查数 | 均未知；全部 BTXRD 仍为一个保守来源组，只建议 train。 |

来源正常类不证明没有其他骨异常，也不证明患者在其他检查或后续随访中没有肿瘤；这些候选没有被本项目重新医学验证。被隔离的原正常类仍保留其原始标签，但不进入候选；原肿瘤类即使缺区域也不会被改成正常类。

完整结果：[BTXRD 监督审计](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/btxrd-supervision-audit-v1/summary.json)。全来源判断在同目录 `decisions.jsonl`，候选在 `absence_candidates.jsonl`，manifest 绑定原件、当前实现和输出。这里不是新的训练发布或独立医学基准。

## GRAZ：按全部来源患者影像排除

本轮使用已固定的[原始 v2 发布](https://doi.org/10.6084/m9.figshare.14825193.v2)元数据，未再次下载影像或改写原 12 位患者的选择。全部数据仍仅用于评估研究，不进入生产训练。

| 范围 | 图像 ID 数 | 来源患者数 | CSV 患者＋检查号键数 |
| --- | ---: | ---: | ---: |
| 全 CSV | 20,327 | 6,091 | 10,699 |
| 原冻结 12 位患者的全部 CSV 图像 | **39** | **12** | 22 |
| 全 bonelesion 索引 | 42 | 24 | 29 |
| 排除冻结患者后，尚未做历史不确定过滤 | 20 | 12 | 13 |
| 再应用既有不确定过滤后的新候选 | **17** | **10** | **11** |

冻结患者的 39 图按原组为 calibration 20 图、holdout 19 图；它们不是新增的校准／保留模型成绩。原固定 12 图及其 4／8 患者划分保持原样，新候选尚未分配评估划分。

`diagnosis_uncertain` 针对骨折标注，沿用其排除只保持历史选择规则，不能据空值证明骨病变标签正确。全 CSV 没有明确 normal／no-bonelesion 字段；fracture_visible 空值或没有被索引为 bonelesion 均不构成肿瘤阴性。新 17 张也尚未核验原图、多边形和实际可见性，不能称为新增可用定位参考。

CSV 复合键有 10,699 个，而原论文报告 10,643 次检查，差 56；目前未调和，不能直接将复合键数量当作独立临床检查数。患者 ID 也只在该来源内可靠，不证明与 BTXRD 或其他来源患者互斥。

真实全量接入发现两行原数据使用字面 `gender=O`；最初文件名校验只接受 M/F 而阻断。修复保留全部原行，接受 M/F/O 并严格核对文件名与原 CSV 一致，未改写原值或放弃身份唯一性验证。真实失败记录及针对性反例均保留。

完整结果：[GRAZ 患者范围审计](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/graz-patient-scope-v1/summary.json)。同目录保留候选、逐项排除、全部冻结患者图像及输入摘要。

## 阴性与弃答评分的真实来源控制

新增 `reference-detection-metrics-1`，不替换旧 `reference-localization-metrics-1`。参考分 present／absent／unresolved；只有 present 有参考框。预测中 no_target 是明确无目标，abstain 是不作判断。评分器对声明参考做一致性计分，**不核实标签医学真实性**。

自动从既有定位包重推 100 个阳性框，连接本轮 1,855 条来源正常类元数据，形成 1,955 条开发用声明参考，执行以下构造控制。它们没有模型预测，不是临床基准或训练效果。

| 构造控制 | 来源相对真阴性 | 来源相对假阳性 | 来源相对假阴性 | 决策覆盖 | 阳性全分母 IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 参考回放 | 1,855 | 0 | 0 | 100% | 1.000000 |
| 全部弃答 | **0** | 0 | 0 | **0%** | 0 |
| 全部回答无目标 | 1,855 | 0 | **100** | 100% | 0 |
| 全部画整图框 | 0 | **1,855** | 0 | 100% | 0.038039 |
| 全部缺测 | **0** | 0 | 0 | **0%** | 0 |

全弃答虽然没有假阳性，却也没有正确阴性或有效决策；全回答无目标因正常参考占多数可获得很高的混合总体分，但漏掉全部阳性。必须分层报告数量、覆盖与定位，不能只挑一个比例宣称质量好。未确定参考的分母隔离、空分母和格式错误由合成反例测试覆盖，不为凑反例而给真实记录编造临床真值。

输入、各控制预测、输出文件摘要及汇总见[实际控制结果](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-negative-readiness-review-v1/detection-controls.json)。新指标、CLI、两项审计及既有流水线的最终回归和恢复结果汇总于[阶段验收](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-negative-readiness-review-v1/acceptance.json)。

完整回归 **2,145 项通过**，包含新评分 87 项、文件／CLI 接入 5 项、BTXRD 审计 27 项和 GRAZ 审计 20 项。合成反例证明工程行为，不证明医学准确率。真实 BTXRD 完成恢复的 5 个文件，以及 GRAZ 只读重算的 7 个文件，字节、大小和 mtime 均保持不变。

## 审计阶段复现入口与当时下一步

以下命令在项目根目录执行。新审计必须选新目录，已完成 BTXRD 审计可以同参数追加 `--resume`，不会改写输出。

```bash
.venv/bin/python -m finetune_data_lab.cli audit-bone-supervision \
  --index ../datasets/bone_tumor/curated/btxrd-quality-v1 \
  --output runs/my-supervision-audit
.venv/bin/python -m finetune_data_lab.cli verify-supervision-audit \
  runs/my-supervision-audit
.venv/bin/python scripts/audit_graz_patient_scope.py audit \
  --source-root ../datasets/benchmarks/graz-bone-source-v1 \
  --parent-reference ../datasets/benchmarks/graz-bone-reference-v1 \
  --output runs/my-graz-patient-audit
.venv/bin/python scripts/audit_graz_patient_scope.py verify runs/my-graz-patient-audit
```

对已有声明参考与预测可执行 `score-detection --references REFERENCES.jsonl --predictions PREDICTIONS.jsonl --output NEW-SCORE.json`；输出必须位于冻结输入包之外。字段约定见[格式契约](format_contract.md)。

该审计阶段模型调用 0、影像下载 0、训练启动 0。两个审计离线运行；研究过程中另补取一份原作者 XML，官方接口响应体 92,271 bytes，采集记录保留，不能将整个调研称为全程零联网。当时没有重新执行训练框架预处理或宣称阴性配方已通过；旧 100 条的框架验收继续有效。

当时确定的下一步是实现**独立的存在性＋条件定位配方**：先从这些候选选择少量原正常图与已有阳性原框，明确“定位／来源定义无目标／无法判断”三种不同输出；没有参考的弃答目标不生成。以小规模混合试产核验图像、监督和两套框架，再决定扩到 100／1,000 条。新的任务版本不得向 schema 6 填 null 框或继承旧评估成绩。独立患者阴性与更接近成人全身骨肿瘤的评估来源仍须另外取得，不能用当前候选数宣布诊断数据就绪。

## 后续实施结果：混合 20 条

后续已按上述路线完成独立 schema 7／`btxrd-source-detection-1` 试产：**20 条来源参考 SFT、20 张原始 XR，包含 10 条 localized 和 10 条来源正常类 no_target**。训练问题一致，模型输入仅为图像与问题；旧 schema 6 的 100 条坐标任务保持原样。abstain 仅为允许的推理状态，没有可靠参考时不生成弃答训练标签。

两套真实路径 TRL 与 LLaMA-Factory 均覆盖全部 20 条，核对完整 JSON 答案监督边界、全部 20 张图像的独立整幅缩放像素及 10 条阳性原框几何；完整工程回归为 **2,256 项通过**。本批数据生产模型调用、影像下载及训练启动均为 0。所选正常图的原始字节、像素、尺寸、EXIF 和全来源单例身份已实际核验，不能把前一阶段的元数据候选直接当成本批验收结果。

所有 20 条仍属于 BTXRD 一个保守来源组，全部 train，validation／test 为空，可靠患者和检查数未知。与此前 9 个训练发布合并去重后，11 图已有训练引用，净新增 9 图；不能把旧 100 条与新 20 条累计为 120 个独立病例。来源正常类别不是独立医学阴性真值，仍不证明患者无癌、可靠拒答能力或训练收益。GRAZ 的 17 图／10 位来源患者仍停留在元数据候选阶段，没有因这次试产而成为已下载或已验收的定位参考。

实际运行、监督依据、框架结果和恢复／发布回执见[混合试产报告](BONE_SOURCE_DETECTION_PILOT.md)；交付入口为[共享 bone-detection-v1](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/releases/bone-detection-v1)。独立医学可靠性、患者级阴性评估和更广泛任务覆盖仍须后续验证。
