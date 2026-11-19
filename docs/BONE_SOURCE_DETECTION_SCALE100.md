# 骨病灶来源参考：100 条存在性与条件定位扩量

日期：2026-11-04。已发布 [bone-detection-v2](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/releases/bone-detection-v2/)：**100 条／100 张训练图，50 条阳性定位＋50 条来源正常对照**。沿用独立 schema 7／`btxrd-source-detection-1`，只扩大既有配方的样本范围；构建、独立来源工程复核、两套真实训练预处理、完成恢复和发布完整性均已通过。

这是单张 XR＋文本指令的来源参考监督。目标是构建可复验、可进入指定训练预处理的数据；患者／检查身份未知，全部保留一个 BTXRD 来源组、仅用于 train。50／50 是工程配方比例，不是临床患病率。来源类别、几何和预处理验收均不构成独立医学验证，也没有建立训练收益。

## 扩量的目的与边界

此前 [20 条混合试产](BONE_SOURCE_DETECTION_PILOT.md)已经验证带状态的答案协议，可以区分有目标、无目标和推理弃答。本轮把同一任务扩大至 100 条，检验更多原图尺寸、正常类别及阳性框在相同证据链、隔离规则和训练变换下能否稳定交付；不通过增加模型调用或降低监督门槛获得数量。

阳性从已冻结的 [100 条定位母包 bone-localization-v2](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/releases/bone-localization-v2/)选择；正常对照从已审计的 1,855 个全来源单例像素候选中选择。候选规模只说明可筛选上界，不代表本轮交付量。没有新增人工逐例标注，来源原件、历史训练包和评估材料保持冻结。

本轮数据生产预算为模型调用 0、影像下载 0、训练启动 0。复用本地已有图像与原始监督，不把它称为新来源采集。代理开发、文档和复核的计算开销未计入数据生产账本，不能据此称整个项目零成本。

## 任务协议和监督来源

| 来源参考 | 训练答案 | 依据和限制 |
| --- | --- | --- |
| present | `{"state":"localized","bbox":[xmin,ymin,xmax,ymax]}` | 从已验证 schema 6 母包保留原图、原 JSON、原矩形与同标签多边形的绑定，重新推导框。不是重新预测医学位置。 |
| absent | `{"state":"no_target"}` | 原表明确 normal、肿瘤与亚型旗标全为 0、完整来源质量合格、整个像素组单例且没有区域标注；缺标本身不产生阴性。 |
| 无可靠弃答参考 | 不生成训练答案 | `{"state":"abstain"}` 只保留为推理协议。未知、缺图、错配、质量隔离、空 mask、模型弃答都不能改成 no_target 或弃答真值。 |

所有样本使用相同问题，只给一张原图和固定指令。原表类别、病理／诊断字段、原框及审计凭据在旁路保存，不加入训练问题。答案的规范 JSON、图像标记、监督边界和截断在真实训练预处理中分别核验。

定位坐标继续采用原图连续边界，左上为原点，按宽高归一化至 0–1000：最小边 floor、最大边 ceil。原图不裁剪、不重新编码、不增加标注叠加，不修改原坐标。no_target／abstain 不允许附加框，即使框为 null；旧坐标数组不能混入新协议。量化误差与医学定位误差分别解释。

来源 normal 只表达 BTXRD 定义的肿瘤／肿瘤样病灶对照类别，不证明没有其他骨异常、患者无肿瘤或随访确诊阴性。当前没有患者独立验证、可靠拒答验证、XR＋CT/MRI 同病灶配对或良恶性诊断训练目标。

## 自动流程、动机与验收标准

| 阶段 | 为什么需要 | 本轮验收要求 |
| --- | --- | --- |
| 冻结输入与实现 | 改动规则后复用旧成绩，会混淆扩量与算法变化。 | 绑定母包、原语料、完整质量索引、阴性可行性审计和冻结评估身份；比对既有 155 个实现／测试文件摘要。 |
| 全来源复验与隔离 | 只核对入选图会漏掉别名、冲突及评估来源重叠。 | 原表、全部来源行、质量分区、原区域和实际图像依既有路径复验；任何来源成员命中基准时，整个 BTXRD 组包括旧阳性均阻断。 |
| 确定性选择 | 不能通过结果挑样本、复制样本或推断未知标签来凑数。 | seed=42；实际选中阳性 50、正常对照 50。阳性按原类别轮换及稳定摘要排名，正常对照在完整像素单例候选中稳定排名；不足仍按 partial 报缺口。 |
| 任务派生 | 来源原标签必须与训练目标对应，不能扩写医学结论。 | 阳性保持母样本 ID／母清单绑定及原几何；正常对照保留原旗标、原表行、来源／质量摘要；全部 train，不编造患者／检查 ID。 |
| 便携交付 | 自签摘要不足以复算标签，本地目录也不能是唯一证据。 | 完整阳性母包保存至 `positive_reference/`，正常原图另存；复用母包携带的完整原表和来源行重推两类监督及适配器。 |
| 独立工程复核 | 构建器和导出器可能共享同一错误。 | 核对全部 100 条的实际原 JPEG／源表，50 条阳性另核对原 JSON 与坐标，50 条正常核对显式类别与全来源像素组；单列历史重叠和评估身份交集。 |
| 两个真实训练路径 | 扩量新增尺寸和答案组合，不能直接继承旧 20 条的处理结果。 | TRL、LLaMA-Factory 均处理全部 100 条；检查全部图像像素、完整 JSON 答案边界、提示／图像／padding 屏蔽与截断，阳性另核验框投影。 |
| 评分控制 | 高覆盖整图框、全部无目标或全部弃答可能产生误导指标。 | 参考回放和构造错误分别检查 100 条存在性与 50 条阳性定位分母；无效、弃答、缺测不当作正确阴性。该步骤不调用模型，也不测模型医学准确率。 |
| 完成恢复 | 恢复不应重采、换样本或静默重写损坏收据。 | 同参数重推全来源和包，核对 invocation、source_verification、dataset、result；已完成运行文件 SHA256、大小与 mtime 全部不变。 |
| 版本发布 | 历史版本不能被扩量结果覆盖，任务行不能直接累加为独立病例。 | 独立发布新版本，核对逐文件大小与 SHA256、清单身份及相对别名；分别报告训练图、审计图、历史交集和净新增。 |

阶段划分用于定位错误：来源依据、抽样、标签派生、空间变换、答案监督及发布完整性是不同的失败点。将它们分开验收，才能在失败时确定应修复的层次，并复用已经通过的原始证据；不是增加人工逐例操作。

## 如何正确计算 100 条与物理图像

本轮实际为 **100 条训练行／100 张不同训练图**。为便携复验，导出保留完整的 100 图阳性母包；其中仅 50 图被新任务选作阳性，另 50 图只是母包审计证据，不出现在新包的训练清单中。再加 50 张正常对照，整个包实际包含 **150 张物理 JPEG**。完整母包的 217 个文件逐字节保留。

| 指标 | 实际结果 |
| --- | --- |
| 训练行及训练图 | 100／100，阳性 50＋来源正常对照 50。 |
| 物理 JPEG | 150：完整阳性母包 100＋正常对照 50。 |
| 未进入新训练的阳性审计图 | 50，不计训练条数或独立新增影像。 |
| train／validation／test | 100／0／0；全部同一 BTXRD 保守来源组。 |
| 可靠患者／检查／独立病灶数 | 未知；图像数和任务行数不能代替。 |
| 相对混合 v1 的关系 | 原 20 张训练图及目标内容均保留；仅 10 条正常样本 ID 相同。阳性因母包清单改变而换 ID，不能声称旧 20 个样本 ID 全部为子集。 |
| 与全部 10 个历史训练发布的图像交集／净新增 | 训练图交集并集 60 张，净增加 40 张不同训练图；不是新下载影像，也不等于新增 40 位患者。 |
| 与冻结评估身份的交集 | 完整 3,746 条来源的已记录字节／像素身份交集均为 0；不证明未知患者、任意裁剪、重编码或近重复互斥。 |

计数只从顶层 `accepted.jsonl`、`sources.jsonl` 和适配器训练文件推导训练规模；递归扫描 `positive_reference/` 得到的是证据资产规模。训练加载须使用顶层注册和训练清单，不能递归合并母包中的历史训练文件。

## 实际验收结果

构建和独立复验结果分别见[构建摘要](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale100-review-v1/build-summary.json)与[独立工程复核](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale100-review-v1/independent-review.json)。包 manifest SHA-256 为 `60a6d5fe8611617e23315055cf457363d451b8ca55fabde7b53f75519f2c81bd`。本轮框架、恢复及[版本验收回执](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/releases/bone-detection-v2.validation.json)均绑定该清单，各阶段成绩分别记录。

| 验收项 | 本轮实际状态 |
| --- | --- |
| 构建结果、清单摘要、训练行／训练图／物理图 | 已构建 100 条／100 张训练图、150 张物理 JPEG；281 个包文件、285 个运行文件。 |
| 独立原图／原标注／源表复核 | 已完成；原阳性母包 217 个文件保持逐字节一致。 |
| 历史版本交集、v1 包含关系与净新增 | 旧 20 图及目标保留；仅原 10 条正常样本 ID 不变。相对 10 个历史发布交集 60 图、净增 40 图。 |
| TRL 全量真实预处理 | 全部 100 条／100 图通过，100 图像素与 50 条阳性几何检查通过；1,698 个答案监督 tokens。 |
| LLaMA-Factory 全量真实预处理 | 全部 100 条／100 图通过，100 图像素与 50 条阳性几何检查通过；1,698 个答案监督 tokens。 |
| 参考回放及构造错误控制 | 已完成，进程退出 0；回放、无目标、弃答、整图框、旧数组和缺测分别记录，不表示模型成绩。 |
| 完成恢复 | 进程退出 0；285 个运行文件的 SHA256、大小与 mtime 全部不变，新增模型调用／下载为 0。 |
| 输入及 155 个冻结文件不变性 | 19 个冻结输入和 155 个实现／测试文件均已对照不变。 |
| 版本发布 | 已独立发布 `bone-detection-v2`；281 个包文件、53,366,632 bytes，逐文件大小与 SHA256 均一致，v1 保持不变。 |

本轮没有运行时变更，复用上轮 **2,256 passed** 的冻结回归基线；本轮已经比较 155 个实现／测试文件身份，均未改变，没有重新运行这 2,256 项。原始日志见[上轮回归记录](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-review-v1/pytest.log)。本轮开始状态和基线绑定分别见[输入冻结记录](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale100-review-v1/before.json)与[实现冻结记录](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale100-review-v1/runtime-freeze.json)。

[完成恢复回执](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale100-review-v1/resume-verification.json)记录本批全部 285 个运行文件在复验前后的 SHA256、大小及修改时间一致；没有覆盖 `result.json` 或补写受损凭据。19 个既有输入及 155 个实现／测试文件的身份对照也均通过。没有新增模型调用、影像下载或训练。

[发布回执](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale100-review-v1/publication.json)记录共享 [bone-detection-v2](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/releases/bone-detection-v2/)的 281 个文件、53,366,632 bytes 及逐文件大小／摘要一致性。发布保留同一目录 inode；原运行数据路径保留指向共享版本的相对符号链接。包清单与原件未因旁路验收而改写，实际完成项记录在[外置版本验收文件](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/releases/bone-detection-v2.validation.json)。

## 两个训练框架的实际结果

[真实框架摘要](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale100-review-v1/framework-summary.json)绑定本次包，而非继承旧 20 条成绩。

| 项目 | TRL | LLaMA-Factory |
| --- | --- | --- |
| 框架／transformers 版本 | 1.16.0／5.20.2 | 0.9.5／5.6.0 |
| 实际样本／训练图 | 100／100 | 100／100 |
| 答案监督 tokens | 1,698 | 1,698 |
| 实际 `pixel_values` | `[100,3,896,896]` | `[100,3,896,896]` |
| 像素检查／阳性几何检查 | 100／50，全部通过 | 100／50，全部通过 |
| 提示／图像／padding 屏蔽、答案边界、无截断 | 全部通过 | 全部通过 |

两套真实路径合计约 **52.92 秒**。实际像素张量对各自独立整幅缩放参考的最大误差均为 `1.1920928955078125e-7`；这是处理数值误差，不是医学准确率。使用本地固定 MedGemma processor，未下载模型权重或启动训练。

本批有效 `image_max_pixels=11019470`、`image_min_pixels=1`；关闭 pan-and-scan、裁剪、旋转和图像填充，整幅缩放至 896×896。正常答案没有框，不做伪坐标检查；阳性的 50 个原框额外核验投影和答案边界。旧 20 条使用的 `7759650` 不能代替本次实际 profile；更换训练图像变换或缩放预算须重新验收。

## 评分控制和独立评估缺口

[评分控制记录](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale100-review-v1/score-controls.json)使用真实包的参考回放及构造输出，没有调用模型。它验证指标能发现预先确定的错误，不是模型准确率。

| 控制输出 | 实际结果 |
| --- | --- |
| 原参考回放 | TN=50、FP=0、FN=0，判定覆盖率 1，阳性 IoU=1。 |
| 全部 no_target | 漏掉全部 50 条阳性，FN=50；正常参考 TN=50。 |
| 全部 abstain | 判定覆盖率 0、TN=0，固定阳性分母的 IoU=0；弃答不算正确阴性。 |
| 全部整图框 | 50 条正常参考全部误报，FP=50；阳性平均 IoU 约 0.04156212。 |
| 全部使用旧数组答案 | 100 条无效；旧任务格式不升级为有效新答案。 |
| 不提供预测 | 100 条缺测；不缩小分母。 |

存在性使用固定 100 条参考，定位使用固定 50 条阳性参考。IoU 和阈值只描述与声明原框的相对几何一致性；不构成临床合格线。高图像覆盖不能替代准确定位，未知、无效和弃答也不应转成阴性。

本轮尚未建成任务匹配、患者独立的临床正负评估参考。来源可用性与患者隔离的当前证据见[独立评估准备度报告](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale100-review-v1/patient-evaluation-readiness.md)；外部元数据候选不计为已取得或已验证的评估样本。

## 复现与证据入口

在项目根目录使用新运行目录；历史包与已完成目录不覆盖：

```bash
.venv/bin/python -m finetune_data_lab.cli build-detection \
  --positive-package ../datasets/bone_tumor/releases/bone-localization-v2 \
  --index ../datasets/bone_tumor/curated/btxrd-quality-v1 \
  --absence-audit runs/btxrd-supervision-audit-v1 \
  --run-dir runs/my-source-detection-100 \
  --positive-target 50 --negative-target 50 --seed 42 \
  --benchmark-manifest ../datasets/benchmarks/identity-union-v4.json
.venv/bin/python -m finetune_data_lab.cli verify \
  runs/my-source-detection-100/dataset
```

完成恢复使用完全相同的构建参数，再追加 `--resume`。更换母包、来源、审计、规则、实现、目标、seed 或评估排除清单须另建运行。验证将重新读取本地来源，不重新下载或调用模型。

`score-detection-package DATASET --predictions FILE --output NEW-SCORE.json` 可对外部预测独立评分。当前本轮只做参考回放与构造错误，不运行生成／视觉评估模型。真实框架验收须使用本轮全部 100 条和相应旁路报告；包内导出时冻结的 `framework_preprocessing=not_run` 不在事后改写。

本轮工作目录为 `runs/bone-detection-scale100-v1`，验收目录为 `runs/bone-detection-scale100-review-v1`。构建、独立复核、框架、恢复、评分控制和发布的实际证据链接均见上文，各项绑定同一个包 manifest；共享入口和[版本验收回执](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/releases/bone-detection-v2.validation.json)可供其他子项目复用。

工程交付、自动来源／几何检查、真实训练预处理和训练收益分开报告。本轮已达到 100 条，仍未达到 1,000–3,000 条启动目标，也没有因此建立患者独立测试、临床诊断可靠性或跨模态诊断能力；下一阶段扩量前应优先处理[独立评估准备度报告](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale100-review-v1/patient-evaluation-readiness.md)列出的任务参考与患者／检查身份缺口。
