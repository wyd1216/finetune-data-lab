# 骨病灶来源参考定位：100 条扩量交付

日期：2026-11-04。已发布 [bone-localization-v2](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/releases/bone-localization-v2/)：**100 条坐标 SFT、100 张不同原始 XR，train=100，validation/test=0**。包含首版原有 10 条，当前定位数据总量为 100，而非 110。全部通过两套训练框架的实际预处理；尚未开展训练或建立独立医学标注准确率。

## 为什么扩量，以及没有改变什么

此前临床图文问答试产的来源证据不足，增加生成调用不能补出缺失的医学依据。本轮沿用已有原始矩形监督，把已经验收的定位路线从 10 条扩大至 100 条，检验更大范围的原图／标注绑定、坐标和训练预处理。它支持病灶位置任务，不代表良恶性诊断、CT/MRI 配对或完整辅助诊断数据已经建成。

在扩量之前，新增了来源参考定位评分、外部 GRAZ 校准和 BTXRD 身份审计。3 例真实 Codex 校准为 2 个有效框、1 次弃答，全部参考平均 IoU=0.317760，IoU≥0.5 为 1/3；不足以支持把模型预测作为可靠定位标签。因此本轮仍使用原始标注确定性派生答案，不以模型输出回填标签，详见[定位质量基线](BONE_LOCALIZATION_BASELINE.md)。8 例 GRAZ 保留材料没有用于本轮模型调用，也不进入训练。

## 自动步骤、动机与实际验收

| 步骤 | 动机 | 实际结果 |
| --- | --- | --- |
| 复验来源和全部区域 | 不能只看入选图片，忽略来源中的冲突或重复关系。 | 复验 3,746 行来源与质量索引、1,867 份区域 JSON／4,642 个形状；原件不改写。 |
| 固定配方和选择 | 扩量不应通过放宽形状或医学标准获得数量。 | 沿用 schema 6／`btxrd-source-localization-1`、seed=42 和来源类别轮换，当前严格候选仍为 1,485 张。 |
| 确定性派生及导出 | 训练目标必须与对应原图和原框一致。 | 选中 100 图，每图一条；仅一个矩形与一个兼容同标签多边形，按原图边界归一化至 0–1000。 |
| 独立自动复核 | 构建器自检不足以发现共同实现错误。 | 用另一套精确几何计算重推全部 100 条，逐字节核对原 JPEG／JSON，核对原表行、框和监督边界；无阻断项。这是工程复核，不是医学专家验证。 |
| 实际框架预处理 | 100 条中新出现的尺寸不能直接继承首批 10 条的空间变换结论。 | 全部 100 条通过真实 TRL 与 LLaMA-Factory 路径，检查实际像素、坐标、答案监督、屏蔽和截断。 |
| 完成恢复 | 恢复不应更换样本、重写文件或再次消费。 | 全来源与区域复验通过，222 个运行文件内容、大小、mtime 均不变，进程退出 0。 |
| 不可覆盖发布 | 各项目应共享同一冻结版本，并保留历史可追溯性。 | 发布 217 文件、35,571,014 bytes，发布前后逐文件摘要一致；原运行数据路径改为共享资产别名。 |

构建及恢复的模型调用、reported tokens、新下载量均为 **0**；没有新增人工逐例标注。此前基线校准的 3 次调用、82,177 reported tokens 单列，不算作本批标签生成。代理开发与代码复核的计算成本没有计入数据生产用量，不能由此称整个项目零成本。

## 数量、来源与版本重叠

| 指标 | 当前结果 |
| --- | --- |
| 定位任务行／不同原图 | 100／100；字节和规范化像素身份均不同。 |
| 训练／验证／测试 | 100／0／0；全部属于一个 BTXRD 保守来源组。 |
| 可靠患者／检查／独立病灶实例 | 均未知；不能用 100 张图替代这些数量。 |
| 原始来源类别 | benign 50、malignant 50，仅用于抽样及审计，不出现在训练问题和答案中；不是临床患病率。 |
| 原定位 v1 的保留情况 | 原 10 条、来源记录和原图字节完整保留；相对 v1 增加 90 条定位任务行。 |
| 与旧辅助集重叠 | 7 张训练图；任务目标不同，不能据任务行数声称都是新影像。 |
| 与全部 8 个既有骨肿瘤发布的重叠并集 | 16 张；相对全部旧训练图并集净增 84 张不同图像，新增采集为 0。 |
| 与冻结 GRAZ 原图／显示图身份重叠 | 未发现已知字节／像素身份匹配；不证明未知跨来源患者、裁剪或近重复互斥。 |

本包只有带原始病灶标注的来源阳性记录。没有经独立参考支持的“无病灶”或弃答训练目标；缺少区域 JSON、形状被排除或 AI 弃答都不能直接转成临床阴性标签。原始疾病类别也未被本项目重新医学验证。

## 两个训练框架的真实预处理

两套环境均只读取本地固定 MedGemma processor，未下载模型权重、未修改相邻训练项目，未启动训练。

| 项目 | TRL | LLaMA-Factory |
| --- | --- | --- |
| 版本 | TRL 1.16.0，transformers 5.20.2 | LLaMA-Factory 0.9.5，transformers 5.6.0 |
| 真实样本／图像 | 100／100，全部验收 | 100／100，全部验收 |
| 实际图像 batch | `[100,3,896,896]` | `[100,3,896,896]` |
| 答案监督 tokens | 1,897 | 1,897 |
| 提示／图像／padding 屏蔽、答案边界、无截断 | 全部通过 | 全部通过 |
| 实际像素相对各自独立整图缩放的最大误差 | 1.1921×10⁻⁷ | 1.1921×10⁻⁷ |

processor 固定快照为 `91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b`。验收使用 `medgemma-whole-image-localization-1`：整幅缩放至 896×896，关闭 pan-and-scan、裁剪、旋转、填充及额外像素预算缩放。

本批有效 `image_max_pixels=11019470`、`image_min_pixels=1`、`image_do_pan_and_scan=false`。首版 10 条的 `7759650` 只覆盖旧批，不能套用于当前 100 条。这里验证的是 worker 设置后的有效 processor profile，没有通过 YAML 启动训练；更换训练变换时必须重新验证坐标同步。

原图坐标逆映射最大边缘量化误差约 2.8815 像素，各边严格小于对应原轴长／1000；896 空间每边量化误差小于 0.896 像素。它们是编码量化误差，不是医学定位误差。两框架预处理合计约 44.06 秒，不构成训练速度或训练收益测量。

## 证据、复现和阶段结论

manifest SHA-256：`f11adc6e5ed1e50dda470c8c99fa92cc51dea74afdd601b30891bb76da15770f`。

工程回归 **2,006 项通过**。真实框架报告、独立自动复核、来源覆盖、恢复及发布记录均绑定该 manifest，汇总于[外部验收回执](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/releases/bone-localization-v2.validation.json)。包内 `framework_preprocessing=not_run` 是导出时的冻结状态，后续验收由旁路回执记录，未改写冻结包。

- [真实框架报告](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-localization-baseline-review-v1/scale100-frameworks/report.json)
- [独立自动工程复核](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-localization-baseline-review-v1/scale100-independent-review.json)
- [完成恢复记录](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-localization-baseline-review-v1/scale100-resume-verification.json)
- [共享发布摘要](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-localization-baseline-review-v1/publication.json)

在项目根目录可只读验证共享包：

```bash
.venv/bin/python -m finetune_data_lab.cli verify \
  ../datasets/bone_tumor/releases/bone-localization-v2
```

重新构建须使用新目录，保留任务配方、seed 和评估排除清单：

```bash
.venv/bin/python -m finetune_data_lab.cli build-localization \
  --index ../datasets/bone_tumor/curated/btxrd-quality-v1 \
  --run-dir runs/my-localization-100 --target 100 --seed 42 \
  --benchmark-manifest ../datasets/benchmarks/identity-union-v4.json
```

工程交付、自动几何检查及指定训练预处理已完成；医学可靠性、患者独立测试和训练收益尚未建立。本批是 XR＋文本指令的定位监督，不是 XR＋CT/MRI 的配对跨模态诊断集。当前 100 条仍未达到 1,000–3,000 条启动目标，1,485 张候选也不能当作已交付数量。

后续优先补充有原始参考支持的阴性／弃答材料，以及具可靠患者／检查标识、覆盖更接近目标疾病和解剖范围的独立评估来源；来源缺口应先做有界可行性检查。扩至 1,000 条前固定评估材料和训练变换，避免同时改变标签来源、任务与质量标准。
