# 1,000 条来源参考存在性与条件定位：扩量及实践验收

日期：2026-11-04。已发布 [bone-detection-v3](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/releases/bone-detection-v3/)，包含 **1,000 条／1,000 张不同训练 XR：500 条阳性定位＋500 条来源 normal 对照**。复用 BTXRD 原始监督，数据生产新增模型调用、影像下载、人工逐例标注均为 0，没有启动训练。

这是明确任务下的来源参考训练候选，达到该任务的 1,000 行工程量级；不是 1,000 位患者、独立医学验证的辅助诊断主集或同病例 XR＋CT/MRI 数据。可靠患者、检查、独立病灶数仍未知，全部 BTXRD 同一保守来源组，仅 train，validation/test=0。临床征象问答主集仍保留既有 1 条试点结果，不能用本包数量补称诊断能力就绪。

## 为什么采用这一步

上一轮 GRAZ 保留 8 例的来源阳性定位成功率为 2/8，其余为无目标或弃答，未提供把 Codex 输出直接作为可靠批量标签的依据。本轮优先复用已有原始框与显式来源正常类别，增加可追溯训练候选，同时检验千条规模的自动筛选、交付与真实框架预处理。既有来源监督仍可能有医学偏差，几何与工程验收不替代医学确认。

[来源可行性核查](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale1000-review-v1/source-feasibility.md)确认严格单框候选 1,485 图、来源正常单例候选 1,855 图。本轮先新建 500 图 schema 6 母包，实际来源类别 benign／malignant 各 250 图，再用 schema 7 派生 500 条定位答案，配合 500 条来源正常 no_target。类别只作旁路参考，不加入训练问题，也不扩写为良恶性诊断答案。50／50 比例是工程抽样，不是临床患病率。

## 自动执行步骤、动机与验收标准

| 步骤 | 解决的问题 | 实际验收 |
| --- | --- | --- |
| 冻结输入、来源与规则 | 扩量后混用旧成绩或改变准入标准会破坏可比性。 | 固定原来源、完整质量索引、正常审计、seed=42 与评估身份清单；旧发布文件逐项保存摘要。 |
| 先建阳性母包 | 旧母包只有 100 图，不能凭空提供 500 个原始框。 | 全 3,746 来源重验、1,867 区域／4,642 shape 审计，既有单矩形＋同标签包含 polygon 规则不变；交付 500 原图及原 JSON。 |
| 形成混合集 | 缺标、模型弃答或未知不能当成正常标签。 | 500 阳性保留原几何；500 正常须源表明确 normal、肿瘤／亚型旗标全零、全来源像素单例、质量合格、无区域且实际 JPEG 合格。 |
| 独立原件复核 | 构建和导出可能共享错误。 | 从原 XLSX XML、JPEG、LabelMe JSON 独立重算原值、像素与量化框；完整核对两种适配器、训练输入及历史重叠。 |
| 分批真实预处理 | 千条单批仅 float 图像张量就约 9 GiB，临时图像还会增加内存。 | 新可选 batch_size=64，全部 1,000 条共用固定整图 profile，两个真实框架各 16 批完整覆盖；任一批失败不报通过。 |
| 评分错误控制 | 全无目标、弃答或整图框可能产生误导成绩。 | 固定 1,000 存在性／500 阳性定位分母，6 组参考回放及构造错误均符合预期；没有推理模型调用。 |
| 完成恢复 | 恢复不能重复消费或静默改写收据。 | 两个已完成构建重新复验来源，全部运行文件 SHA256、大小和 mtime 不变，无新调用／下载。 |
| 版本发布 | 新规模不能覆盖旧包，也不能把多个版本相加为病例数。 | 独立发布 v3，逐文件大小／SHA256一致；旧发布保持冻结，新增索引条目与外置回执。 |

原矩形以连续图像边界按宽高量化至 0–1000，最小边 floor、最大边 ceil，不修改原图、原 JSON 或原坐标。答案只有 localized＋bbox 或无框 no_target；abstain 仍仅是推理协议，未生成没有可靠参考的弃答训练标签。来源 normal 不证明患者无癌或没有所有骨异常。

## 实际规模与历史关系

| 项目 | 实际结果 |
| --- | --- |
| 训练行／不同训练图 | 1,000／1,000，字节与规范化像素身份均唯一。 |
| 监督组成 | localized=500，no_target=500，abstain=0。 |
| 划分／来源组 | train=1,000，validation/test=0；一个 BTXRD 保守来源组。 |
| 患者／检查／独立病灶 | 未知，不用图像数代替。 |
| 物理 JPEG／额外母包审计图 | 1,000／0；500 图母包均被本任务选中，只复制一次。 |
| 与既有训练发布并集的交集／净新增 | 189／811 张不同训练图，原来源本地已取得，不是新下载。 |
| 冻结评估身份 | 全来源已记录字节／像素身份交集为 0；不证明未知跨来源患者或任意裁剪互斥。 |

旧 v2 的 100 张训练图全部保留（50 阳性＋50 来源正常），共同图像的答案和原框语义不变；只有 50 条正常样本 ID 相同，阳性因母包摘要变化产生新 ID。实际关系由[独立复核](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale1000-review-v1/independent-review.json)逐项保存；不能把 v2＋v3 相加成 1,100 个独立病例。所有历史版本的并集只计算真实 train 引用，不递归加入母包审计文件。

## 两个框架的全量实测与项目改进

| 框架 | 样本／图像 | 实际批数 | 像素／阳性几何检查 | 答案监督 tokens |
| --- | --- | --- | --- | --- |
| llamafactory | 1000／1000 | 16（64 条×15＋40 条） | 1000／500 | 16954 |
| trl | 1000／1000 | 16（64 条×15＋40 条） | 1000／500 | 16954 |

两套框架合计约 **272.98 秒**，复用原固定 MedGemma processor 与各自已安装依赖，未加载模型权重或执行训练。两者均验证提示、图像和 padding 屏蔽、完整 JSON 答案边界及无截断；合成多图逆序和截断反例仍独立检查。实际张量是逐批 [64,3,896,896]、末批 [40,3,896,896]，没有分配一个 [1000,3,896,896] 总张量。

本批按全部 1,000 图配置有效 `image_max_pixels=14783040`、`image_min_pixels=1`；关闭 pan-and-scan、裁剪、旋转和图像填充，整幅缩放至 896×896。旧 100 条的 11019470 不能替代本次实际 profile；改变空间变换须同步坐标并重新验收。该参数是本轮变换验收记录，不是模型准确率或通用训练推荐。

新增 `verify-frameworks --batch-size B` 保留默认单批兼容，先对全部所选样本配置同一 profile，再按原适配器顺序真实加载、处理、collate 并逐项检查。批次范围、样本 ID、图像、profile、漏尾、重排、重复和失败均有阻断；[完整回归](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale1000-review-v1/pytest.log) **2,332 项通过**，只改动验收器、CLI 与对应测试，没有改变医学准入或源标签规则。[独立设计审查](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale1000-review-v1/framework-batching-design-review.md)与[真实框架报告](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale1000-review-v1/frameworks/report.json)分别保存。

LLaMA-Factory 目前每批重新处理累计前缀，这是降低实现风险的最小版本，时间开销约 O(N²/B)；本轮时延已经实测，后续更大规模可改为一次预处理后分批 collate，并重新验收。每批 profile 不变，不能通过降低样本数或只测前几条宣称千条兼容。

## 恢复、发布和用量

[恢复回执](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale1000-review-v1/resume-verification.json)分别记录母包和混合包的只读重验；[发布记录](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale1000-review-v1/publication.json)确认 1531 个文件、272,950,725 bytes 完整保留，运行路径以相对符号链接指向共享版本。包内导出时的 `framework_preprocessing=not_run` 保持原字节，后验成绩写入[外置验收回执](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/releases/bone-detection-v3.validation.json)。

本轮数据生产模型调用、reported tokens、影像下载、人工逐例标注、训练启动均为 0；代理开发与本地预处理计算开销没有换算美元，不称整个项目零成本。原 GRAZ 11 次推理的历史用量和已曝光状态保持不变，评估图与派生预测不进入本训练包。

## 复现

在项目根目录运行，输出须选用新的目录，原来源和审计为只读输入：

```bash
.venv/bin/python -m finetune_data_lab.cli build-localization \
  --index ../datasets/bone_tumor/curated/btxrd-quality-v1 \
  --run-dir runs/my-localization-500 --target 500 --seed 42 \
  --benchmark-manifest ../datasets/benchmarks/identity-union-v4.json
.venv/bin/python -m finetune_data_lab.cli build-detection \
  --positive-package runs/my-localization-500/dataset \
  --index ../datasets/bone_tumor/curated/btxrd-quality-v1 \
  --absence-audit runs/btxrd-supervision-audit-v1 \
  --run-dir runs/my-detection-1000 --positive-target 500 --negative-target 500 --seed 42 \
  --benchmark-manifest ../datasets/benchmarks/identity-union-v4.json
.venv/bin/python -m finetune_data_lab.cli verify-frameworks runs/my-detection-1000/dataset \
  --processor /path/to/local/medgemma-processor-snapshot \
  --trl-python ../hf-finetune-lab/.venv/bin/python \
  --llamafactory-python ../llm-finetune-lab/.venv/bin/python \
  --max-samples 1000 --batch-size 64 --timeout 1800 --output runs/my-detection-1000-preprocessing
```

构建使用完全相同参数加 `--resume` 可复验完成运行；框架验收输出另选目录，不覆盖已有验收证据。具体真实命令和固定处理器摘要见[运行命令](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-scale1000-review-v1/framework-command.json)及框架报告。

## 当前可以开展什么，下一步优先什么

本包已通过来源／几何工程检查和指定真实训练预处理，可供后续受控的来源监督训练实验；训练尚未执行，也没有证明微调收益。通用医学征象、确诊良恶性、同病灶跨模态关联、可靠患者数以及临床正负参考仍有缺口。

继续建设应优先取得**任务匹配、患者可分组的独立正负评估来源**，在已冻结的来源评估上设计基线／微调对照，之后再决定是否扩大到 3,000 条或扩展临床任务。无需仅为达到更大条数继续复制问法或反复购买同一来源生成；后续训练仍须另行明确实验范围，不由本轮数据准备自动启动。
