# 骨肿瘤来源参考：存在性与条件定位混合试产

日期：2026-11-04。本轮目标为 **10 条阳性定位＋10 条来源正常对照**，使用独立 schema 7／`btxrd-source-detection-1`。这是 XR＋文本指令的来源参考监督，不是 CT/MRI 配对、病理确诊或患者独立诊断数据。

## 为什么新增独立配方

原 schema 6 只要求四整数框，不能表达“无目标”。把空框或 null 填进旧配方会混淆不存在、无法判断与格式错误。本轮复用原阳性框及明确来源正常类别，增加带状态的目标；旧 100 条定位数据和历史评估结果保持冻结。

人工没有新增逐例标注。阳性来自已验证的原始矩形和同标签兼容多边形；正常对照来自作者原表的明确正常类别，不由缺少区域标注或模型弃答推断。原始标签、任务目标及工程评估分别保存，来源参考仍可能存在医学错误。

## 答案、监督与模型输入

| 情况 | 规范答案 | 本轮监督依据 |
| --- | --- | --- |
| 来源阳性且有可用原框 | `{"state":"localized","bbox":[xmin,ymin,xmax,ymax]}` | 原 schema 6 母包的图像、原 JSON 和几何收据，完整重推坐标。 |
| 来源定义的无肿瘤对照 | `{"state":"no_target"}` | 原表 normal、所有肿瘤／亚型旗标为 0、既有质量合格、完整来源像素组单例且没有原区域标注。 |
| 无法判断 | `{"state":"abstain"}` | 仅保留为推理输出；没有可靠参考，不生成该类训练目标。 |

框仍按原图连续边界归一化到 0–1000，最小边 floor、最大边 ceil；没有裁剪、合框或修改原坐标。no_target／abstain 不允许附 bbox，即使为 null；错误、空响应和缺测也不转换为这两个状态。

所有训练问题相同，只附一张原始图像及指令；原类别、原表、图注、标注坐标和审计凭据不进入问题。来源原图不增加标注叠加；这不保证原作者影像里没有既有箭头或其他标记。训练答案使用固定紧凑 JSON；评分允许 JSON 的空白和键顺序变化，仍拒绝重复键、额外结论、浮点／布尔坐标及退化框。

no_target 只表示本数据集任务范围的来源正常类，不表示没有其他骨异常、患者无肿瘤或随访确诊阴性。当前没有弃答监督，不能据协议允许 abstain 就声称已训练或验证可靠拒答能力。

## 自动流程、动机与验收

| 阶段 | 动机 | 验收要求 |
| --- | --- | --- |
| 复验审计与整个来源 | 局部抽样不能发现来源中的标签冲突、重复及评估重叠。 | 复验完整原表、质量索引及实际来源图像；整来源命中评估身份时，包括旧阳性在内全部阻断。 |
| 固定选择 | 不按输出挑样本，也不通过未知标签凑数。 | seed=42，阳性沿来源类别轮换，正常对照从全源单例候选稳定排序；不足按 partial 报缺口。 |
| 新契约派生 | 原类别不能被扩写成医学结论。 | 确定性构造 localized／no_target，未知、缺标和弃答不生成标签，所有 JPEG 字节保持原样。 |
| 便携导出 | 验证不能依赖本地目录或只相信自签摘要。 | 母包复制一次至 `positive_reference/`，正常原图另存；利用母包携带的完整原表／来源行重推全部目标和两种适配器。 |
| 实际框架预处理 | 新状态和正常图也可能出现答案截断或错误像素变换。 | 两套真实框架核验全部混合样本、所有图像像素与监督边界；仅阳性额外核验坐标。 |
| 完成恢复 | 恢复不能更换数据或自动补写受损收据。 | 重推完整来源并校验 invocation、source_verification、dataset 和 result；已完成文件字节与 mtime 不变。 |
| 新版本发布 | 旧定位配方和新混合配方不能混淆计数。 | 以新共享版本发布，记录母清单、图像重叠、实际通过项和未验收能力。 |

所有记录保留 BTXRD 同一来源组、train-only，患者／检查／独立病灶数量未知。正常类候选的 1,855 条是可筛选上界，不是本轮交付量；少量平衡试产也不代表临床患病率。

## 复现与评分

在项目根目录选择新运行目录：

```bash
.venv/bin/python -m finetune_data_lab.cli build-detection \
  --positive-package ../datasets/bone_tumor/releases/bone-localization-v1 \
  --index ../datasets/bone_tumor/curated/btxrd-quality-v1 \
  --absence-audit runs/btxrd-supervision-audit-v1 \
  --run-dir runs/my-source-detection \
  --positive-target 10 --negative-target 10 --seed 42 \
  --benchmark-manifest ../datasets/benchmarks/identity-union-v4.json
.venv/bin/python -m finetune_data_lab.cli verify runs/my-source-detection/dataset
```

同参数追加 `--resume` 复用并复验已完成结果。母包、原来源、审计、任务、数量、种子、排除清单或实现变化时须另建运行。纯来源派生不调用生成／评估模型，不增加 API 配置或下载影像，也不启动训练。

`score-detection-package DATASET --predictions FILE --output NEW-SCORE.json` 先完整复验 schema 7，再按实际答案协议评分。预测 JSONL 每行使用 `{"id":"样本ID","answer":"模型原始JSON回答"}`；执行失败使用 `id`、`state=error` 和可选字符串 `error_reason`。非法旧数组不能被重新解释为有效框，弃答不能算正确阴性；参考回放仍只是工程控制。只验证原 JSON／Pillow 加载不代表训练框架预处理通过。

监督审计和患者来源边界见[上一阶段报告](BONE_NEGATIVE_SUPERVISION_READINESS.md)；完整状态字段见[格式契约](format_contract.md)。新包的自动工程检查、两框架预处理、医学准确率和训练收益分别记录。

## 实际验收与交付结果（2026-11-04）

本轮已构建 **20／20 条：10 条原阳性定位＋10 条来源正常对照**，含 20 张不同字节和像素身份的 JPEG，全部为 train；validation／test 均为 0，弃答训练参考为 0。患者、检查和独立病灶数量仍未知。本轮模型调用、影像下载及训练均为 0；没有执行 AI 医学评估，不能把工程检查通过称为自动医学质量全部通过。

[独立复验记录](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-review-v1/independent-review.json)逐项核对了原 XLSX 字面标签、10 条正常监督的全部存在性旗标与完整原始像素组、20 张实际 JPEG 字节／像素／尺寸／EXIF，以及 10 条阳性原 JSON 与外接框。母包 37 个文件逐字节一致，原 10 条阳性全部复用。完整 3,746 条来源身份与冻结评估清单比较，已记录字节／像素重叠为 0；这不证明未知患者身份、任意裁剪或重编码也已排除。独立复验无阻断项，原输入保持不变。

| 实际训练预处理路径 | 样本／图像 | 答案监督 tokens | 图像批次形状 | 像素／阳性几何检查 |
| --- | --- | --- | --- | --- |
| TRL | 20／20 | 338 | `20 × 3 × 896 × 896` | 20／10，均通过 |
| LLaMA-Factory | 20／20 | 338 | `20 × 3 × 896 × 896` | 20／10，均通过 |

两套真实路径均验证完整 JSON 答案边界、问题／图像／padding 掩码与无截断；像素张量对独立整图缩放参考的最大误差为 `1.1920928955078125e-7`，两框架验收合计约 **29.10 秒**。本批有效 profile 为 `image_max_pixels=7759650`、`image_min_pixels=1`，只适用于本批所验收的原图及固定 MedGemma processor 设置；不能借用旧 100 条定位包的 `11019470` 或推论任意默认训练配置均通过。版本、实际字段和逐框架结果见[真实框架摘要](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-review-v1/framework-summary.json)。预处理通过没有启动训练，也没有建立训练收益。

[评分控制](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-review-v1/score-controls.json)使用真实包中的参考回放及构造输出，**不是模型准确率**。参考回放的存在性 utility 和阳性 IoU 为 1；全部输出整图框时，10 条正常参考全部误报，阳性平均 IoU 仅约 `0.06145`。全部输出 no_target 会漏掉 10 条阳性；全部弃答为 0 次有效判定，旧数组输出为 20 条无效，缺测为 20 条缺测。存在性按固定 20 条参考、定位按固定 10 条阳性参考报告；弃答、无效及缺测不降低分母，也不能当正确阴性。IoU 阈值只是几何描述，不是临床合格线。

完整回归为 **2,256 passed，64.46 秒**，见[测试日志](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-review-v1/pytest.log)。同参数完成恢复重新核验全来源、区域及包收据，进程成功退出；全部 65 个运行文件的 SHA256、大小与修改时间均保持不变，新增模型／影像下载为 0，见[恢复验收](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-review-v1/resume-verification.json)。

本批与此前 9 个训练发布版本合并去重后，重叠 **11 图**，净新增 **9 图**。旧 100 条定位包保持不变；新配方的 20 条不能加成“120 个独立病例”，也不能据多个任务行重复统计独立患者。来源 normal／肿瘤标签仍是作者参考，不是独立医学真值。

已发布至[共享 bone-detection-v1](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/releases/bone-detection-v1)，发布验收另见[版本回执](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/releases/bone-detection-v1.validation.json)。包内 61 个文件发布前后逐一核对大小与 SHA256，原运行保留相对符号链接；实际清单摘要为 `5be738e60045bc4fea6d61a254b193c6b590585a55239a712c32d0cf83e751ef`。完整运行包见[本次 dataset](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-detection-pilot-v1/dataset)。本阶段完成的是来源参考监督工程交付及实际训练预处理验收，独立医学可靠性、拒答能力和下游训练收益仍未验收。
