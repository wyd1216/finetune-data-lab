# 从胸片标注构建英文影像所见

`build-annotation-findings` 使用 ChestX-Det 的同一组图像，分别从类别、类别加框、类别加框及轮廓派生有来源依据的英文 Findings。主训练行的目标是注明覆盖范围的合成文本。项目继续使用同次检查原报告作为完整 RRG 的参考。

## 首批实测结果

在官方训练划分冻结的 100 张图中，覆盖 13 个来源类别。主训练集有 90 张不同胸片、90 条英文模板 Findings，其中 86 条使用轮廓条件，4 条使用合格的框条件。预先选定的 20 张模型对照图包含于这批候选，不增加独立图像数。[主清单](../../../runs/chestxdet-findings-v1/dataset/accepted.jsonl) · [完整计数](../../../runs/chestxdet-findings-v1/dataset/summary.json)

| 同一图像可见的证据 | 模板通过／100 张 | LLM 通过／实际返回 | 通过逐句校验的事实／要求的事实 |
| --- | ---: | ---: | ---: |
| 标签 | 90/100 | 20/20 | 39/39 |
| 标签与框 | 90/100 | 20/20 | 42/42 |
| 标签、框与多边形轮廓 | 86/100 | 6/18 | 36/61 |

**对来源标注的忠实度。** 10 张空标注图没有可写的断言，均未进入主集。4 张图的轮廓与来源框边界不一致，仅隔离其轮廓条件。86 张有效轮廓中，44 张增加了可表达的跨区范围，42 张仅增加几何证据。20 张模型对照图预留 60 个条件，2 个轮廓条件在调用前隔离。58 次实际调用全部返回并有用量记录，共 1,759,402 tokens，46 份文本通过。12 份被隔离的文本共涉及 25 个句子。逐句核对时，25 句的类别和图像分区均与来源对应，但都将疾病写成了跨区的主体。来源只能支撑已勾画的轮廓跨区。模型结果保留在独立对照文件中。[逐图证据](../../../runs/chestxdet-findings-v1/dataset/evidence.jsonl) · [逐条件模型对照](../../../runs/chestxdet-findings-v1/dataset/comparisons.jsonl)

**工程验收。** 禁用网络、来源获取和模型调用后，完成运行可按来源数据重算。对照恢复前后，293 个数据、模型和冻结选择文件的内容及修改时间一致。TRL 与 LLaMA-Factory 分别用真实 MedGemma 处理器在 CPU 上处理全部 90 条训练行，每套 12 批。两套框架的回答边界、图像、提示词和填充屏蔽均通过，全部选中样本通过无截断检查。[离线验收回执](../../../runs/chestxdet-findings-v1/acceptance.json) · [双框架报告](../../../runs/chestxdet-findings-v1/framework-preprocessing/report.json)

**医学正确性与训练效果。** 本批的参照是 ChestX-Det 既有标注。临床完整性、病灶实际范围以及下游模型训练收益仍待独立验证。候选按图像选择，独立患者数未知。本次未纳入外部真实报告对照或开展 SFT。

## 运行与离线验包

从项目根目录运行。首次运行需要访问作者标注和训练图像归档、已有 Codex 登录、项目共享的评估身份清单。训练模型参数不参与构建。

```bash
.venv/bin/finetune-data build-annotation-findings --run-dir runs/chestxdet-findings-v1
.venv/bin/finetune-data verify runs/chestxdet-findings-v1/dataset
.venv/bin/finetune-data build-annotation-findings --run-dir runs/chestxdet-findings-v1 --resume
```

默认源缓存为 `runs/chestxdet-source-v1`。首次读取固定 Git 版本的标注和许可证，验证摘要，然后对训练 ZIP 请求冻结成员的字节范围，检查文件名、长度和 CRC32。数据包记录原始 PNG 摘要与规范 RGB 像素摘要。标注作者、NIH 原始影像来源和仓库许可分别保留。已完成运行从本地证据重新计算，无需网络和模型调用。[ChestX-Det 作者仓库](https://github.com/Deepwise-AILab/ChestX-Det-Dataset/tree/d82eb07e66aae1423ba2502522bafaf10cdceb0d)

## 样本与证据

- 从官方训练划分按固定 seed 42 选取 45 张单实例、45 张多实例、10 张空标注。优先覆盖不同类别。先固定来源名称，再做像素查重、质量检查和模型调用。官方测试文件仅用于识别保留图像名称。已配置外部基准的字节或像素命中，以及批内像素重复，均整图隔离。独立患者数未知。
- 每个事实可用图像名、来源行摘要和零起始实例索引还原。类别对应 `syms[i]` 的来源肯定标签。框位置对应 `boxes[i]` 的纵向中点所在图像三分区。患者侧别、肺叶、疾病程度及物理尺寸没有相应字段支持。
- 轮廓对应 `polygons[i]`。在原图尺寸上去除连续同点和冗余闭合点，检查界内坐标、非零面积和包围边界与来源框各边相差至多 1 像素。保留原始源数据。按整数像素中心在原图栅格化，记录像素面积与各纵向三分区的前景计数。若至少两个区各包含该实例至少 10% 的前景，可表达轮廓横跨这些图像区域。10% 是工程表述规则，不代表医学严重度。
- 多个相同来源事实合并，同时保留全部实例索引。空标注意味着没有可写断言。每图选择最丰富的合格模板条件进入 `accepted.jsonl`，标签、框、轮廓条件的完整对照见 `evidence.jsonl`。固定任务指令仅列来源覆盖的类别，逐图事实和坐标不出现在 SFT 输入中。
- 另从单实例、多实例各预选 10 张进行真实 Codex 对照。每个合格条件独立运行，模型只看该条件的概念和事实。每个槽位最多调用一次，无重试，最多三路并行。累计报告或保守计入的用量达 200 万 tokens 时停止下一批调度。失败、未知用量、上限缺测以及语言核验未通过的结果均保留，模型版本以 CLI 能披露的范围为准。

## 质量与比较

`comparisons.jsonl` 保存逐条件的模型结果、事实 ID、句子核验结果和调用回执。英文核验逐句匹配有证据的概念和允许的表达，拒绝漏掉事实、重复、错绑和额外修饰。语法覆盖有限，未识别的正确改写也可能被隔离。`unsupported_sentences` 是未通过本地支持性校验的句数；方位、否定、单位标志用于定位这些句子中的风险词。不能把这些计数直接解释成医学幻觉率。

`summary.json` 汇总每种输入条件的分母、隔离原因、事实覆盖、重复句、与模板不同的文本数、用量和每条通过模型文本的平均 tokens。主训练清单与模型对照分别计数。主清单的 TRL 与 LLaMA-Factory 行位于各自的子目录。可使用已有入口执行 CPU 预处理：

```bash
.venv/bin/finetune-data verify-frameworks runs/chestxdet-findings-v1/dataset \
  --processor /path/to/local/medgemma-processor \
  --trl-python ../hf-finetune-lab/.venv/bin/python \
  --llamafactory-python ../llm-finetune-lab/.venv/bin/python \
  --max-samples 100 --batch-size 8 --timeout 900 \
  --output runs/chestxdet-findings-v1/framework-preprocessing
```

## 接入其他来源

`chestxdet.py` 负责样本读取、源版本绑定和类别语义映射。共用入口 `annotation_geometry.derive_positive_facts` 接收规范化的英文阳性概念、原始图像宽高、可选的像素 xyxy 框及逐实例对应的多边形。标签条件只需概念与宽高。受约束的表达与核验在 `findings_facts.py`，胸片试点的抽样、模型对照、导出和验包在 `annotation_findings.py`。第二套合成骨病灶词汇已覆盖三种输入的接口测试，真实数据验证范围为 ChestX-Det。新来源仍需实现读取、概念映射及对应坐标和断言语义的测试。当前轮廓输入为二维多边形，独立位图、RLE 和三维体素掩码需要相应的读取与几何验证。

## 同类项目与可借鉴的环节

- LLaVA-Rad 使用 GPT-4 从胸片标签生成合成报告，其中 CheXpert 标签派生的文本用于图像编码器训练。它提供了“标签到文本”的实例。不同训练阶段和监督信号的收益需要分别验证。[LLaVA-Rad 论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11962106/)
- CheXficient 在 NIH ChestX-ray14、VinDr-CXR 等缺少原始自由文本的数据源上用模板产生伪报告，可参考其结构化标签到文本的基线做法。[作者仓库](https://github.com/cwangrun/CheXficient#training)
- MAIRA-2 的 RadFact 分别检查逐句事实和空间定位，PadChest-GR 提供与所见句子对应的人工框。两者适合设计独立报告对照和空间核验，尚未用于本批评分。[MAIRA-2](https://www.microsoft.com/en-us/research/publication/maira-2-grounded-radiology-report-generation/) · [PadChest-GR](https://arxiv.org/abs/2411.05085)
