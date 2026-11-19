# finetune-data-lab

本项目遵循两项核心准则：

1. **建设 AI 驱动的数据集工程流水线。** 构建 AI-Driven Dataset Engineering Pipeline，主要服务于多模态医疗 AI 大模型的数据准备。
2. **任务驱动的最大程度自动化与最小人工负担。** 用户描述任务、目标能力和必要约束；系统尽可能承担调研、检索、采集、整理、标注处理、验证和交付，人工主要参与必要的关键选择。

数据工程主流程为：

**数据采集 → 预处理 → AI 标注／合成 → 质量评估 → 数据筛选 → 数据集交付。**

系统优先寻找任务适用的可靠监督信号，可复用可信现有标注，也可使用有依据、经过验证的标签派生或 AI 合成，不将新增人工逐例标注和逐条审核作为默认生产步骤。确需人工选择时，提供可比较方案、推荐项及依据；证据不足或冲突的样本自动隔离，不为凑数量降低质量标准。

以任务适用性、证据可靠性、可追溯性、可复现性、训练适配及单位合格样本成本衡量进展，并将自动完成比例、人工介入次数和人工耗时纳入后续方案评价。这些是项目的发展准则；实际执行仍以已支持的来源和任务范围为准，新增能力须经实现与验收。完整项目规则见 [AGENTS.md](../../../AGENTS.md)。

首个任务是胸片视觉问答，近期默认通过本机 **Codex Agent / `codex exec`** 完成规划、合成和评估，复用已有登录，不需要 API key。OpenAI 兼容 API、NVIDIA Data Designer、Data-Juicer 保留为可选适配。任务配方和工具选择均可根据实测结果演进；生产过程中不要求人工逐例标注。

骨病灶病例诊断最新[续批交付](../recipes/BONE_DIAGNOSIS_EXPANSION.md)为 **24来源病例组／45行**（训练37、验证6、测试2），本轮净新增18病例组。已通过全量真实双框架预处理；主集规模仍为partial，患者数未知，未启动训练。共享包为[bone-case-diagnosis-v2](../../../../datasets/bone_tumor/releases/bone-case-diagnosis-v2/)，包含旧v1，不能叠加计数。

非商业研究包 v3 累计 74 个来源病例组、145 条样本。训练 103 条、验证 22 条、测试 20 条。本轮新增 24 条训练样本，距千条目标还差 897 条。全部样本通过双框架预处理。 [扩充报告](../recipes/BONE_DIAGNOSIS_RESEARCH.md)

## 标注驱动的英文胸片 Findings

使用 `finetune-data build-annotation-findings` 从 ChestX-Det 类别、框和轮廓构建限定范围的影像所见。首批以相同 100 张胸片比较三档证据，预选 20 张另做真实 LLM 对照。主训练行采用可逐句重推的英文模板。来源、证据字段、离线验包和双框架预处理命令见[构建与验收说明](../recipes/ANNOTATION_FINDINGS.md)。

## 快速开始

需要 Python 3.11、uv 和已登录的 Codex CLI（本机验收版本 0.166.0）。

```bash
cd /data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab
uv sync --locked
uv run --locked finetune-data doctor --config configs/default.yaml
uv run --locked pytest -q
```

运行一个小规模真实闭环：

```bash
uv run --locked finetune-data run \
  --config configs/smoke.yaml \
  --run-dir runs/my-first-run \
  --target 1 \
  --task '从公开真实胸片及其报告或图注构建英文视觉问答。问题聚焦图像中可见的部位、投照方式或影像表现，答案必须有原始证据支持。'
```

常规构建使用 `configs/default.yaml`，默认目标 100 条；可用 `--target`、`--language`、`--modality`、`--disease` 覆盖。支持 `--task-file task.txt`。初始配置不含 API 密钥或付费 API 配置。

需要排除评估基准时，先运行下文 `benchmark prepare`，再使用包含身份清单的 `configs/acceptance.yaml`，或设置 `--benchmark-manifest`。默认配置的空清单不承诺已排除尚未配置的外部基准。

```bash
# 中断后以完全相同的任务、配置和参数恢复
uv run --locked finetune-data run --resume \
  --run-dir runs/my-first-run --config configs/smoke.yaml --target 1 \
  --task-file task.txt

# 完整数据包验证：摘要、路径、划分，以及实际 datasets/Pillow 加载
uv run --locked finetune-data verify runs/my-first-run/dataset

# 离线自造图像与固定响应演练；不是医学数据或真实 AI 验收
uv run --locked finetune-data demo

# 只检查真实来源采集，不调用模型
uv run --locked finetune-data discover --config configs/smoke.yaml \
  --query 'chest radiograph opacity'
```

退出码：`0` 完成／验证通过；`2` 有限额内的部分交付或没有合格样本；`1` 配置错误或运行失败。质量门槛不会因数量不足而降低。

## 自动化边界

- **任务规划**：Codex 把描述转换为 `TaskSpec`。模型只能生成结构化数据，不能执行采集代码或更改项目策略。语义要求由模型评估；字面词过滤仅用于用户明确提出的硬性要求。
- **Hugging Face**：自动搜索公开数据集，加入任务派生的简短模态词，读取许可与 viewer 行；支持显式 image/images/img/radiograph 和 report/caption/findings/impression/description 列。未知许可、gated/private、需要执行脚本及不支持的结构自动跳过。
- **PMC**：ESearch 显式按 relevance 排序，并在查询之间分配候选配额；随后使用当前官方 Cloud Service 的文章元数据、JATS 和配对图片。旧 OA Web Service 已停用，项目不使用该旧接口或文章网页抓取。[PMC 当前接口](https://pmc.ncbi.nlm.nih.gov/tools/developers/)
- **图像处理**：真实 PNG/JPEG 保留原始字节；PMC 常见 WebP 转为 PNG，保留原始文件、摘要及转换记录。不生成医学图像；生产任务暂不处理 DICOM、三维或动画。单独的 BSTT_CT 参考适配仅将固定 MHD／RAW 序列转换为评估用二维切片，见 [CT 空间验收](../evaluation/CT_REFERENCE_VALIDATION.md)。
- **质量门槛**：结构与证据引用检查 → 文本证据评估 → 仅给图像、问题和候选答案的视觉评估。视觉评估不传入报告或证据引用。支持性、一致性、相关性和视觉可回答性全部通过且问题质量至少 4/5 才接受。
- **防泄漏**：生成前按已知患者、检查、文章、字节摘要和 EXIF 方向规范化后的 RGB 像素摘要建立连通组。派生问答继承划分；冲突组隔离。配置基准清单时排除与其相连的整组记录。像素摘要能发现像素完全相同但容器编码不同的图片，不声称检出裁剪、重压缩或感知近重复。
- **失败处理**：限次重试、逐问答检查点和模型响应缓存；坏样本隔离；数量不足明确 `partial`，并保留通过样本和拒绝原因。模型评估不等同医学专家标注，数据卡明确记录生成与评估方式。

首版在已实现的公开服务连接器内自动发现来源。任意网站、任意数据集结构以及任何医学任务的自动适配仍属于后续扩展。

## 后端与限额

| 配置 | 执行方式 | 安装 |
|---|---|---|
| `configs/default.yaml` | Codex Agent＋内置确定性校验 | `uv sync --locked` |
| `configs/curation.yaml` | Codex Agent＋真实 Data-Juicer 文本规范化算子 | `uv sync --locked --extra curation` |
| `configs/api.example.yaml` | NVIDIA Data Designer＋OpenAI 兼容模型端点 | `uv sync --locked --extra api` |

使用可选依赖时，后续 `uv run` 也加对应 `--extra`，或直接使用 `.venv/bin/finetune-data`。全部可选引擎：`uv sync --locked --extra engines`。

Data-Juicer 适配保留原始证据，单独保存规范化文本；医疗配对、分组和质量门槛在本项目定义。首版启用的成熟算子是空白规范化，其余通用清洗／去重能力按数据需求增补，不自动调用未经配置的算子。Data Designer 0.9.7 的单记录分析与 pandas 3 不兼容，因此 API extra 锁定 pandas 2.x。[Data-Juicer](https://github.com/datajuicer/data-juicer)、[Data Designer](https://github.com/NVIDIA-NeMo/DataDesigner)

Codex 每次调用使用临时工作目录、只读沙箱、JSON Schema 和显式图片附件；关闭 shell、应用、插件、网络搜索及多代理工具。它是独立推理上下文，不是医学专用模型。生成与评估可分别配置 Codex 模型，未指定时记录为未解析的 Codex 默认模型。调用方式采用官方非交互接口。[Codex 官方文档](https://learn.chatgpt.com/docs/non-interactive-mode)

公共推理契约为 `InferenceBackend.structured(...)`，角色分为 `planner`、`generator`、`evidence_judge`、`visual_judge`。为兼容既有配置，前两者使用 generator 配置，后两者使用 judge 配置；旧 `judge` 调用别名保留。角色不同不代表模型不同。生成和两路评估使用相同的有效任务约束，视觉评估仍不接收来源报告。

- 默认上限：1,000 次 Agent 进程调用，累计报告用量 1,000,000 tokens；每次 180 秒，失败最多重试两次。
- Codex 上限约束的是进程调用次数；单次 CLI 内部用量无法在运行中精确截断。累计 token 达到上限后不启动下一次调用；缺少用量时保守计入 32,768 tokens。订阅额度／费用由 Codex 账户管理，项目不宣称硬性美元上限。
- API 路径要求一次性配置两个模型端点、密钥的环境变量名、实际 token 价格及正数美元预算。每个网络请求（包括 SDK 重试）先预留额度；超时等未知用量保守计费。不从 Codex 登录中提取 API 凭据。
- 下载默认上限 500 MB；候选来源 30 个、证据记录 300 条；每条最多生成 2 个问答。小规模配置采用更低上限。

工具选择记录见 [架构取舍](ARCHITECTURE.md)。当前没有实验证据表明为单行推理引入 Data Designer，或为空白规范化引入 Data-Juicer，会改善医学质量。保留适配但不设为核心要求；Easy Dataset 亦不进入近期主流程。

## 骨病灶病例诊断

当前诊断数据主线使用独立 `run-bone-diagnosis`：复用冻结 MultiCaRe 检索线索与原始 PMC 图文，以明确病理／临床终诊形成来源参考诊断预测；同时交付纯影像及可用的诊断前背景视图。首批目标20病例组，14／3／3划分，未知患者数不以图像或问答条数替代。原始证据、AI抽取和复核结果分开保存，数量不足按预算partial交付。流程、预算、验收和真实结果见 [病例诊断配方](../recipes/BONE_CASE_DIAGNOSIS.md)。现有定位与可见征象问答保留各自独立用途。

首轮实际交付 **6病例组／10输入样本**：5训练病例对应8行，1验证病例对应2行，测试0；5个来源报告病理确诊、1个临床终诊。全部10行通过真实双框架预处理，包位于共享 `../datasets/bone_tumor/releases/bone-case-diagnosis-v1/`。100候选文献上限已到，状态为partial，尚未达到20病例目标或验证训练收益。

## 骨病灶来源参考定位

`build-localization` 可复用 BTXRD 的原始矩形与多边形，自动完成全来源几何审计、严格筛选和坐标 SFT 交付。它使用独立 schema 6，原图和原标注不改写，目标由原坐标确定性派生，不调用生成模型。首版只接受一个矩形和一个几何兼容的同标签多边形，重复别名组保守排除；患者身份未知，全部同组且仅 train。疾病类别只留审计，不扩写为诊断答案。

```bash
uv run --locked finetune-data build-localization \
  --index ../datasets/bone_tumor/curated/btxrd-quality-v1 \
  --run-dir runs/my-localization --target 10 --seed 42
uv run --locked finetune-data verify runs/my-localization/dataset
# 以完全相同参数追加 --resume，可复验并复用已完成包
```

坐标是连续图像边界按 0–1000 量化的 `[xmin,ymin,xmax,ymax]`，最小边 floor、最大边 ceil。导出包保留原始 JSON、原表、来源摘要、全来源质量决策及逐例审计。真实训练预处理须使用已验收的整图变换 profile，不能任意裁剪、旋转或开启 pan-and-scan 后继续沿用原答案。工程检查、医学准确率和训练收益分别验收，见[定位构建报告](../recipes/BONE_LOCALIZATION_BUILD.md)及[格式契约](format_contract.md)。

当前 [bone-localization-v2](../../../../datasets/bone_tumor/releases/bone-localization-v2/) 已交付 **100 条／100 图、train-only**，包含首版原 10 条，总量不是 110。全部通过 TRL 和 LLaMA-Factory 的真实 MedGemma 整图预处理；2,006 项工程回归通过，本批构建模型调用／新下载均为 0。全来源严格候选仍为 1,485 张；100 条相对全部旧骨肿瘤发布净增 84 张不同训练图，与旧辅助集重叠 7 图。患者／检查／独立病灶数未知，尚无独立医学验证、阴性定位监督或训练收益证明。当前整图 profile 的有效 `image_max_pixels=11019470`，不能套用旧 10 条的面积上限。详见[100 条扩量报告](../recipes/BONE_LOCALIZATION_SCALE100.md)和[外部验收回执](../../../../datasets/bone_tumor/releases/bone-localization-v2.validation.json)。历史 [v1](../../../../datasets/bone_tumor/releases/bone-localization-v1/) 及其验收保持冻结。

可用 `score-localization` 评估每个样本的一条预测：输入 JSONL 含 `id`、`status=prediction` 和严格 JSON 数组形式的 `answer`；显式弃答使用 `status=abstain`，执行失败使用 `status=error`。缺失、无效及弃答分别计数，全部参考分母固定；参考回放不是模型准确率。

```bash
uv run --locked finetune-data score-localization \
  ../datasets/bone_tumor/releases/bone-localization-v2 \
  --predictions runs/my-localization-predictions.jsonl --output runs/my-localization-score.json
uv run --locked finetune-data benchmark prepare-localization \
  --parent ../datasets/benchmarks/graz-bone-reference-v1 --output runs/my-localization-reference
uv run --locked finetune-data benchmark evaluate-localization runs/my-localization-reference \
  --config configs/graz-localization-benchmark.yaml --run-dir runs/my-localization-calibration
```

新定位参考保留原始 GRAZ 患者划分，单框任务可用 3 张 calibration 和 8 张 holdout；默认只评估 3 张校准图，模型不接触参考坐标。该儿童腕部来源参考不替代 BTXRD 医学验证或患者级划分，方法及实际结果见[定位质量基线](../evaluation/BONE_LOCALIZATION_BASELINE.md)。

此前[阴性监督与患者分组审计](../sources/BONE_NEGATIVE_SUPERVISION_READINESS.md)找到 **1,855 条明确来源正常类候选**；该审计阶段没有生成新训练样本，可靠弃答真值仍为 0，BTXRD 患者／检查未知。`audit-bone-supervision --index INDEX --output NEW-RUN`、`verify-supervision-audit RUN` 和 `score-detection` 将无目标、弃答及缺测分开，原 schema 6 不变。GRAZ 元数据审计排除原冻结 12 患者的全部 39 图后，留下 17 图／10 个来源患者候选，未下载或宣称原图／标注通过；该阶段 2,145 项回归通过。

## 来源参考存在性与条件定位

`build-detection` 使用独立 schema 7，把原阳性框和来源明确正常对照组成同一任务。答案分别为 `{"state":"localized","bbox":[xmin,ymin,xmax,ymax]}` 与 `{"state":"no_target"}`；无目标、弃答、无效和缺测分别记录。正常类只表达 BTXRD 的来源类别，不能推导患者无肿瘤或没有其他骨异常；当前不生成弃答训练真值。阳性母包完整保存在 `positive_reference/` 供便携复验，原图、原标注及旧 schema 6 保持不变。

```bash
uv run --locked finetune-data build-detection \
  --positive-package ../datasets/bone_tumor/releases/bone-localization-v1 \
  --index ../datasets/bone_tumor/curated/btxrd-quality-v1 \
  --absence-audit runs/btxrd-supervision-audit-v1 \
  --run-dir runs/my-source-detection \
  --positive-target 10 --negative-target 10 --seed 42 \
  --benchmark-manifest ../datasets/benchmarks/identity-union-v4.json
uv run --locked finetune-data verify runs/my-source-detection/dataset
uv run --locked finetune-data score-detection-package \
  runs/my-source-detection/dataset \
  --predictions runs/my-detection-predictions.jsonl --output runs/my-detection-score.json
```

上述命令需要已完成的原来源、质量索引、正常类审计和阳性母包；同参数追加 `--resume` 可复验恢复。评分输入每行是 `id` 与字符串 `answer`，执行失败使用 `state=error`。旧裸坐标数组不符合此任务协议。

新发布 [bone-detection-v3](../../../../datasets/bone_tumor/releases/bone-detection-v3/) 为 **1,000 条／1,000 张训练 XR，500 条定位＋500 条来源 normal 对照**；全部通过两框架各 16 批真实预处理，2,332 项完整回归通过。与此前训练发布并集重叠 189 图、净新增 811 图，不能与旧版本相加为独立病例。数据生产新增模型调用／影像下载为 0，全部 train，患者／检查未知；医学可靠性、临床诊断主集与训练收益仍未验收。详见[千条扩量及实践报告](../recipes/BONE_SOURCE_DETECTION_SCALE1000.md)和[版本回执](../../../../datasets/bone_tumor/releases/bone-detection-v3.validation.json)。

此前 [bone-detection-v2](../../../../datasets/bone_tumor/releases/bone-detection-v2/) 为 **100 条／100 张训练图，50 条阳性定位＋50 条来源正常对照**，全部通过 TRL 和 LLaMA-Factory 的真实 MedGemma 整图预处理。旧 v1 的 20 张训练图及目标内容全部保留，与所有历史训练发布重叠 60 图，净新增 40 图；不能累计成 120 个独立病例。完整阳性母包另附 50 张未用于本任务训练的审计图，物理 JPEG 共 150 张。全部仍为 train，可靠患者／检查数未知，不能随机拆图宣称患者独立。数据构建新增模型调用／影像下载为 0，沿用 155 个文件不变的 2,256 项通过测试基线，本轮没有改动运行代码或重新执行全量测试。独立医学可靠性和训练收益仍未验收，没有启动训练。详见[100 条混合扩量报告](../recipes/BONE_SOURCE_DETECTION_SCALE100.md)和[版本验收回执](../../../../datasets/bone_tumor/releases/bone-detection-v2.validation.json)。

历史 [bone-detection-v1](../../../../datasets/bone_tumor/releases/bone-detection-v1/) 的 20 条混合试产及原验收保持不变，见[首批报告](../recipes/BONE_SOURCE_DETECTION_PILOT.md)。v2 阳性记录因母包凭据变化产生新 ID，原图／答案继承与样本 ID 继承分别统计；不能把任务行 ID 当患者身份。

新增 `benchmark evaluate-detection` 用冻结 GRAZ 来源患者检验三状态存在性与条件定位。它复验原 12 位患者及 4／8 划分，只评估其中 3 条校准、8 条保留单对象阳性参考，不创建阴性。`answer` 字符串仅是传输层，内部仍按 schema 7 严格解析；错误、无效、缺测、弃答和无目标分别记录，不购买修正重试。新 Codex worker 禁用项目说明读取并保存构造命令凭据，避免项目说明带入参考信息；其他隐式宿主上下文及模型预训练重叠仍未完全核验。

```bash
uv run --locked finetune-data benchmark evaluate-detection \
  ../datasets/benchmarks/graz-localization-reference-v1 \
  --config configs/graz-detection-calibration.yaml \
  --run-dir runs/my-detection-calibration --split calibration
# 固定方法后显式评估原保留患者；不按校准成绩改提示或换图
uv run --locked finetune-data benchmark evaluate-detection \
  ../datasets/benchmarks/graz-localization-reference-v1 \
  --config configs/graz-detection-holdout.yaml \
  --run-dir runs/my-detection-holdout --split holdout
```

实际已完成 3＋8 位来源患者的 Codex 基线：保留 8 例为 2 条定位、2 条 no_target、4 条弃答；按全部 8 例，IoU≥0.5 为 **2/8**，平均 IoU **0.1962**。没有阴性参考，特异度保持未测；不能据此证明训练包标签医学正确或微调收益。共 11 次真实调用、234,890 reported tokens；两组恢复均零新增调用。**2,310 项完整回归通过**。原 8 位保留患者现已用于这次冻结方法评估，未来不再称全流程未曝光。训练包仍是 100 条，11 条评估参考不加入训练。完整结果与范围见[评估报告](../evaluation/BONE_SOURCE_DETECTION_EVALUATION.md)。

## 独立质量基准与有界构建

基准直接使用原始 OSF VQA-RAD 发布，保留参考标注；按图像及规范化像素分组固定 calibration／holdout。正例来自已有参考，反例限于参考答案可确定的互斥变换。分别报告误接受和误拒绝，不将缺失模型响应计为正确拒绝。胸部子集使用原发布的 CHEST 标签，不重新断言全部是胸片。

```bash
uv run --locked finetune-data benchmark prepare --output ../datasets/benchmarks/vqarad
uv run --locked finetune-data benchmark evaluate ../datasets/benchmarks/vqarad \
  --config configs/benchmark.yaml --run-dir runs/benchmark-evaluation \
  --max-cases 12 --split holdout

uv run --locked finetune-data run --config configs/acceptance.yaml \
  --task-file configs/cxr-vqa-task.txt --target 10 --run-dir runs/acceptance-10
uv run --locked finetune-data run --config configs/acceptance.yaml \
  --task-file configs/cxr-vqa-task.txt --target 100 --run-dir runs/acceptance-100
```

后两次构建分别受 1,000,000 reported tokens 等显式上限约束，目标数量并非保证产量；预算内不足会部分交付。源记录和问答淘汰情况、来源覆盖、独立组数及单位合格样本用量写入 `report.json`。`inference_events.jsonl` 记录不含提示正文的分阶段时延、请求摘要和用量；底层预算账本仍是总用量依据。基准定义、原始资料校验及指标限制见 [基准说明](../evaluation/BENCHMARK.md)。骨骼影像新增独立 FracAtlas 来源参考回归，仅覆盖区域与投照方向，见 [外部参考基准](../evaluation/BONE_REFERENCE_BENCHMARK.md)。

GRAZ 原始骨病变对象参考补充单张腕部 XR 的来源类别可见性校准：固定 12 位患者，4 位校准、8 位保留，复用既有多边形标注，无新增人工逐例标注。独立保存 16 位原图、固定全范围显示转换和原生像素身份，避免直接转 RGB 的灰度截断。此参考不替代生产 schema 4 的多模态评估，也不验证肿瘤亚型；准备、复验、模型对比及实际结果见 [GRAZ 骨病变参考](../sources/GRAZ_BONE_REFERENCE.md)。

## 真实训练预处理验收

`verify` 检查交付格式、图片和摘要；`verify-frameworks` 进一步执行实际 TRL 与 LLaMA-Factory loader／processor／collator，不启动训练：

```bash
uv run --locked finetune-data verify-frameworks runs/acceptance-10/dataset \
  --processor /path/to/local/medgemma-processor-snapshot \
  --trl-python /path/to/trl-env/bin/python \
  --llamafactory-python /path/to/llamafactory-env/bin/python \
  --output runs/acceptance-10-preprocessing
```

默认检查前 4 条真实训练样本并添加明确标识的多图结构材料；验证图片顺序、答案监督边界、padding／图像 token 屏蔽和截断拦截。具体固定版本、独立可选环境及已有实测见 [框架验收](../evaluation/FRAMEWORK_VALIDATION.md)。工程交付、自动检查、框架预处理和训练收益分别记录，互不替代。

大包可显式增加 `--max-samples 1000 --batch-size 64 --timeout 1800`：所选全部样本共用固定整图 profile，按原顺序逐批执行真实框架预处理，报告逐批范围、实际张量形状与全量检查总数。任何批次失败仍报告 partial；减小批大小不减少验收样本数。不指定 `--batch-size` 时保留原有单批行为。

## 交付与复现

每次构建保存任务规格、有效配置指纹、来源缓存、原始证据、分组结果、生成与两次评估的记录、模型用量和阶段检查点。数据包发布为不可覆盖的版本目录。

AI 问答数据包包含 `images/`、`trl/`、`llamafactory/`、`dataset_info.json`、`accepted.jsonl`、`sources.jsonl`、`task.json`、`audit.jsonl`、`report.json`、`manifest.json` 与数据卡。审计文件逐样本关联两路判断、原始证据、模型配置标识及提示词版本，使用公开字段白名单排除密钥。`QA.labels` 是 AI 生成的任务标签，不作为已验证的医学监督标签。两种训练格式保留多图顺序，训练问题不包含原始报告。传统 AI 问答使用 schema 2，原始标签监督使用 schema 3；显式启用 `qa_contract: image-claims-1` 的病例问答使用 schema 4，逐条主张绑定图像与图注片段。schema 1–3 冻结包继续按各自契约验证，不因可读而视为通过新规则。详见 [格式契约](format_contract.md)。

显式启用 `qa_contract: image-claims-2` 的临床观察配方采用 schema 5／`pmc-single-case-4`，允许至少一张 XR／CT／MRI 和至少一项完整绑定的可见病灶陈述，来源诊断仅作旁路参考；历史 schema 4 仍要求跨模态输入。新采集凭据版本为 `clinical-pmc-collection-2`，绑定冻结来源分组、原始资料身份、实际 16 项实现摘要和下载账本；历史 `clinical-pmc-collection-1` 保留原 13 项身份及验证语义。

传统问答提示版本为 `medical-vqa-6`，逐主张问答为 `medical-image-claims-1`，来源策略为 `public-sources-10`，BTXRD 生成前检查为 `btxrd-pre-synthesis-quality-1`。规划阶段分别检索可选疾病，并输出字面 `search_topics`；可选 `topic_title` 策略先做标题检索，再保留原全文查询，各分支共享预算。病例模式增加受支持的章节检索，识别 MRI 序列简称；质量接受门槛保持严格交集。显式传递人群约束，前置过滤明确兽医语境、动物实验及整幅流程图；BTXRD 在全来源检查像素重复、标签冲突及解剖字段一致性后才采样。活动运行恢复要求任务、有效配置、基准清单摘要、规则与调度版本及固定的模型／适配器身份一致；不混用旧规则结果。旧版交付包仍可 `verify`，并明确返回是否具有新版逐样本审计；规则变更后应新建运行目录。

## 骨肿瘤场景试点

已补充新的整图门禁，新的临床生产使用 [bone-clinical-safe.yaml](../../../configs/bone-clinical-safe.yaml) 显式启用 `figure_policy: whole-figure-radiology-1`：混合 MRI／大体标本／组织染色整图在队列推理前阻断，生成和导出使用阶段／整图／队列交集。**1,761 项完整回归通过**；前轮 6 个真实来源／11 图离线复核保留 10 图、拒绝 1 图，真实混合来源经过实际生产路径验证为零网络／零推理请求。历史 7 个发布及 682 个旧运行文件保持不变。该阶段修复缺陷，不新增问答；明确病理来源因当前图注监督不足及整图范围未充分建立，不重复购买抽取。范围与证据见[整图筛选修复验收](../evaluation/BONE_FIGURE_GATE_FIX.md)。

最新新来源续批已完成：沿用原冻结文献分组、跳过前轮全部 33 篇已考虑来源，检查另外 37 篇并采集 6 个文献病例组／11 张候选原图。**新增合格问答 0/10，partial**，6 例均在来源队列隔离，未进入问答生成、两路评估或真实框架预处理，也未发布空训练包。新增 6 次 Codex／220,724 reported tokens，120 次 HTTP／2,965,770 bytes，当时完整回归 **1,682 项通过**，完成恢复零新增调用。该轮发现的混合图前置筛选缺陷已由上面的独立新门禁修复；原运行仍按旧语义保留，不能把来源结构通过说成医学准入通过。现有合格数据量不变，详见[续批与真实验收报告](../recipes/BONE_CLINICAL_CONTINUATION.md)。

最新固定来源重建采用显式队列 v5／`entity-attributes-1`、执行 v3、schema 5，已交付 [bone-clinical-observations-v1](../../../../datasets/bone_tumor/releases/bone-clinical-observations-v1/)：**目标 10、通过 1 条 CT 征象问答，partial**。复用前轮 10 个病例／24 张图，不重新规划或下载；9 次队列核查为 1 eligible／8 uncertain，另 1 例阶段排除。初稿被拒后一次自动修订通过，实际接受病例的变化来自影像方法与终诊角色区分，没有触发属性豁免，不能宣称已证明真实属性分离收益。新增 15 次 Codex／494,957 reported tokens；全部 1 条／1 图通过 TRL 和 LLaMA-Factory 真实预处理，完成恢复零新增调用，完整回归 **1,653 项通过**。仅有 train=1，未建立独立医学验证或训练收益。详见[实体与属性重建验收](../recipes/BONE_ENTITY_REFINEMENT.md)及[独立验证回执](../../../../datasets/bone_tumor/releases/bone-clinical-observations-v1.validation.json)。

前一轮单模态临床观察试产采用 `image-claims-2`／schema 5，自动检查 33 篇新候选文献并采集 10 个病例／24 张审计图。**目标 10 条，新增合格问答 0 条，partial**：1 例仅有术后图，9 例队列核查为 1 excluded／8 uncertain，未进入问答生成与视觉评估，也未执行真实框架预处理。10 次 Codex／342,686 reported tokens，120 次 HTTP／3,185,116 bytes；完成恢复零新增调用，完整回归 1,574 项通过。来源与图像均可追溯，旧发布未改写；没有把空训练包发布为新共享数据。试产定位了疾病实体与分级／起源属性混合表达、面板与整图关联等瓶颈，优先进行版本化验证后再扩量。运行入口、真实结果和下一步边界见[临床观察试产](../recipes/BONE_CLINICAL_TRIAL.md)。

按临床主集、严格跨模态子集和 BTXRD 辅助集分层建设。新增 `audit-bone-sources` 完成 EAY131／MultiCaRe／BTXRD 元数据审计：确认 27 个 EAY 来源患者，筛出 1,052 个 MultiCaRe 关键词病例候选；均不等于已通过医学准入。五个开发来源的 v4 重新抽取为 4 例 eligible、1 例继续隔离，实际修复调用为 0，耗用 5 次 Codex／167,394 reported tokens。本阶段无新增训练样本；累计下载 306.34 MB、38 次请求，完成后恢复零新增请求／调用，完整回归 1,361 项通过。源码接入修复、计数口径及试产前缺口见 [骨肿瘤来源基线](../sources/BONE_SOURCE_BASELINE.md)。

此前质量改进已发布 [bone-case-quality-v1](../../../../datasets/bone_tumor/releases/bone-case-quality-v1)：从实际自动采集的 19 个病例／70 张来源图中，修复阶段规则后重新生成并接受 **1/10 条问答、2 张 XR＋MRI 训练图、2 项答案陈述**，状态为 `partial`。活检 CT 漏筛已修复并在真实请求中验证；其余 13 例队列不确定、1 例抽取失败、4 例阶段筛后模态不足，全部隔离。未降低门槛补数。

全部 1 条通过 TRL 和 LLaMA-Factory 真实预处理，完成后恢复为零新增模型／网络调用；最终全量回归 **1,237 项通过**。本次修复后重建为 18 次调用、587,375 reported tokens；含试点及已停止故障运行的三次流水线合计 50 次调用、1,547,183 reported tokens，不含开发和评审代理消耗。当前产率和独立医学验证不足以支持正式辅助诊断微调；本轮未启动训练，也未证明自动修订的真实增益。详见[改进报告](../evaluation/BONE_QUALITY_IMPROVEMENT.md)和[最终验收回执](../../../../datasets/bone_tumor/releases/bone-case-quality-v1.validation.json)。

原始标签监督的 100 条样本仍是另一任务配方。历史发布包可能共享来源，不能与本轮问答相加为独立病例数；以下保留各轮原始结果。

新增独立的来源队列准入及可恢复 PMC 分页采集。`configs/bone-case-cohort.yaml` 用于固定父包质量重建，`configs/bone-case-paged.yaml` 用于有界自动采集；准入只表达来源报告的骨中心肿瘤关系，不作为医学真值或视觉答案支持。固定来源与联网构建两次 v1 实测均为 **0/3 条，partial**；联网取得 5 个来源，其中 2 个相对上一版新增，空训练包不替代历史发布。真实运行触发的复合术语关系缺陷已用 v2 修复，旧包继续原义验证；v2 尚未重跑真实构建。最终完整离线回归 **1,092 项通过**。实际淘汰原因、用量与未验收项见 [队列质量验收](../evaluation/BONE_COHORT_VALIDATION.md)，运行和恢复方式见 [分页采集说明](../sources/PMC_PAGED_COLLECTION.md)。

同病例多模态试点使用 `configs/bone-case-pilot.yaml` 与 `configs/bone-case-task.txt`：`sources.pmc_pairing_mode=single_case` 通过病例章节、正文图像引用和模态检查组合至少两种影像，逐样本保留病例关联审计。默认 `figure` 模式保持原有单图注行为。当前训练输入只有图片与问题，病史和病理参考保留在旁路文件；不宣称实现临床上下文诊断。规则、真实失败及修复记录见 [病例配对验收](../evaluation/BONE_CASE_VALIDATION.md)。

新病例关联采用 `pmc-single-case-3`：延续 v2 的图注生成证据及完整正文旁路参考，下载前拒绝明确临床照片、手术标本和核医学混合图，避免仅凭出现 X 线／CT 字样归类。骨病例配置以 `pmc_required_modalities: [XR]` 明确要求 X 线及至少另一种受支持模态，采集和交付两端检查。旧 v1/v2 凭据只读可验。原文署名、版权及许可声明随包保留，识别 ALI `license_ref` 正文中的许可 URL，允许列表不变。`configs/bone-case-topics.yaml` 是标题主题检索的有界配置；检索对照及未验证边界见 [检索研究](../sources/BONE_CASE_RETRIEVAL_STUDY.md)。

真实自动构建已交付 `../datasets/bone_tumor/releases/bone-case-pilot-v2`：目标 3、实际 1 条，partial；使用同一来源病例的 5 张图，覆盖 XR／CT／MRI，问题涉及 XR 与 CT 的可见信息。该条通过双路自动检查和两套框架真实预处理，不能据此宣称完成诊断数据集或医学验证。本阶段最终完整回归 610 项通过。

后续质量改进已交付 `../datasets/bone_tumor/releases/bone-case-topics-v2`：目标 10、实际 3 条、2 个来源组、5 张不同训练图，仍为 partial；全部 3 条通过两套框架真实预处理，新完整回归 700 项通过。探测运行曾接受含混合图的样本，该运行未发布，修复后从任务重新构建。两次构建合计 49 次 Codex 调用、1,223,895 reported tokens。结果及时间阶段、下颌骨来源偏倚等边界见[质量改进验收](../evaluation/BONE_CASE_QUALITY_UPGRADE.md)。

已实现的下一版病例契约为 **schema 4／`image-claims-1`**。模型提出问题、任务标签及至少两条原子主张，每条主张指定来源图索引和原图注引用；程序定位唯一的精确引用、计算字符范围，将主张按顺序拼成最终答案。所选图片必须全部有对应主张，且包含 XR 与 CT／MRI 中的另一种模态。两路评估分别逐条判断，任一必要条件失败即拒绝整条问答；单条错误不能靠整包高分抵消。模型视觉评估和训练输入只附该问答实际选择的图片，完整来源图像留在交付旁路供审计。

生成前按 `pmc-case-phase-2` 从图注及可明确绑定图号的正文提取阶段证据。v2 修复了 `CT-guided bone biopsy` 中修饰词导致的活检用途漏识别，区分活检前诊断检查；新包显式绑定规则版本与摘要，历史 v1 凭据保留原义验证。默认 `phase_policy: exclude_explicit_non_diagnostic` 排除明确介入操作、术中、术后、随访、历史、混合或冲突阶段，**保留未知阶段但仍标记未知**；它不证明图片均为治疗前、同次检查或同一病灶。可选 `strict_pre_treatment` 只接受规则明确识别为治疗前的来源表述，未知阶段排除。阶段判定、原文字面证据和规则摘要保存为可重算收据；医学真实性仍未因此获得独立验证。

可从已验证的病例包重新构建，固定来源以比较质量规则，保留父包原始字节和划分：

```bash
uv run --locked finetune-data refine-cases \
  ../datasets/bone_tumor/releases/bone-case-topics-v2 \
  --config configs/bone-case-claims.yaml \
  --run-dir runs/my-bone-case-claims --target 3

# 相同父包、配置和参数恢复；规则或父包摘要变化时新建运行目录
uv run --locked finetune-data refine-cases \
  ../datasets/bone_tumor/releases/bone-case-topics-v2 \
  --config configs/bone-case-claims.yaml \
  --run-dir runs/my-bone-case-claims --target 3 --resume
```

`refine-cases` 不新增来源检索或下载；它重新调用规划、生成与两路评估，不复用父包的已接受问答或模型缓存。父任务的 `include_terms`／`exclude_terms` 明确保留，并对每张来源 figure 的图注重新检查字面约束。只支持含任务审计的 schema 2／4 病例包，schema 1／3 明确拒绝。父包 manifest、任务文件摘要及来源数量写入 `input_provenance` 并纳入运行恢复指纹；这些摘要用于追溯，不能认证发布者或独立证明外部父子关系，需另核对父包及验收回执。父包变址后不能复用旧绝对路径检查点，恢复会明确拒绝；活动运行期间保持父包原路径。配置上限为 30 次模型调用、800,000 reported tokens，每例最多提出 2 条问答，目标不是产量保证；不足仍返回 `partial`。同一配置也可用于 `run` 从任务开始采集，二者的来源流程不同。

采集已完成但后续生成中断时，可直接复用完整采集检查点，无需先产生训练包：

```bash
uv run --locked finetune-data refine-collected runs/bone-quality-build-v1 \
  --config configs/bone-quality-corrected.yaml \
  --run-dir runs/my-bone-quality-rebuild --target 10
```

`refine-collected` 在父运行锁下验证采集终态、请求、下载账本、原图和 JATS，再使用完整原任务规格（仅可显式改目标数量）执行新质量规则及推理。它不重新规划、检索或下载，不复用旧问答、评估或模型缓存；恢复还须核对新运行缓存的来源与父记录完全一致。旧运行消耗另行累计，不能当作零成本新构建。规则、任务或配置变化使用新运行目录，原参数加 `--resume` 只恢复同一运行。

历史固定来源重建已发布到共享版本 [bone-case-claims-v1](../../../../datasets/bone_tumor/releases/bone-case-claims-v1)：目标 3、通过 **2 条／4 张训练图／5 条主张**，因来源耗尽仍为 `partial`。两条分别来自 PMC7781546（XR＋CT）及 PMC8493501（XR＋MRI）；使用 10 次 Codex 调用、247,691 reported tokens，无新增来源下载。全部 2 条通过 TRL 1.16.0 与 LLaMA-Factory 0.9.5 的真实预处理，各加载 4 张图、保留 142 个答案监督 tokens，并检查监督边界与截断；没有启动训练。共享发布保持全部文件摘要一致，最终完整回归 797 项通过；[独立验收回执](../../../../datasets/bone_tumor/releases/bone-case-claims-v1.validation.json) 绑定父包、交付 manifest 与预处理结果。此结果证明本次工程交付、自动检查和预处理通过，仍不证明独立医学可靠性或训练收益。来源、逐主张判断和限制见[逐主张病例验收](../evaluation/BONE_CASE_CLAIM_VALIDATION.md)。

已有标签可直接构建可追溯的监督数据，不必先让模型重新回答。本机已从全量质量索引构建 **100 条中文样本／100 张不同图像**：成像区域 34、投照方向 33、来源三分类 33，模型调用为 0；全部 100 条通过 TRL 和 LLaMA-Factory 真实预处理。它们保留原始参考标签，尚未通过独立医学验证。详细语义、复现步骤和结果见 [来源标签监督](../recipes/SOURCE_SUPERVISION.md)。

```bash
uv run --locked finetune-data build-labels \
  --index ../datasets/bone_tumor/curated/btxrd-quality-v1 \
  --run-dir runs/my-bone-source-labels --target 100 \
  --benchmark-manifest ../datasets/benchmarks/identity-union-v4.json
```

支持重复 `--recipe body_region`、`--recipe projection`、`--recipe tumor_class` 选择配方，以及原参数加 `--resume` 恢复。默认每图最多一个任务，全部保留在 train，不能随机拆图声称患者独立验证。上例和当前骨任务配置使用 `identity-union-v4.json`：VQA-RAD＋FracAtlas＋BSTT_CT＋PMC 来源回归＋GRAZ 参考，共 160 个显示图像身份、12 个原始字节身份及 2 篇整文献排除。原始字节扩展不保证排除单独出现的未知重编码图，来源患者跨数据集关联也未验证。新环境须先准备参考材料并通过 `benchmark merge-identities` 合并。改变清单需新建运行目录；恢复历史运行须使用其已保存的原配置，旧清单及指纹保持不变。

任务配方见 [bone-tumor-task.txt](../../../configs/bone-tumor-task.txt)，来源调查见 [BONE_TUMOR_SOURCES.md](../sources/BONE_TUMOR_SOURCES.md)。除 PMC 图文外，新增原始 BTXRD v1 连接器：自动下载并校验固定 Figshare 归档，读取原始 XLSX，复用原始标签及图像配对，不要求新增人工标注。归档按流式下载，原始大小约 840 MB，配置已计入下载上限。

```bash
uv run --locked finetune-data run --config configs/bone-tumor-pilot.yaml \
  --task-file configs/bone-tumor-task.txt --target 10 --language Chinese \
  --population human --modality 'bone radiograph, CT, MRI' \
  --disease 'primary bone tumors and benign bone lesions, with source-labeled non-tumor controls' \
  --run-dir runs/my-bone-tumor-pilot
```

`sources.max_records_per_source` 可限制各来源记录数，仍服从全局上限；完成防泄漏分组后，按来源及来源组轮换处理，避免一个来源用尽预算。原始标注与 AI 问答、两路评估分别保存；数据包保留原标签摘要、表格行号和归档成员定位。BTXRD 无可靠患者 ID，因此保守全数据集同组，试点只有 train；空验证／测试集如实交付。图文问答、不同成像方式覆盖与同患者多检查联合输入是不同能力，不声称已具备未经核验的病例关联。

全量原始语料也可独立准备，不调用模型：

```bash
.venv/bin/python scripts/prepare_btxrd_corpus.py \
  --archive runs/my-bone-tumor-pilot/sources/btxrd-v1/BTXRD.zip \
  --output runs/my-btxrd-source-corpus
```

脚本核验全部源表行、图像解码和区域注释配对，保留原字节与原标签，输出隔离清单和文件摘要；不自动将源语料当成通过医学验证的 SFT 数据。共享骨肿瘤资产位于 `../datasets/bone_tumor/`。实际试点结果见 [BONE_TUMOR_BUILD.md](../recipes/BONE_TUMOR_BUILD.md)。胸部 VQA-RAD 的既有结果不构成骨肿瘤质量基准。

用于下一轮生成的源记录必须再经过全量质量检查。原始 BTXRD 连接器会自动执行；其他子项目复用本地语料时，读取新的质量索引，而不是仅筛选旧语料的结构状态：

```bash
.venv/bin/python scripts/curate_btxrd_corpus.py \
  --corpus ../datasets/bone_tumor/prepared/btxrd-v1 \
  --work-dir runs/my-btxrd-quality-check \
  --output ../datasets/bone_tumor/curated/my-btxrd-quality-version
```

输出目录必须不存在。`eligible.jsonl` 为去重后的候选；`quarantine.jsonl` 保留冲突／疑义及原因；`duplicates.jsonl` 保留一致重复记录与代表关系。全部原值仍在 `records.jsonl`，图片不复制。原始相对路径通过该索引的 `manifest.source_corpus.path` 定位；不能把图像路径直接拼到索引目录。精确像素身份不是感知近重复或患者身份识别。规则、实测统计与限制见 [BONE_TUMOR_QUALITY.md](../evaluation/BONE_TUMOR_QUALITY.md)。

## 共享数据资产与运行目录

各项目复用的数据资产集中在上一级 `datasets/`，共享目录的管理规则见 [datasets/README.md](../../../../datasets/README.md)：

```text
../datasets/
├── iu_xray/                     # 历史胸片原始数据和冻结版本
├── medical_vqa/releases/        # 已验证的不可变问答交付包
├── bone_tumor/                 # 版本化原始语料、质量索引及监督训练包
└── benchmarks/                 # 仅供评估的参考资料与身份清单
```

现有真实交付包 `live-codex-smoke-v3`、`quality-v3-target10-v2`、`quality-v3-target100` 位于 `../datasets/medical_vqa/releases/<运行名>/`。原 `runs/<运行名>/dataset` 及 `runs/benchmarks/vqarad` 保留相对符号链接；包内文件、历史调用配置和指纹不因迁移改写。问答包可从共享目录直接 `verify` 或交给训练项目读取。基准仍然只用于评估，不能作为生产训练输入。

原始数据和已发布版本按只读资产管理；处理结果在独立工作目录生成，验证后发布新版本。下载缓存、模型响应、检查点、评估运行、训练模型及日志留在所属项目中。当前构建仍先交付到 `runs/<运行名>/dataset`，不会自动覆盖共享版本；迁入共享目录时应做摘要核验并保留原版本。

上述命令均从本项目目录执行；CLI 和配置中的相对数据路径以当前工作目录解析。`benchmark prepare --output`、`benchmark evaluate` 的路径参数及 `run --benchmark-manifest` 可指向其他受控数据根目录。恢复历史运行时继续使用原记录配置，不将新版 `configs/acceptance.yaml` 替换进旧运行；旧清单路径通过兼容链接继续可读。

这是独立项目。共享迁移仅调整数据位置与读取路径，不更改历史训练数据内容、划分或训练行为。HF 的 GSM8K/IU X-Ray 严格版本入口与本项目的新问答包是不同数据契约。

Git 仅包含代码、配置、规范和自造测试材料。真实图像、模型响应、逐例报告、凭据及运行产物均被忽略；不要强制加入 Git。没有自动上传数据或训练模型的步骤。

验收事实与剩余限制见 [验收记录](../evaluation/VALIDATION.md)。

新版逐项评估已补充[来源相对回归](../evaluation/BONE_CLAIM_REGRESSION.md)：直接复用生产两路 `ClaimJudgment`，原图注和固定否定规则自动形成参考，不用模型制造真值。实际 1 病例、4 候选的来源相对误接受 0/2、误拒绝 0/2；6 次 Codex 调用、146,156 reported tokens，恢复新增调用 0。视觉对一个原图注支持的 XR 陈述仍拒绝，未按临床真值计分。完整回归 874 项通过，后续配置／清单定向回归 70 项通过。参考材料已进入共享 benchmarks，并由图片摘要＋整文献键排除生产使用；本轮没有增加 SFT 训练样本或宣称独立医学验证通过。

## 新患者来源阳性参考储备

已发布 [graz-patient-positive-reserve-v1](../../../../datasets/benchmarks/graz-patient-positive-reserve-v1/)：17张原图／17个来源阳性定位参考，10位来源患者，完整50张CSV图预留。68次HTTP／14,620,791响应体bytes，2,399项回归通过，完成恢复0新增HTTP／模型调用。训练仍1,000条；没有新增阴性、模型评估或临床真值。MURA当前匿名仅metadata，更匹配队列仍需申请，详见[新参考与访问缺口](../sources/BONE_PATIENT_REFERENCE_RESERVE.md)。

后续[独立阴性获取方案](../sources/BONE_NEGATIVE_REFERENCE_ACCESS.md)已完成：优先询问同一来源含明确正常与病灶框的 Rambam 队列，已准备本地申请草稿、已有标签／患者映射移交清单和约10患者组试接入标准。仍待获授权的数据入口，未发送申请、下载影像或调用模型；新增独立阴性参考为0，现有500条训练normal不等于独立评估阴性。没有为缺失数据新增导入框架或改动现有包。

用户已选择[原作者申请路径](../../../runs/bone-negative-access-plan-v1/route-decision.json)，后续已补齐申请人信息并生成[可发送申请版本](../../../runs/bone-rambam-request-v1/README.md)。真实身份只保存在Git忽略的运行目录；原模板及访问证据保持冻结。申请尚未发送，数据访问尚未获准。

用户随后已明确授权发送。最新[发送准备与状态](../../../runs/bone-rambam-send-v1/README.md)保留该授权：申请优先询问现成文档／匿名索引及已有小包，邮件格式已验证；Gmail连接／工具调用失败，当前待可用邮箱或本地SMTP配置。尚未调用发送函数，不重置或重复请求已给出的发送授权。

公开来源可并行推进，详见[替代数据集选择](../sources/BONE_OPEN_SOURCE_ALTERNATIVES.md)。本轮实际取得Spine-Mets的临床表、序列digest及下载manifest：55位来源患者精确对应55CT＋55SEG，9条明确“No lesions observed”，可作为独立CT任务的来源候选，尚未下载或验证影像，不能当患者无癌或补作XR阴性。建议下一步小规模接入该CT路线；ULS23骨病灶分割、骨肉瘤病理分别列为其他任务候选。原BTXRD训练仍1,000条，Rambam不再作为公开数据推进的必要前置。

后续已完成[两患者 CT／SEG 原件探针](../sources/BONE_SPINE_CT_ORIGINAL_PROBE.md)：固定2位来源患者、731张CT切片＋2个SEG，4次HTTP／194,558,064下载bytes，原服务器MD5和身份核验通过。新增可选DICOM审计支持无插值整数翻转／轴交换；实际空间对应可验证，但原SEG位置序号跨椎体重置，严格规范检查拒绝，资料以`quarantined`状态共享归档。六张固定无标注显示只供工程复核；没有新增训练行、模型调用或训练预处理。现有1,000条XR训练包不变。

随后完成[CT派生参考与辅助定位试产](../recipes/BONE_SPINE_CT_DERIVED_REFERENCE.md)：无损保留全部879个原SEG帧与原索引冲突，另建CT对齐参考。两位开发患者各L1–L5的固定10目标接受5条、拒绝5条多节段层面；5条均通过TRL与LLaMA-Factory的真实MedGemma预处理，2,584项回归通过。全部新增包仅evaluation-only，监督对象是整节椎骨横断面；未创建肿瘤框、阴性或训练行，原件仍隔离，训练仍1,000条。新增来源下载和数据推理调用均为0。

进一步完成[病灶来源核验与实物接入](../sources/BONE_LESION_SOURCE_READINESS.md)：Myeloma完整67患者分组先冻结，固定患者2个SEG的原CT引用与公开8套CT全部不匹配，继续隔离；新增`audit-seg-references`门禁，2,645项完整回归通过。ULS23仅取约12 MB成员，实际得到1个CT骨病灶VOI与原三维mask，体素／原生坐标一致；单位未知，不宣称毫米几何或HU校准。该病灶前缀预留开发，原件共享归档，未新增训练行或本配方框架验收，训练仍1,000条。

现已完成[ULS CT病灶像素定位试产](../recipes/BONE_ULS_CT_LOCALIZATION_TRIAL.md)：从上述原mask确定性选中k=58，生成1条开发评估样例，来源框为`[112,119,128,149]`，归一化答案`[437,464,500,583]`。TRL与LLaMA-Factory各1条真实MedGemma预处理通过，完整2,768项回归通过。新增`build-uls-voi-trial`／`verify-uls-voi-trial`／`verify-uls-voi-frameworks`，固定整图像素和答案监督边界；未知单位保留，不派生毫米尺寸或HU。该源前缀及样例继续仅开发评估，新增训练行0，原1,000条XR训练不变。

随后完成[固定10个新来源前缀的CT批量验证](../recipes/BONE_ULS_CT_BATCH10.md)：取得10份原CT、9份原病灶mask，构建9条来源参考定位候选，1份未知标注继续隔离，按`partial`交付。9条均通过从共享原件完整重推及TRL／LLaMA-Factory真实MedGemma预处理，各覆盖4＋4＋1三批、171答案监督tokens；完整2,885项回归通过。新增`build-uls-voi-batch`／`verify-uls-voi-batch`／`verify-uls-voi-batch-frameworks`，执行完整官方test／开发前缀与体素、v8图像分层隔离。采集35次HTTP、140,732,072计账响应体bytes（含未知预留），无数据推理或新增人工标注。9条是`train_candidate_only`工程候选，未确认来源用途资格、医学／视觉可靠性或患者独立，不计新增正式训练行；既有1,000条XR训练保持不变。

新增[CT显示质量筛查](../evaluation/BONE_ULS_CT_QUALITY.md)已完成本地预检与可恢复评估入口：9条中3条原mask内超过50%的数值高于固定显示上限，另1条约43%；这提示显示裁剪风险，不直接判定医学不可见或标签错误。来源mask支持病灶区域参考，没有逐例良恶性或病理标签。`evaluate-uls-voi-quality`／`verify-uls-voi-quality`实行先独立回答、后与来源框比较，新增38项专项，完整2,923项回归通过。2026-11-05用户具体授权后，真实完成9次Codex调用／185,679 reported tokens：8个有效框、1次弃答，无执行错误或缺测；全9条mean IoU为0.4092，4/9达到描述性IoU≥0.5，0/9达到0.75。8个预测框面积均大于来源框，模型9次显示适用性自评不能证明独立视觉质量；唯一弃答样本没有病灶区高端裁剪，本轮不能把定位差异简单归因于窗值。硬阻断网络与后端构造的完成恢复新增调用为0；既有训练数据不变，未新增正式训练行或启动100条扩量。

进一步完成[ULS目标选择条件修复](BONE_ULS_TARGET_CONTRACT.md)：来源方法及原mask显示，原三维目标选择不能直接移植为旧最大面积二维层的中心假设。本轮保留旧包，固定k=64并在统一问题中显式提供经原mask核验的目标点`[502,502]`，另构建9条条件定位工程候选，1例原缺标注继续隔离；两框架各9条、4／4／1三批、171答案tokens与目标点几何均通过，完整3,061项回归通过。新PNG独立执行v8排除；同9个来源组不计新患者或新合格训练行。该任务需要预定位VOI及目标点，中心层最小目标仅16像素，视觉可回答性尚未验证；不能替代无提示全CT检出或诊断主集。本轮0新增模型调用，暂缓原拟提示收紧对照，旧评估及1,000条XR不变。

条件定位候选已独立审计、断网只读复验并发布为共享只读版本：[数据卡](../../../../datasets/bone_tumor/candidates/uls-ct-seeded-localization-v1.card.md)。共享catalog新增1项，原43项不变；发布不改变候选训练资格。

后续[显式点任务的视觉开发评估](../evaluation/BONE_ULS_SEEDED_QUALITY.md)已真实完成：独立版本入口、32项专项及完整3,093项回归（94.43秒）通过；用户对冻结9张新PNG／278,207 bytes与Codex目的地明确授权后，实际9次调用／186,864 reported tokens，零重试。2条输出有效框、7条弃答，无非法框、执行错误或缺测；全9来源参考mean IoU为0.1731，有效2框条件均值0.7791。模型对6张显示自评不足，但两有效框反而来自高裁剪图，不能据此证明裁剪原因、视觉真值或训练合格。独立缓存／账本／事件／指标复核与硬阻断下的真实完成态恢复均通过，恢复新增调用0；原源、候选、v8、catalog和1,000条XR不变。暂缓扩量，新增正式训练行0。首次审批拒绝和0调用离线验收保留为历史记录，不作为当前阻断。

随后完成[显示信息与邻层上下文审计](../evaluation/BONE_ULS_DISPLAY_CONTEXT_AUDIT.md)：10份CT／9份mask、50个固定数值平面／45个mask观察，9张现有PNG的映射、轴与切片逐像素正确。当前窗存在真实裁剪；整VOI固定分位数虽把全局裁剪率从2.1130%降至0.9285%，却将010目标的裁剪率从81.87%升至90.64%，因此未自动采用。002中心层仅16像素、为旧最大面积层3.26%，邻层同坐标也不一定仍在目标内。新增`audit-uls-voi-display`／`verify-uls-voi-display`仅输出3份JSON，31项专项与完整3,124项回归通过（103.45秒）；实际CLI在硬阻断网络／子进程／模型入口时审计及重推通过。本轮无新模型、HTTP、图像输出、训练行或共享数据改写；原1,000条XR与CT候选资格不变。

现已另立[完整原VOI范围的单图显示版本](../recipes/BONE_ULS_TAIL_DISPLAY.md)，保留同9来源的中心层、目标点、问题与原框，旧图作外部对照。真实构建9接受／1缺mask隔离，9张新PNG合计266,345 bytes；完整原件独立复算及新图实际v8排除通过。新图无严格窗外裁剪，但量化步长9.184–11.043均比旧7.843更粗，8bit仍非无损，不宣称视觉或模型改善。TRL／LLaMA-Factory分别实际通过全部9行9图、4／4／1三批、各171答案监督tokens；保存结果只读复核和完整重入均未启动新worker。新增94项测试，完整3,218项通过（149.64秒）。数据集模型调用、HTTP、图像外发、训练和共享写入均0，旧1,000条XR及CT资格不变；新包仅位于独立runs目录，尚未成为生产默认。

`benchmark reserve-graz --source-root SOURCE --output NEW-RESERVE`先冻结，`benchmark acquire-graz-reserve RESERVED --production-identities FILE --output NEW-OUTPUT`有界采集，`benchmark verify-graz-positive-reserve PREPARED`本地复验。此处v5为该历史储备阶段的清单；当前新骨任务须使用已发布的`../datasets/benchmarks/identity-union-v8.json`，历史运行保持原指纹。图像hash排除不代替完整来源患者预留。
