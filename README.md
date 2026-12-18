# finetune-data-lab

面向医学多模态研究团队的数据工程工具。给定任务、模型可见的输入和允许使用的证据，构建问答、放射学报告或病灶定位样本，导出训练视图，并保留可复核的来源、划分和拒绝记录。

[第三方审查指南](REVIEW.md) · [中文 Quarto Book](docs/index.qmd) · [历史结果与限制](docs/results.qmd) · [机器可读汇总](validation/review-evidence.json) · [专题档案](docs/references.qmd)

**可独立复验的范围**包括合成问答从构建到验包、几何和报告规则、检测答案协议、隔离与防篡改测试。真实影像、原始报告、逐例判断和模型均不随 Git 分发。训练、预测和模型评分由下游项目执行。当前证据不足以判定临床正确性或微调收益。

[独立审查与离线性能复验](docs/archive/evaluation/INDEPENDENT_REVIEW_2026_12.md)记录了划分与验包反例、修改前后的合成计时，以及真实版本间的图像重用和目标集中度。只需 Git 和锁定依赖即可重跑[合成基准](scripts/benchmark_offline.py)。

## 可以构建什么

| 任务 | 制作时的证据 | 目标示例或交付形式 | 工程状态 |
|---|---|---|---|
| [视觉问答 QA](docs/qa.qmd) | 图像与配对图注、报告或病例证据 | 蓝色方块图与颜色问题 → `The square is blue.` | 合成闭环可运行，真实公开来源有小规模试产 |
| [报告生成 RRG](docs/rrg.qmd) | 同次检查与原报告，或明确的结构化标注 | 保留来源报告，或按规则生成 Findings 和 Impression | 有来源专用配方，合成所见单独标识 |
| [定位与检测](docs/localization.qmd) | 原图尺寸、同一实例框与轮廓，或来源明确的对照 | `{"state":"localized","bbox":[100,100,300,400]}` | 可重算坐标、校验答案和拒绝不完整证据 |
| [交付验收](docs/delivery.qmd) | 训练视图、审计记录、清单摘要 | TRL、LLaMA-Factory 导出和按格式验包 | 部分版本已做真实预处理，须另备环境才能重跑 |

## 从证据到交付

```mermaid
flowchart TB
    A["任务描述与配置"] --> B["CLI · 规划与契约"]
    C["影像、报告与标注"] --> D["来源专用配方"]
    B --> E["QA 流水线"]
    C --> E
    E --> F["问答包与审计记录"]
    D --> G["报告或定位包与来源记录"]
    F --> H["按包格式复验"]
    G --> H
    H --> I["可选 · 框架预处理"]
    classDef output fill:#e3f4ec,stroke:#28715a,color:#123e34
    class F,G output
```

团队确定任务、可用来源、用途和预算。开放 QA 可调用模型规划、生成与审核，标签和几何任务优先使用可重算规则。按已知身份分组，冲突或证据不足的样本隔离并记录原因。**默认配置未加载评估身份清单**，新生产任务需核对排除范围和预留组。数量不足会标为 `partial`。

- [命令入口](src/finetune_data_lab/cli.py)分派到 [QA 流水线](src/finetune_data_lab/pipeline.py)、[报告验收](src/finetune_data_lab/rrg.py)或[专项脚本](scripts)。[系统设计](docs/architecture.qmd)解释各模块如何协作。
- [配置](configs/default.yaml)控制来源、预算和划分。[质量规则](src/finetune_data_lab/quality.py)与[导出检查](src/finetune_data_lab/export.py)约束交付。[回归测试](tests)包含拒绝、泄漏、恢复和篡改案例。

## 在新检出中复验

在仓库根目录使用 Python 3.11 和 uv。首次同步需要访问依赖源或已有缓存。同步后的示例使用合成材料和固定响应，无需兄弟仓库、模型、账号或医疗数据。重复演练时将两条命令中的 `runs/my-first-demo` 换成同一新目录。

```sh
uv sync --locked
uv run --locked finetune-data demo --run-dir runs/my-first-demo
uv run --locked finetune-data verify runs/my-first-demo/dataset
uv run --locked python scripts/review_examples.py
uv run --locked python scripts/check_review_evidence.py
```

1. QA 的 `verify` 应返回 `valid=true`、`audit_verified=true`、`images_loaded=1`，训练、验证、测试分别为 1、0、0。`runs/my-first-demo/result.json` 中的 `model_usage.model_calls` 为 0。
2. [标注演示](scripts/review_examples.py)应得到上行、图像左列的框，缺轮廓和空标签分别被拒绝为 `unmatched_shape_counts` 和 `no_source_assertion`。[核对完整输出](docs/rrg-datasets.qmd)。
3. [汇总检查](scripts/check_review_evidence.py)默认只核算 Git 内的计数关系。有原件时可按[复验指南](REVIEW.md)比对摘要。

运行核心回归。完整默认套件用 `uv run --locked pytest -q -rs`，部分测试需要允许本机回环套接字。可选依赖的测试覆盖见 [CI 配置](.github/workflows/tests.yml)。

```sh
uv run --locked pytest -q -rs \
  tests/test_review.py tests/test_pipeline.py tests/test_quality_export.py \
  tests/test_annotation_findings.py tests/test_btxrd_instances.py tests/test_btxrd_v3.py \
  tests/test_source_detection.py tests/test_rrg_public_xr.py tests/test_framework_validation.py
```

## 已有结果怎样理解

| 历史批次 | 实际覆盖 | 解释限制 |
|---|---|---|
| [PMC 胸片 QA](docs/archive/evaluation/QUALITY_VALIDATION.md) | 修正检索后，目标 10 和 100 的两次运行各交付 1 条 | 同一来源，两次均 `partial`，不能相加 |
| [ChestX-Det](docs/archive/recipes/ANNOTATION_FINDINGS.md) | 100 张候选生成 90 条模板所见 | 86 条使用轮廓，4 条使用框，空标注未当作阴性 |
| [BTXRD XR-RRG](docs/archive/sources/BONE_RRG_ACQUISITION.md) | v2 接受 3,188 张，v3 本地候选排除 320 张校准图后保留 2,868 张 | 两版均 `partial`，相互重叠，患者数未知。新训练不得直接沿用整个 v2 |
| [骨病变 X 光开发集](docs/results.qmd) | 104 张，按来源计 58 个患者组 | 全部仅供验证，不能用于训练或宣称独立测试结果 |

## 手册与使用范围

构建手册需要 Make、Python 3 和 [Quarto CLI](https://quarto.org/docs/download/)，CI 使用 Quarto 1.9.37。执行 `make docs` 后打开 `docs/_book/index.html`。可用 `make docs-preview` 本机预览，或指定 `make docs QUARTO=/path/to/quarto`。书中示例为合成材料，档案保留历史批次说明与授权工作区的路径。新增档案在[索引](docs/references.qmd)登记一次。

本仓库未附软件许可证。引用项目时请注明仓库 URL、提交 SHA、配方及数据版本。外部数据和模型须分别核对来源条款、访问权限与用途。发布和续批可查[协作规则](AGENTS.md)、[交付检查](.agents/skills/dataset-delivery/SKILL.md)及[版本兼容说明](docs/archive/design/RECIPE_COMPATIBILITY.md)。
