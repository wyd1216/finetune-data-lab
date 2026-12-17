# finetune-data-lab

本项目负责数据生产与交付验收，发布版本和面向使用者的数据说明由共享目录管理。两条训练路线分别由 HF 和 LLaMA-Factory 项目执行并保存模型产物。[骨肿瘤数据说明](../datasets/bone_tumor/rrg.qmd)

面向多模态医疗模型的训练数据工程项目。团队定义任务、可用输入和交付要求，系统从影像、报告或结构化标注构建可追溯的训练样本。现有实践覆盖医学问答、影像报告配对、标注驱动的英文所见和病灶定位。

**任务与来源证据 → 采集和标准化 → 标注或合成 → 质量评估与筛选 → 数据集交付**

构建、续批或验收数据包时查阅[交付技能](.agents/skills/dataset-delivery/SKILL.md)。复现已有运行或修改任务契约时，按来源查阅[版本兼容与复验](docs/archive/design/RECIPE_COMPATIBILITY.md)。

## 阅读项目手册

《多模态医疗数据工程：从任务定义到训练集交付》用七章介绍通用流程，并为医学视觉问答和放射学报告生成各设一章。可按手头的数据直达对应章节。[手册导读](docs/index.qmd) · [QA 数据构建](docs/qa.qmd) · [RRG 数据构建](docs/rrg.qmd) · [资料索引](docs/references.qmd)

安装 Quarto CLI 后，在项目根目录运行以下命令。手册构建使用 Python 3 标准库和 Quarto 自带的 Pandoc，无需医学数据。已在 Quarto 1.9.37 上验证。可用 `make docs QUARTO=/path/to/quarto` 指定可执行文件。[Quarto 官方下载](https://quarto.org/docs/download/)

```sh
make docs
make docs-preview
```

构建入口为 `docs/_book/index.html`。预览命令在本机提供可搜索的 HTML 书；在终端按 Ctrl+C 结束。正文搜索涵盖章节内容及档案索引中的标题。

维护手册时，长期适用的设计写入对应章节；新的批次记录放入 `docs/archive/` 并在资料索引登记。构建会核对每篇原文是否恰有一个索引入口。

## 运行离线示例

项目使用 Python 3.11 和 uv。在项目根目录执行：

```sh
uv sync --locked
uv run --locked finetune-data demo --run-dir runs/my-first-demo
```

示例用合成图像和固定响应演练构建流程。真实数据的来源、配方及运行要求见专题档案。[原始运行指南与历史记录](docs/archive/design/PROJECT_HISTORY.md) · [项目协作规则](AGENTS.md)
