# 第三方审查指南

[项目入口](README.md) · [手册导读](docs/index.qmd) · [结果与限制](docs/results.qmd) · [历史档案](docs/references.qmd)

审查前用 `git rev-parse HEAD` 记录代码版本。先判断要验证的结论，再选择下表对应的材料。历史路径均相对仓库根目录，`runs/` 为本地工作目录，`../datasets/` 为另行管理的授权资产。缺少这些目录不影响 L1。

| 层级 | 需要的材料 | 能回答的问题 | 仍然未知 |
|---|---|---|---|
| L1 独立复验 | Git、Python 3.11、uv 与锁定依赖 | 交付格式可否加载，规则能否重算和拒绝反例，汇总数字是否自洽 | 真实样本内容、来源覆盖率和医学正确性 |
| L2 授权数据复验 | 指定版本的包、清单、回执，重建还需固定来源与排除清单 | 文件是否对应历史版本，已绑定的划分和几何规则是否可重放 | 未记录的患者关系、来源标注准确性 |
| L3 专项验证 | 对应框架与处理器，或独立临床参考、模型及实验设计 | 指定预处理链是否兼容，其他研究结论各自需要什么证据 | 预处理通过无法推出训练收益或临床泛化 |

## L1 · 在新检出中运行

从仓库根目录执行 [README 的完整命令](README.md#在新检出中复验)。首次安装依赖后也可用 `uv run --locked --offline` 运行这些示例。真实 `run`、下载和训练不属于本步骤。

| 观察点 | 预期结果 | 从哪里追查 |
|---|---|---|
| 合成 QA | `dataset/trl/train.jsonl` 与 `dataset/llamafactory/train.jsonl` 各一行，同一张蓝色方块图。检查 `dataset/audit.jsonl` 与 `result.json` | [固定响应](src/finetune_data_lab/demo.py) · [运行与续跑](tests/test_pipeline.py) |
| 报告与检测 | 100×100 合成标注生成一条所见，图像左侧不推断为患者左侧。缺轮廓和空标签各有拒绝理由 | [预期输出](docs/rrg-datasets.qmd) · [配对](tests/test_btxrd_instances.py) · [检测](tests/test_source_detection.py) |
| 拒绝和篡改 | 冲突组隔离、评估身份排除、重算清单后的审计篡改均被检测到。反例测试通过表示系统拒绝了坏输入 | [隔离与验包回归](tests/test_quality_export.py) · [运行反例](tests/test_pipeline.py) |
| 汇总 | 默认检查核算排除数、划分、来源组、框架覆盖与分片批数，并比对 v3 记录的父版摘要和 v2 清单摘要。它不读取本机原件 | [JSON](validation/review-evidence.json) · [核对逻辑](scripts/check_review_evidence.py) |

汇总中的 `review_base_commit` 是核对资料时的代码基线，`reviewed_on` 是核对日期。各历史运行的代码版本和日期另见对应档案。L1 能检查摘要格式及相互引用，确认它们与真实文件一致还需 L2。

只复核最容易误判的三个反例，可单独运行下面的测试。

```sh
uv run --locked pytest -q \
  tests/test_quality_export.py::test_conflicting_connected_group_is_quarantined_without_losing_valid_groups \
  tests/test_quality_export.py::test_benchmark_pixels_exclude_entire_transitive_source_component \
  tests/test_quality_export.py::test_audit_tamper_detected_after_manifest_rehash
```

若有 Quarto CLI，运行 `make docs`。构建检查索引、书内路径与锚点。`docs/_book/` 是本地生成物。CI 的各个依赖环境存在相同用例，按环境查看跳过项和失败原因，勿把通过数相加。

### 审查效率和隔离规则

运行合成演示后，可用下列命令了解阶段耗时、包内分区和独立验包成本。[独立审查记录](docs/archive/evaluation/INDEPENDENT_REVIEW_2026_12.md)给出基线提交、反例、同机交替运行命令与适用范围。[计时原始值](validation/offline-benchmark.json)可独立重算，性能没有跨机器固定阈值。

```sh
uv run --locked python scripts/profile_pipeline.py runs/my-first-demo
uv run --locked finetune-data audit-overlap runs/my-first-demo/dataset --pixels
uv run --locked python scripts/benchmark_offline.py
uv run --locked pytest -q tests/test_source_isolation.py tests/test_rrg_integrity.py \
  tests/test_network_download.py tests/test_package_audit.py tests/test_performance_tools.py
```

## L2 · 对照一份已获授权的材料

下面三组命令相互独立。`--package` 仅核对 manifest、summary 及摘要的绑定。`--report` 另核对**原始**框架回执文件摘要、清单归属和汇总字段，可省略。新跑回执会包含不同耗时和路径，需按指标比较。要核对逐文件内容，继续执行对应的 `rrg verify`。

```sh
v2=../datasets/bone_tumor/releases/btxrd-xr-rrg-v2
uv run --locked python scripts/check_review_evidence.py --package "$v2" --report runs/btxrd-xr-rrg-v2/framework/report.json
uv run --locked finetune-data rrg verify "$v2"

v3=runs/btxrd-xr-rrg-v3/package
uv run --locked python scripts/check_review_evidence.py --package "$v3" --report runs/btxrd-xr-rrg-v3/framework/report.json
uv run --locked finetune-data rrg verify "$v3"

dev=../datasets/benchmarks/bone-xr-public-development-v1
uv run --locked python scripts/check_review_evidence.py --package "$dev"
uv run --locked finetune-data rrg verify "$dev"
```

- **v2** 的发布目录需要同级 `.validation.json`。从固定父包、质量索引、排除身份和原图重新计算，另见[来源重放命令](docs/archive/sources/BONE_RRG_ACQUISITION.md)和[构建器](scripts/build_btxrd_xr_v2.py)。v2 中含后来预留的图像。
- **v3** 为本地候选。[专用验包器](src/finetune_data_lab/btxrd_v3.py)还要访问上述 v2 包及其回执、同一发布目录下的 `btxrd-rrg-priority-xr-v1` 抽样包和 `../datasets/benchmarks/identity-union-v8.json`。v3 的 512 张子视图与完整候选重叠。
- **开发集** 需要配套回执。预期 `train=0, validation=104, test=0`。HME 和 DHA 的参考定义不同，分来源报告。评估资产及衍生物不得用于训练。

缺少材料时记录“无法复验”及缺项。摘要不匹配时记录版本差异，保留原件，不用新生成的摘要替代基准。

有多个授权包时，在上面赋值的同一终端执行 `uv run --locked finetune-data audit-overlap "$v3" --compare "$dev" --pixels`。再比较 `"$v2"` 与 `"$v3"` 检查版本重用。返回汇总且退出码为 2 表示跨分区有交集，验包失败时退出码为 1。只比较同名训练分区时，即使图像完全重复也要阅读交集数。患者交集 `null` 表示缺少可比身份。详见[指标释义](docs/review.qmd)。

## L3 · 把工程结论和科研结论分开记录

1. **框架预处理**按[验收步骤](docs/archive/evaluation/FRAMEWORK_VALIDATION.md)使用独立解释器和匹配的 processor，固定包摘要、依赖、选择数量、批大小与截断设置。默认最多 4 条，复核整包须显式覆盖全部行。检查图像顺序、像素、答案边界与掩码。环境记录见 [TRL](validation/trl.lock.txt) 和 [LLaMA-Factory](validation/llamafactory.lock.txt)。
2. **医学正确性**须独立定义参考、评审者、盲法、分歧处理和抽样范围。模板复算、来源一致和模型间一致分别只支持各自的检查结论。
3. **训练收益**须有固定模型和基线、同条件对照、排除校准与曝光材料的独立留出、样本单位及不确定性报告。Git 中的导出和预处理回执不能代替这些实验。

建议审查记录逐项列出提交 SHA、数据版本与摘要、环境、命令、预期和实测结果、跳过项、可支持的结论与未验证项。引用历史运行时保留 `partial` 状态和分母，避免上传真实逐例输出。
