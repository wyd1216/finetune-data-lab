---
name: dataset-delivery
description: 在 finetune-data-lab 构建、续批或验收版本化医疗数据包。
---

# 数据包交付

按样本单位、可见输入和目标划分验收。既有包只读，报告写入新运行目录。

- 新建或扩量按[证据](../../../docs/evidence.qmd)选择[问答](../../../docs/qa.qmd)或[报告](../../../docs/rrg.qmd)配方，直接映射确定性标签。保留来源版本、许可、原始身份和隔离原因。
- 续批或恢复按[兼容性](../../../docs/archive/design/RECIPE_COMPATIBILITY.md)复核父清单、指纹、冻结分组、缓存与累计消耗。继承与新增的数据和消耗分计。固定来源重建不算新采集，消耗未知的调用不自动重购。
- [验包](../../../docs/delivery.qmd)核对摘要、关联组跨划分泄漏、图文顺序和审计字段隔离。普通包用 `uv run --locked finetune-data verify "$PACKAGE"`，RRG 将 `verify` 换成 `rrg verify`。专项见[子命令](../../../src/finetune_data_lab/cli.py)。
- [框架兼容](../../../docs/archive/evaluation/FRAMEWORK_VALIDATION.md)须实测目标 loader、processor、collator。`verify-frameworks` 默认最多 4 条训练样本。批量用 `--max-samples N --batch-size B`，核对实际覆盖、顺序、尾批、整图几何、答案监督和截断。临时视图不改变划分和训练资格。

报告版本、路径、各划分实际数量、独立身份粒度、拒绝原因与未验项。数量不足时交付合格部分，标明 `partial` 和缺口。按证据区分工程交付、自动质检、框架预处理、医学验证和训练收益。共享发布见[资产规则](../../../../datasets/AGENTS.md)。
