# 骨病灶定位：来源参考基线与真实校准

日期：2026-11-04。

本轮为既有 10 条 BTXRD 来源参考定位数据补齐评分、外部定位校准和身份可行性审计。**工程链路已验收，医学标注准确率和训练收益仍未建立。** 真实 Codex 校准完成 3 例：有效框 2、弃答 1，全参考平均 IoU 为 **0.317760**；这不是 BTXRD 准确率，也不是临床通过线。

## 流程、动机与验收

| 步骤 | 必要性 | 本轮验收 |
| --- | --- | --- |
| 固定任务和坐标定义 | “格式合法”和“定位正确”不同，先明确比较对象才能解释分数。 | 采用连续矩形边界、0–1000 整数网格和固定 bonelesion 目标定义；骨折单独标注，不能只框骨折线充当目标。 |
| 验证真实训练包评分 | 正确解析 JSON 不足以证明图、答案和参考绑定正确。 | 复验 schema 6 包，从原标注重推参考框；对 10 条实际数据执行参考回放、整图框、格式错误和缺测控制。 |
| 准备外部来源参考 | 模型自评不能生成独立参考，旧类别可见性成绩也不能代表定位能力。 | 从已验证 GRAZ 原始多边形派生新定位基准；保留原始形状、图像身份、来源患者和既有划分。 |
| 冻结选择与隔离 | 按预测换图会使小基准失真；评估材料不得进入训练。 | 原 12 个来源患者／检查保持原划分；1 例多对象材料不合当前配方且不补选，形成 calibration=3、holdout=8；本轮仅调用 calibration。 |
| 隔离显式推理请求 | 避免将参考坐标、标注和病例身份直接混入定位输入。 | 显式请求仅传未标记的 8 位显示图和统一中文类别定义／定位问题；不传参考框、多边形、原 JSON、患者／来源 ID或本图阳性提示。 |
| 固定分母计分 | 丢弃难例、错误或弃答后再报平均值会掩盖覆盖不足。 | 有效、无效、空输出、显式弃答、执行错误和缺测分开统计；主指标始终以全部 3 例为分母。 |
| 有界调用与恢复核验 | 重试和中断不能重置预算，派生文件自校验不足以证明模型实际回答。 | 原解析响应绑定实际 Codex 请求键、后端缓存、用量账本和调用事件；未知消费不重复采购；完成恢复零调用且文件不变。 |
| 核实生产身份字段 | 同年龄、性别、中心不等于同患者，也不能据缺字段声称患者独立。 | 审计 BTXRD 全原表和区域 JSON；患者／检查／独立病灶数保持未知，全部 BTXRD 仍同组且仅 train。 |

本轮没有新增人工逐例标注；训练监督继续来自原始来源。**Codex 输出仅作为待测预测，不回填为真值，也不用于修改来源标注。**

上述输入隔离结论限定于显式推理请求；上层 Codex 运行环境提供的上下文未独立逐项审计，不能据此声称完全无宿主上下文或达到盲测条件。

## 坐标与评分约定

原点位于整幅图像左上角，x 对应宽度、y 对应高度。连续边界范围为 `[0,width] × [0,height]`，框顺序为 `[xmin,ymin,xmax,ymax]`；面积计算不加像素 `+1`。BTXRD 参考来自原 rectangle；GRAZ 新基准来自唯一合法 bonelesion polygon 的顶点极值，不把多个对象合并为一个框。

两者均按轴归一化至 0–1000：最小边 floor，最大边 ceil。逆变换每边量化误差严格小于对应原轴长／1000，不能称为“小于一个原图像素”或医学定位误差。训练包的实际 896×896 整幅缩放 profile 和框架预处理验收沿用[首批构建报告](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/docs/BONE_LOCALIZATION_BUILD.md)；本次 GRAZ 显示图沿用固定 16 位到 8 位显示转换，尺寸及来源坐标保持一致，不能将两种处理混称为同一模型预处理路径。

模型结构输出为 `bbox: 四整数数组或 null`、`reason: 字符串`。`null` 是显式弃答；越界、反向或退化框由评分器记为无效，不自动裁剪、修复或提取解释句中的坐标。

IoU 为交集面积除以并集面积。主分数是全部参考的平均 IoU，无效、空输出、弃答、错误、缺测均贡献 0，同时保留各自状态；另报仅有效预测的条件均值。IoU≥0.5／0.75 是描述性几何统计，不是医学准入阈值。对原浮点像素参考另报逆变换后的像素空间 IoU，避免整数网格掩盖量化差异。

## 真实 10 条训练包的确定性控制

以下使用既有 [bone-localization-v1](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/releases/bone-localization-v1/) 的全部 10 条。它们是构造控制，**不属于模型预测或医学准确率**。

| 控制 | 有效／无效／缺测 | 全参考平均 IoU | IoU≥0.5／≥0.75 |
| --- | --- | --- | --- |
| 原参考框回放 | 10／0／0 | 1.000000 | 10／10 |
| 整图框 | 10／0／0 | 0.061455 | 0／0 |
| 错误格式 | 0／10／0 | 0 | 0／0 |
| 不提供预测 | 0／0／10 | 0 | 0／0 |

整图框虽然覆盖参考区域、格式也有效，IoU 仍低，说明“覆盖到目标”不能替代位置和范围匹配。回放为 1 只证明评分与参考自洽。原始结果见[真实包控制汇总](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-localization-baseline-review-v1/package-scoring-controls.json)。

## 外部 GRAZ 定位校准结果

新基准版本为 `graz-source-localization-benchmark-1`，manifest 摘要为 `e6fd8526b00ffd07c7366f1ab5dec9169b39b69096288172954ce3468c70c059`，117 个工件。它保留 12 条来源记录，11 条符合当前单对象配方；校准 3 例、保留 8 例。本轮保留集 **0 次模型调用**，没有按结果更换或补充校准病例。

| 项目 | 真实结果 |
| --- | --- |
| 校准分母／来源患者组 | 3／3；仅指 GRAZ 来源内身份。 |
| 有效预测／显式弃答 | 2／1。有效框覆盖率 2/3，不称准确率。 |
| 无效／空输出／错误／缺测 | 均为 0。 |
| 全部 3 例平均 IoU | **0.317760**。 |
| 仅 2 个有效预测平均 IoU | **0.476640**。 |
| IoU≥0.5 | **1/3**。 |
| IoU≥0.75 | **0/3**。 |
| 原浮点像素参考 IoU | 全分母 0.314330；有效预测条件均值 0.471495。 |

相同 3 例上的确定性控制为：参考回放 1.000000、整图框 0.006341、固定中心框 0.013217；错误格式 3/3 无效。它们检查评分敏感性，不构成模型胜过临床基线的证据。

实际使用 Codex 登录后端，CLI `0.166.0`，模型身份保留为 **Codex default / unresolved**；未覆盖为未经核验的模型别名，不能称不同模型独立验证。本轮仅调用视觉定位角色：**3 次实际调用、82,177 reported tokens**，其中输入 81,727、输出 450，记录的调用总耗时约 73.73 秒；没有后端重试或缺测。订阅调用的美元成本未知，不能据此计算付费 API 成本，也不能将该小样本开销外推为千条生产成本。

配置上限为 6 次实际调用、200,000 reported tokens，每请求最多 1 次重试、超时 240 秒，重试计入同一账本。token 上限含义是账本达到上限后阻止下一次调用，不是单次响应的硬 token 上限。真实响应、逐例指标和请求绑定保存在[校准报告](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/graz-localization-calibration-v1/report.json)及其运行目录；[摘要](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-localization-baseline-review-v1/live-summary.json)便于核对汇总。

首次 CLI 的执行宿主返回了 **143**；后续检查发现持久报告、完整日志和 3 次后端尝试均记录完成。现有证据不能确定宿主退出与工件落盘的精确先后，也不能据此推断退出原因。随后同参数恢复退出码为 **0**，复验真实缓存、用量、请求事件及报告，**0 新调用、0 新 tokens，15 个文件的字节与 mtime 均不变**。见[恢复验收记录](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-localization-baseline-review-v1/calibration-resume-verification.json)。

## 身份可行性与评估隔离

BTXRD 原表有 3,746 张图及中心、年龄、性别等字段，但没有可靠患者／检查映射或官方划分。按“中心＋年龄＋性别”得到 295 种组合，其中 265 种包含多张图，最大组合有 54 张；**这些组合不是患者身份**。1,867 份区域 JSON 共 4,642 个形状的 `group_id` 均为空，不能把形状数当独立病灶数。审计仅复验已绑定的原表和全部 JSON，未再次解码影像，模型／网络调用均为 0。

因此可靠患者数、检查数、独立病灶数继续为未知；不能用人口学字段补造 ID，再随机拆图宣称患者独立验证。BTXRD 保守保留一个来源组，当前及后续同路线工程扩量均仅 train。证据见[BTXRD 身份审计](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-localization-baseline-review-v1/btxrd-identity-audit.json)。

隔离审计检查了 4,476 项图像身份观测，包括全量 BTXRD 与既有 8 个生产发布的来源图引用；该数不是去重图像数或患者数。未发现与 GRAZ 参考原图／显示图的已知身份重叠，全部 12 个原始身份及 12 个显示身份已在冻结生产排除清单内。它不覆盖未知重编码、裁剪和感知近重复，也不能证明跨来源患者互斥。见[身份隔离审计](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-localization-baseline-review-v1/identity-overlap.json)。

## 回归、复现与阶段边界

完整工程回归 **2,006 项通过**，包含固定分母、错误框、结构错误、预算中断、原响应缓存关联、账本重算、派生结果重签篡改和后端降级反例。合成反例验证工程行为；不能代替医学标注验证。见[回归日志](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-localization-baseline-review-v1/pytest.log)。

从项目根目录执行以下只读复验和已完成恢复，可复用本轮结果：

```bash
.venv/bin/python -m finetune_data_lab.cli benchmark verify-localization \
  runs/graz-localization-reference-v1
.venv/bin/python -m finetune_data_lab.cli benchmark evaluate-localization \
  runs/graz-localization-reference-v1 \
  --config configs/graz-localization-benchmark.yaml \
  --run-dir runs/graz-localization-calibration-v1 --split calibration --resume
```

新准备包可通过 `benchmark prepare-localization --parent ../datasets/benchmarks/graz-bone-reference-v1 --output runs/my-localization-reference` 从本地不可变父包重建；新评估须另建运行目录，去掉 `--resume`，会产生新的有界模型调用。参考、任务定义、实现或配置变化必须使用新运行，不能改病例、改坐标或混用旧缓存追求更高分数。

本轮没有开始训练，也没有以模型预测补写标签。GRAZ 是儿童腕部、来源阳性对象的定位参考，样本量仅 3，不能建立 BTXRD 医学标注准确率、临床敏感度／特异度或全身骨肿瘤诊断能力。旧 GRAZ 类别可见性任务成绩不移用于本定位任务，8 例保留材料也未获得本轮模型成绩。

后续 **100 条来源参考定位工程扩量已完成并发布**至 [bone-localization-v2](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/releases/bone-localization-v2/)。这 100 条包含原有 10 条，累计为 **100 条，不是 110 条**；扩量与验收详情见[100 条工程扩量报告](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/docs/BONE_LOCALIZATION_SCALE100.md)。它们仍是 train-only 来源监督候选，不能计为独立患者、正式诊断训练集或已证明有效的微调数据；是否改善模型须由冻结参考下的后续训练实验另行验证。本报告上述 3 例校准及用量统计保持原义，不因工程扩量而增加。
