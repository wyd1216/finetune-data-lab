# ULS CT：明确目标选择条件

2026-11-05。当前阶段先修复任务输入的定义，再决定是否增加模型调用。新任务是**给定预定位 VOI 与目标点的条件定位**；它不代表无提示全 CT 检出或良恶性诊断。

## 为什么需要这次调整

上一阶段在9张固定开发图上得到全参考 mean IoU 0.4092，但这不能单独说明应改窗、改提示或改来源框。本次核对原作者方法后发现：ULS 的三维二值 mask 指定一个目标病灶，裁剪区仍可能出现邻近病灶；来源未保证任意二维层面都只有一个视觉目标。[作者预印本 §3.1／A.2](https://arxiv.org/html/2406.05231v2)中的材料与[原仓库](https://github.com/DIAGNijmegen/ULS23)静态代码作为来源说明保存，未执行下载代码。预印本不冒充已获取的期刊终稿。

原 mask 的免费复核显示：9例的原生体素中心 `[128,128,64]` 均为前景；旧最大面积层没有一例等于 k=64，旧层面的二维中心只有7/9落在 mask 内，还有1例连参考框都不包含中心。因此，不能给旧图附加“目标必在中心”的假设，也不能将模型与指定 mask 的全部差异归因于边界过宽。

本次没有找到这些 Bone NIfTI 的逐例 HU 映射或减1024依据。固定数值显示 `[-500,1500]` 继续保留，不作未验证的强度修正。

## 新任务的输入、参考与限制

- 输入：固定原生 k=64 的清洁 PNG，以及统一问题中明确提供的目标选择点 `[502,502]`。该点不是框角点；不能可靠界定时允许输出 null。
- 点的依据：项目确定性的 VOI 中心 `[128,128,64]`，逐例检查原 mask 前景；它不是声称从作者字段恢复的精确原始点击。图中像素中心 `[128.5,128.5]` 按最近整数映射至0–1000，再反向落回 `[128,128]`。
- 参考：完整保留该层原目标 mask 的全部前景，外缘取 max+1，框最小边 floor、最大边 ceil。原 mask 与 CT 均不改写；mask、框、身份及 k 只作旁路记录。
- 防泄漏：重验父包的官方 test／开发前缀／原生体素门禁，并对新 k=64 PNG 独立执行实际 v8 图像排除。旧图排除通过不能代替新图检查。
- 固定10个原决定，缺标注的 `bone_00078` 继续隔离，不移点、不换层、不补第11例。重复使用同9个来源组，不增加独立患者数。

这批所有点都相同，不能证明任意点泛化或点可以自动可靠取得。最小的中心层目标仅16个原始像素；点位正确、像素配对和框架预处理不能证明其视觉可回答性。三维目标单一不等于图中只有一个病灶；本批九个中心层 mask 的二维连通性检查也只说明参考几何。

## 阶段验收

验收区分：来源与任务定义、原件到新候选的工程重推、真实训练预处理、模型质量、医学真值及训练收益。新候选仍为 `train_candidate_only`，`training_eligible=false`、`production_eligible=false`，新增正式合格训练行0。

实际构建9接受、1拒绝，完整保留10个原决定，状态 `partial`。从不可变原件重推每个新像素、mask、点、外缘框、适配器和新图v8排除的验证通过。旧候选、旧评估及既有1,000条 XR 训练包保持原字节。

TRL 和 LLaMA-Factory 均实际通过本地 MedGemma processor 的 CPU 预处理，各9行9图、4／4／1三批；张量形状分别为 `[4,3,896,896]`、`[4,3,896,896]`、`[1,3,896,896]`，各171个完整答案监督 tokens。实际解码后的 prompt 保留 `[502,502]`；原生点 `[128.5,128.5]` 在896整图中的位置为 `[449.75,449.75]`，量化提示点为 `[449.792,449.792]`，每轴偏差0.042个处理后像素，保持在最近整数误差界内。这里核对的是几何和实际tokens，不是医学可见性。

两框架分别通过翻转、图序、prompt误监督、截断、错误点及不在目标mask上的点六类反例；另有合成多图／padding控制。未加载模型权重或启动训练。完整回归 **3,061项通过，83.72秒**。框架验收仅涵盖当前整图resize配置，不能外推到任意裁剪或pan-and-scan配置。

新包manifest：`d9481235c5aa9a3e90e48ea96c414078192871733a3bac3b5afdef3442931511`；真实框架报告SHA256：`878d0407a0903c844daf150b21432e5e0d0ccbd0132a4d1b890634f7a6d00448`。独立产物审计和共享发布凭据另行保存，不以本段替代它们。

独立审计已通过：另行手解原CT／mask，重算全部9张新PNG每个像素、点的往返及前景、框和正式适配器，完整核对10个决定；对原件含缺mask的10份CT重查原生体素别名与开发排除。新PNG的字节／RGB像素身份与v8比较无命中。实际框架报告、逐批中性文件名后的适配器摘要、点／框／图片关联和六项反例均一致；独立审计没有再次运行collator，也没有把原mask前置检查当新包成功。[审计记录](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-boundary-comparison-v1/seeded-independent-audit.json)。

硬阻断网络、子进程及模型构造后，两次新候选重推验证和旧质量只读验证均通过，新增调用及阻断尝试0；107份源文件、27份旧候选、27份新候选、36份旧评估及34项补充文件的摘要／大小／mtime／模式保持一致。这是只读复验，不宣称执行了构建resume接口。[离线凭据](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-boundary-comparison-v1/seeded-offline-reverification.json)。

工程候选已发布到[共享新版本](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/candidates/uls-ct-seeded-localization-v1)，27文件、404,628 bytes，文件0444／目录0555；旧包保持冻结。[数据卡](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/candidates/uls-ct-seeded-localization-v1.card.md)、[验收侧件](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/candidates/uls-ct-seeded-localization-v1.validation.json)及[发布回执](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/candidates/uls-ct-seeded-localization-v1.publication.json)位于包外，未加入精确manifest。共享catalog由43增至44，旧43个资产对象逐值不变；没有加入benchmarks或生成身份v9，资格仍为候选。

发布后直接从共享目录完整重推验证通过，仍为9接受／1拒绝；原源、父候选、旧质量结果、v8和XR manifest均保持不变。[共享路径复验](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-boundary-comparison-v1/seeded-shared-verify.json)。

## 本阶段没有执行的实验

已实现并用反例测试统一收紧边界提示的版本化对照能力，保留独立提示／缓存／用量和全9例覆盖率比较，但因目标选择前提尚需处理，**本轮没有执行这项9调用实验，也没有将新中心层图像发送给模型**。旧9调用／185,679 reported tokens 的结果与费用仍属于上一阶段，不退款、不重新计产。

本轮来源说明核查实际10次 HTTP、315,784响应体 bytes（9次200、1次401），没有下载新增影像或 mask。原文件下载、既有模型调用与本轮新增成本分别保存。

复核证据位于 `runs/uls-voi-boundary-comparison-v1/`：`phase-plan.json`、`source-protocol-review.json`、`target-seed-audit.json`、`seeded-mask-connectivity-preflight.json`。历史方案和旧结果保持可追溯。

## 下一步的选择依据

这次解决的是“输入是否明确指定来源目标”，还没有解决“模型是否能可靠看清边界”。若继续验证，先固定这9张新图、显式点任务、提示、全参考分母及预算，单独评估条件定位；不能沿用旧图的外发记录或把不同层的旧IoU作为同任务基线。小目标和当前显示仍可能导致弃答，允许部分交付。

只有来源用途、任务可回答性和任务匹配的评估证据足够，才决定是否扩大这一辅助任务。若主要目标仍是无提示病灶检出或辅助诊断，应优先取得覆盖全图病灶／明确对照与病例关联的来源，而不是把本条件定位预览直接扩成诊断训练主集。

## 离线复现

以下命令在本项目根目录执行，源包自带固定候选、完整官方划分及v8。选择新的输出目录；正常部分构建以退出码2返回9接受／1拒绝，确认该结果后再独立验证，不能将其他错误当作部分成功。

```bash
uls_source=../datasets/bone_tumor/sources/uls-ct-batch10-originals-v1
uls_inputs=(
  --acquisition "$uls_source"
  --candidates "$uls_source/input-metadata/next-batch-candidates.json"
  --official-split "$uls_source/input-metadata/official-train-test-split.json"
  --benchmark-manifest "$uls_source/input-metadata/identity-union-v8.json"
  --parent-package ../datasets/bone_tumor/candidates/uls-ct-localization-batch10-v1
)

.venv/bin/python -m finetune_data_lab.cli build-uls-voi-seeded \
  "${uls_inputs[@]}" --output runs/REPLAY_ULS_SEEDED/candidates

.venv/bin/python -m finetune_data_lab.cli verify-uls-voi-seeded \
  runs/REPLAY_ULS_SEEDED/candidates "${uls_inputs[@]}"

.venv/bin/python -m finetune_data_lab.cli verify-uls-voi-seeded-frameworks \
  runs/REPLAY_ULS_SEEDED/candidates "${uls_inputs[@]}" \
  --processor /data/workdir/collection/wyd/LLM/models/snapshots/medgemma-1.5-4b-it/91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b \
  --trl-python /data/workdir/collection/wyd/LLM/Model_tuning/hf-finetune-lab/.venv/bin/python \
  --llamafactory-python /data/workdir/collection/wyd/LLM/Model_tuning/llm-finetune-lab/.venv/bin/python \
  --batch-size 4 --output runs/REPLAY_ULS_SEEDED/framework-preprocessing
```

这些入口不启动模型推理或训练；真实框架验收在各自已存在的独立环境中执行。不要覆盖旧包或将示例目录当生产训练资格。任务语义、任一源输入或实现变化须新建版本，不能重用旧报告冒充本次成功。
