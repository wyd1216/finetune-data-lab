# ULS 显式目标点定位：开发质量筛查

真实模型评估、独立证据审计及完成态恢复已通过工程验收，`evaluation.status=complete`：**9 次调用中 2 条返回有效框、7 条弃答**，非法框、空输出、执行错误、缺测均为 0。全 9 条平均 IoU 为 **0.1731**；有效框条件均值为 **0.7791（n=2）**。本轮新增正式训练行 **0**，原有 1,000 条 XR 训练数据保持不变。

这是固定显示、给定目标点条件下的开发筛查。来源监督、模型观察、独立证据核算与医学真值分别保存；不按几何分数或模型自评提升训练资格。[实际模型报告](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-seeded-quality-v1/evaluation/report.json)、[完整本地汇总](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-seeded-quality-v1/result-summary.json)

## 输入与流程

固定 10 个来源前缀决定形成 9 条候选；`bone_00078_lesion_01` 缺原 mask 且有未知消费，继续隔离，不重购、不替换、不造阴性。9 个来源组不等于 9 位患者，可靠患者及临床检查数仍未知。

模型接收固定中心层 `k=64` 的 9 张清洁 PNG，共 **278,207 bytes**，以及同一问题和合法任务点 `[502,502]`。该点是项目派生、经原 mask 核对的 VOI 中心，不称原作者精确点击字段。原 mask、参考框、来源身份、层号和逐例统计仅在评分侧；图中没有点或轮廓覆盖。[冻结计划](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-seeded-quality-v1/phase-plan.json)、[精确输入与目标服务](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-seeded-quality-v1/payload-review.json)

流程为：冻结来源、图片及协议 → 核对实际输入 → 模型独立输出框和观察 → 与原 mask 派生框比较 → 独立复算证据及账目 → 完成态恢复核验。模型不能修改来源参考，弃答不改变原标签。

包的 manifest SHA256 为 `d9481235c5aa9a3e90e48ea96c414078192871733a3bac3b5afdef3442931511`。旧最大面积层与本轮中心层、显式点任务都不同，**不作 paired 分数比较或因果改善结论**。固定点和预定位 VOI 也不证明任意点泛化或全 CT 盲检。

## 实际结果

全部 9 条均保留在分母；弃答的 IoU utility 贡献为 0，未被当成有效框或临床阴性。

|指标|结果|
|---|---:|
|有效框／全部参考|2／9（22.22%）|
|弃答／非法／空输出／错误／缺测|7／0／0／0／0|
|归一化 mean IoU，全部 9 条|0.173140|
|归一化 mean IoU，有效框条件 n=2|0.779129|
|原像素 mean IoU，全部 9 条|0.169514|
|原像素 mean IoU，有效框条件 n=2|0.762813|
|参考面积覆盖 utility，全部 9 条|0.218905|
|IoU≥0.5／≥0.75，仅描述几何|2／9；1／9|

|样本|状态|归一化 IoU|原像素 IoU|参考面积覆盖|预测／参考面积|框含给定点|可见／显示自评|
|---|---|---:|---:|---:|---:|---|---|
|001|弃答|—|—|—|—|不适用|未知／否|
|002|弃答|—|—|—|—|不适用|未知／否|
|003|有效框|0.6632|0.6414|1.0000|1.5078|是|是／是|
|004|弃答|—|—|—|—|不适用|未知／否|
|005|弃答|—|—|—|—|不适用|未知／是|
|006|弃答|—|—|—|—|不适用|未知／否|
|007|弃答|—|—|—|—|不适用|未知／否|
|009|有效框|0.8951|0.8842|0.9701|1.0541|是|是／是|
|010|弃答|—|—|—|—|不适用|未知／否|

003 的预测框为 `[461,441,543,535]`，009 为 `[429,461,563,578]`。两框均按闭合连续外缘规则 `xmin≤502≤xmax`、`ymin≤502≤ymax` 包含点；其他 7 条不适用，不能算作点排除或阴性真值。有效框共 2 个不同框，各坐标分别有 2 个不同值；多样性和点包含仅描述行为，不能证明模型利用了图像而非中心先验。

模型自评 `target_visible` 为 2 个 true、7 个未知；`display_adequate` 为 3 个 true、6 个 false；模型旗标内部不一致计数为 0。005 自评显示足以尝试定位，但仍无法界定边界而弃答，原响应完整保留。上述自评不构成独立视觉真值。

`sample-002` 原参考只有 **16 个前景像素**。003、004、009、010 的目标内原生数值高于固定显示上限的比例分别为 **69.55%、93.75%、52.01%、81.87%**；全部样本和原 mask 均保留。裁剪比例与模型判断是不同事实，不能据此单独判定标签错误或视觉可回答性，不换窗、不换层、不减 1024。数值窗 `[-500,1500]` 不称 HU，未知空间单位不称毫米。

确定性工程对照的全 9 条 mean IoU：oracle 来源框回放 **1.0000**、整图 **0.0106**、固定中心 `[250,250,750,750]` **0.0423**、坏格式 **0.0000**。这些没有调用模型，不是医学合格线；数据全为来源阳性，特异度未测。

## 用量及验收证据

实际账本为 **9 attempts、186,864 reported tokens = 185,382 input + 1,482 output**；finished 事件观察时延合计 **185.410784 秒**。未知用量次数、保守未知 token 借记、未决调用及重购均为 0。预算为最多 9 次、300,000 tokens 调用间阈值、每次 240 秒、零重试；累计 token 阈值不是单次调用硬上限。[原始账本](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-seeded-quality-v1/evaluation/codex_usage.json)

后端为登录的 Codex CLI `0.166.0`，模型标识为 **`Codex default (unresolved)`**，不能据此归因于某个具体模型。旧不同任务的 9 次调用／185,679 tokens 单列，不复用为本轮结果，也不退款。汇总、独立审计及完成态恢复均没有额外模型调用。

|验收项|实际状态及边界|
|---|---|
|新适配器专项|32 项通过，9.24 秒；是工程测试|
|完整回归|3,093 项通过，94.43 秒|
|独立实现及调用前审查|passed；准确绑定新图片、点问题、严格四字段响应与实现快照|
|真实调用|complete；9 条均有原响应，2 有效框、7 弃答|
|独立保存证据审计|passed；独立 Fraction 复算几何、账目、点包含，全部原 cache／attempt／event／command 绑定一致|
|完成态零调用恢复|passed；实际 verify → resume=True → verify，13 项检查通过，硬阻断触发次数 0，无新模型、网络或后端构造|

证据：[实现审查](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-seeded-quality-v1/implementation-review.json)、[终态回归日志](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-seeded-quality-v1/full-regression.log)、[调用前审查](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-seeded-quality-v1/pre-dispatch-audit.json)、[独立实证审计](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-seeded-quality-v1/acceptance-live-independent-audit.json)、[完成态恢复回执](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-seeded-quality-v1/recovery-verification.json)。调用前审查早于完整测试结束，其旧 pending 字段保留当时事实；完整测试以终态日志为准。

恢复前后，本轮和旧轮 evaluation、原件、父候选、新候选、代码、锁文件及拒绝／授权历史的 SHA256、大小、mtime 和 mode 保持一致，原 9 次调用／186,864 tokens 不重置。恢复成功不构成第二次模型评估。

## 当前资格与下一步

当前结论是：显式点任务及其证据链已实际运行，当前固定显示中有 7 条未获可靠边界回答。不能用 2 条有效预测的条件均值替代整批可回答性，也不能把 7 次弃答变成原标签错误或临床阴性。

正式用途仍为 `source_supervised_preprocessing_candidates`，`split=train_candidate_only`、`training_eligible=false`、`production_eligible=false`、`qualified_training_rows=0`。已完成的真实双框架预处理只证明接口可消费；来源用途资格仍 `undetermined`，独立医学／视觉真值、任意点泛化及训练收益未验收。本阶段没有新增训练、数据发布、benchmark 身份或百条扩量。

下一步先按固定显示、小目标与来源目标边界的证据分析弃答原因；若有依据调整显示，应另立配方与固定验收，不修改旧 PNG／mask 或沿用旧成绩。来源用途与任务匹配质量证据满足前，不据本轮分数推进正式训练或百条扩量。

授权历史：首次自动审批因旧授权仅覆盖旧图片而拒绝，未创建进程；用户随后明确回复“授权发送这9张新图并执行评估”，本次按具体新输入及既定预算完成。[首次拒绝](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-seeded-quality-v1/execution-rejected.json)、[新授权回执](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-seeded-quality-v1/payload-authorization-granted.json)、[授权前报告备份](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-seeded-quality-v1/report-pre-authorization.md)
