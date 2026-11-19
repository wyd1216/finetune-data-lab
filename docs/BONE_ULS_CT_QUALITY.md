# ULS23 CT候选：固定显示质量筛查

2026-11-04启动预检，2026-11-05完成真实调用。**本阶段检查现有9条CT工程候选是否能在当前固定显示下支持定位回答，不增加数据、不改标签，也不据模型自评授予训练资格。** 模型实测状态统一记录在本文末尾的“实际执行结果”中。

## 为什么需要这一阶段

前一阶段取得10份CT和9份原mask，9条候选已通过原件配对、确定性派生、防泄漏及真实TRL／LLaMA-Factory预处理。这证明源文件、坐标和训练接口能够衔接；尚不能证明模型能从交付PNG中辨认目标。固定数值显示可能丢失对比度，同一预定位VOI也可能存在目标歧义，因此先筛查显示与任务可回答性，再决定是否需要新的显示配方。

本次固定使用全部9条已接受候选及原顺序，缺标注的`bone_00078`保持拒绝，不补购、不换病例。它们已参与工程开发，**不是独立holdout**；9是来源前缀／候选数，可靠患者数和检查数仍未知。即使来源属于官方train，也不表示当前候选已具备训练资格。当前`training_eligible=false`、`production_eligible=false`、合格训练行0保持不变。

范围与预算见[阶段计划](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-quality-v1/phase-plan.json)，原批次事实见[批次验收说明](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/docs/BONE_ULS_CT_BATCH10.md)。本阶段不修改旧CT、mask、候选包、显示图像或benchmarks，不开始100条扩量或训练。

## 来源用途和监督边界

[ULS23 Zenodo v1.0.1](https://zenodo.org/records/10035161)声明数据采用CC BY-NC-SA 4.0；本轮实际取得的[原LICENSE](https://zenodo.org/api/records/10035161/files/LICENSE/content)与发布元数据的MD5一致。[许可原文](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en)包含非商业用途限制、分享时署名及修改说明、共享改编材料的ShareAlike条件。官方记录与[原标注仓库README](https://github.com/DIAGNijmegen/ULS23/blob/main/README.md)链接配套训练labels；当前原mask的Git blob身份已在采集阶段验证。检查中未发现冲突的mask专用许可，也未取得逐mask独立许可头；不据此另行裁定法律覆盖，更不将数据许可自动扩展为整个软件仓库的许可。

用户此前声明用途为非商业学术研究，所属单位为Beijing Xinglv Technology Co., Ltd.算法部。两项事实同时保留；公司所属既不能单独证明不符合非商业条件，也不自动证明具体用途获许可。本报告不裁定商业部署、训练权重法律性质或法律资格，**不增加人工新批准或逐例标注要求**。

当前`Radboudumc_Bone`来源按报告提及骨病变筛选，由有经验的放射科医师识别并三维分割，包含硬化及溶骨病灶；不能与DeepLesion3D的学生多数投票标注混同。原mask提供的是来源病灶区域参考，不是逐例病理、良恶性、原发骨肿瘤或骨转移真值。[原论文摘要](https://pubmed.ncbi.nlm.nih.gov/40054149/)描述癌症随访CT的泛病灶分割；775病灶／284患者属于其评估队列，不能当作当前骨病灶训练VOI或9个来源前缀的患者数。[期刊全文入口](https://doi.org/10.1016/j.media.2025.103525)及[challenge数据页](https://uls23.grand-challenge.org/datasets/)本轮返回403，未冒称完成全文核查。

预定位VOI上的阳性mask不能验证全CT盲检，未标区域也不能变成阴性。患者／检查映射及完整脱敏声明未得到充分可核查证据，文件名前缀不升级为患者身份。来源事实、限制及逐URL获取记录见[来源用途核查](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-quality-v1/source-use-review.json)。**本轮该项实际为10次官方元数据HTTP尝试、883,386应用响应体bytes**，与此前影像采集分开记账；本项没有下载影像／mask或调用模型。

## 显示预检已经发现什么

独立预检确认全部9张现有PNG逐像素符合冻结的数值映射：`floor(clip((native_scaled + 500) / 2000, 0, 1) * 255 + 0.5)`。原CT与mask的固定选层、同步转置及图像字节保持不变。这里的`[-500,1500]`是**native缩放数值区间，尚无HU校准证据**；空间单位未知与强度校准是两项不同事实，不能据此推断需要减1024，也未执行这种修正。

所选层原mask内，native数值严格大于1500的比例为：

| 候选 | 高端裁剪比例 |
| --- | --- |
| `sample-003` | 69.72% |
| `sample-004` | 73.56% |
| `sample-010` | 59.17% |
| `sample-009` | 42.88% |

其中3例超过一半。该统计说明目标区域部分数值映射到显示上限、灰度区分有所损失；**不能单凭它判定病灶不可见、医学标签错误或图像不能回答**。PNG等于255的比例还包含端点附近的取整，不能代替上述严格裁剪比例。熵、饱和比例仅作描述，不作为医学合格阈值。原mask和目标区域统计只在评分侧使用，不进入模型输入。完整9例统计及原件／候选前后保护记录见[显示预检](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-quality-v1/display-preflight.json)。

## 模型筛查与验收设计

先进行**不见参考答案的独立作答**，再保存原响应、离线与来源参考比较。每例模型只接收中性命名的现有清洁PNG和统一定位任务；mask、参考框、源ID、选层k、目标统计、先前判断均不进入输入。隔离工作目录并关闭工具／web／MCP访问，避免模型读取项目中的旁路答案。它属于输入隔离，不等于不同模型验证或独立医学验证。

模型输出定位框或弃答，并报告`target_visible`、`display_adequate`及理由。后两项是模型对当前PNG任务的自述，不能充当来源医学真值、阴性标注、新mask或新的训练资格。框非空却称目标不可见的响应单独标记不一致，不购买修复。来源比较在响应冻结后计算严格框IoU、全参考分母utility、覆盖率及预测／参考面积比；0.5和0.75仅为几何描述阈值，不作为临床准入线。

报告始终保留**全部9条参考分母**，分别列出有效框、弃答、无效、空输出、执行错误和缺测，另报有效预测条件均值，不能只展示成功返回的子集。参考框回放、整图框、固定中心框及格式错误作为无模型成本的确定性对照；反向框及弃答／错误／缺测计数另由工程回归反例覆盖。低IoU可能涉及模型、显示、歧义或参考区域差异，不能单凭一次结果确定原因；高IoU也不证明医学可靠性、患者独立性或训练收益。

计划最多9次Codex登录调用，零重试，单次超时240秒，reported tokens阈值300,000。**token阈值在调用之间检查，不能硬性中止正在执行的一次调用**；可能因单次结果使累计用量越过阈值，此后停止，剩余样本如实缺测。恢复复用已保存响应；已发出但消费未知的逻辑请求保留原记录，禁止重新购买。实际调用数、reported用量、未知消费及停止原因必须分别披露，不能提前宣布9例通过。

验收包括输入与代码指纹固定、所有9条结果可追溯、严格结构与几何评分、全分母异常计数、零重试和恢复不新增调用、原件／候选／基准前后不变。工程控制通过、模型显示筛查结果、医学验证及训练收益分别报告。如需改窗／改层，应先建立新的冻结版本，不能看过本轮结果后原位调节。

## 复现入口

以下为本阶段计划使用的CLI。输入均为共享不可变源和候选，固定候选清单、官方split及v8身份文件均取自源包`input-metadata/`；运行产物仅写项目`runs/`。`evaluate`首次启动可能调用模型；已存在运行仅通过`--resume`复用，不删除运行目录规避未知消费。`verify`复算保存证据，不新增推理。

```bash
cd /data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab

ULS_SOURCE=/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/sources/uls-ct-batch10-originals-v1
ULS_PACKAGE=/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/candidates/uls-ct-localization-batch10-v1
ULS_QUALITY_INPUTS=(
  "$ULS_PACKAGE"
  --acquisition "$ULS_SOURCE"
  --candidates "$ULS_SOURCE/input-metadata/next-batch-candidates.json"
  --official-split "$ULS_SOURCE/input-metadata/official-train-test-split.json"
  --benchmark-manifest "$ULS_SOURCE/input-metadata/identity-union-v8.json"
  --config configs/uls-voi-quality.yaml
  --run-dir runs/uls-voi-quality-v1/evaluation
)

.venv/bin/python -m finetune_data_lab.cli evaluate-uls-voi-quality \
  "${ULS_QUALITY_INPUTS[@]}"

.venv/bin/python -m finetune_data_lab.cli verify-uls-voi-quality \
  "${ULS_QUALITY_INPUTS[@]}"
```

## 实际执行结果（2026-11-05）

**真实评估已完成：9次Codex调用，8个有效定位框、1次明确弃答；全9条来源参考的平均IoU为0.4092。** CLI以退出码0结束，[真实结果报告](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-quality-v1/evaluation/report.json)为`status=complete`、`validation_mode=live`、`runner_origin=configured_backend`。恢复零新增调用验收及独立实测审计均已通过。这表示固定流程及证据核对完成，不表示模型显示质量、医学准确性或训练资格通过。

[当前最终验收](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-quality-v1/acceptance-live-v1.json)为`status=complete`，SHA256为`c98fb9356e062658fbe550d393c7b2006321c3e3ba191edcb92cf25b69cfd0ec`；其完成范围是真实筛查执行、保存证据的独立审计及硬阻断恢复。医学真值、独立视觉真值和临床特异性仍未验证，正式合格训练行仍为0。该新记录承接授权后的实测，不覆盖下述旧pending历史记录。

用户于北京时间2026-11-05明确授权本批9张CT PNG至Codex，[新增授权记录](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-quality-v1/payload-authorization-granted.json)绑定精确载荷、最多9次调用、调用间300,000 reported tokens阈值及零重试。[执行记录](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-quality-v1/execution.json)绑定冻结实现与该授权，真实启动时间为2026-11-04 22:38:04 UTC，即北京时间2026-11-05 06:38:04。实际使用`codex-cli 0.166.0`；[模型回执](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-quality-v1/evaluation/model_provenance.json)只能确认`Codex default (unresolved)`，未解析出确切模型名称，不能补写某一型号。

| 指标 | 实际结果 |
| --- | --- |
| 固定参考／完成响应 | 9／9 |
| 有效框／明确弃答 | 8／1（`sample-006`） |
| 无效／空输出／执行错误／缺测 | 0／0／0／0 |
| 全9参考平均IoU | 0.409239；弃答贡献0，保留全9分母 |
| 有效8框条件平均IoU | 0.460394；不能替代全分母指标 |
| IoU≥0.5／IoU≥0.75 | 4／9（44.44%）／0／9；仅描述几何一致性 |
| 原像素坐标全9参考平均IoU | 0.402754；与0–1000量化框指标分别报告 |
| `display_adequate=true` | 9／9，均为模型自述 |
| `target_visible=true`／null | 8／1；无已验证阴性 |
| 质量标志自相矛盾 | 0；不等于医学描述正确 |
| 实际调用／重试／消费未知请求 | 9／0／0；未重购未知消费 |
| reported输入／输出／合计tokens | 184,050／1,629／185,679 |
| 模型调用阶段累计耗时 | 336.923696秒；与完整进程墙钟时间分开 |
| 美元费用 | 未取得；Codex登录调用不能据tokens推算API账单 |
| 新增正式合格训练行／训练 | 0／未启动 |

逐例结果如下。预测面积比为预测框面积除以来源参考框面积；大于1不等于完整包含，完整坐标、参考覆盖率与原像素IoU见原报告。每例`display_adequate`均为true，表中不重复列出。

| 候选 | 响应 | 量化框IoU | 预测／参考面积比 | 模型称目标可见 | 来源mask内高端裁剪 |
| --- | --- | --- | --- | --- | --- |
| `sample-001` | 有效框 | 0.2318 | 4.109 | true | 18.74% |
| `sample-002` | 有效框 | 0.2298 | 4.352 | true | 8.55% |
| `sample-003` | 有效框 | 0.6310 | 1.549 | true | 69.72% |
| `sample-004` | 有效框 | 0.5343 | 1.234 | true | 73.56% |
| `sample-005` | 有效框 | 0.5627 | 1.483 | true | 6.79% |
| `sample-006` | 弃答 | — | — | 不确定（null） | 0.00% |
| `sample-007` | 有效框 | 0.4728 | 2.115 | true | 7.28% |
| `sample-009` | 有效框 | 0.5456 | 1.833 | true | 42.88% |
| `sample-010` | 有效框 | 0.4753 | 2.104 | true | 59.17% |

**8个有效预测框的面积均大于来源框，面积比最小／中位／最大为1.23355／1.96846／4.35219。** 其中仅4／8完整包含来源框，不能将面积更大解释为全部包住目标。`sample-001`和`sample-002`约为来源框的4.11和4.35倍，覆盖到目标大部分区域仍可产生低IoU；因此“找到附近异常”和“按来源标注紧框定位”需区分。这一差异不能授权修改原mask或放宽门槛。模型附带的解剖／征象文字没有独立核验，不转为新的医学监督标签。

裁剪预检与结果也不能构成因果结论：目标高端裁剪69.72%和73.56%的`sample-003／004`，IoU分别为0.6310和0.5343；唯一弃答`sample-006`的目标高端裁剪为0%。这些跨例观察既没有证明“高裁剪导致定位不足”，也没有证明裁剪无影响，不足以立即决定改窗。9次`display_adequate=true`同样不是独立视觉质量证明；`sample-006`同时表示显示充分但不能可靠界定目标，协议允许这种不确定性。

### 中心先验与解释限度

冻结工程控制的全9平均IoU为：来源框回放1.000000、整图框0.015915、宽中心框`[250,250,750,750]`为0.063658；格式错误确定性对照与真实模型结果分开，反向框／异常计数另由回归测试覆盖，不称为本次额外baseline。另有[设计审查中的探索性中心先验](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-quality-v1/design-review.json)：小中心框`[400,400,600,600]`得到0.302881，**该框是在看过本9例参考后选择，既不是盲选baseline，也不是冻结产品准入线**。它揭示预定位VOI存在中心先验，不能以模型高于宽中心框就断言独立病灶识别能力。

这9例均为来源阳性预定位VOI，并且层面由原mask最大面积确定；它们是开发材料、没有可靠患者独立性、没有阴性参考，无法评估全CT盲检、特异性、临床良恶性或训练收益。下一步优先核对定位目标语义及官方强度转换资料，在已有开发来源上冻结对照、验证改进，再决定扩量；不按低IoU重画原mask、不从数值分布猜测HU偏移、不因模型自述通过便扩至100条。

### 离线证据与历史记录

[完整回归日志](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-quality-v1/full-regression.log)记录2,923项通过、74.69秒；[实现冻结记录](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-quality-v1/implementation.json)绑定17个模块、契约、配置及来源／显示预检摘要。[独立离线验收](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-quality-v1/offline-acceptance.json)重算全部9例原CT／mask、显示像素及裁剪／熵统计，并核对实现和受保护资产。来源核查实际10次元数据HTTP尝试、883,386响应体bytes继续单列，不计为图像外发或模型调用。

2026-11-04首次启动被自动审批安全审查拒绝，原因是当时授权未明确覆盖这9图载荷及Codex目的地；该要求来自自动审批，并非SKILL或项目规则新增的人工审批。那次命令未执行、图像外发0、模型调用0，没有重试或间接传输，详见[原拒绝记录](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-quality-v1/payload-authorization-status.json)。[原阶段验收汇总](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-quality-v1/acceptance.json)的`partial_pending_payload_authorization`及0调用保留原字节，**仅为历史快照，不是当前状态或本轮调用计数**。原[精确输入清单](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-quality-v1/payload-review.json)固定9张PNG（合计278,305B）、统一提示及响应结构，清单中的本地映射不传给模型。

真实报告SHA256为`797fbb0bd3245a32461d4fbb14733fd4173837a9328eb5b3ad8378e56e83c91a`，运行指纹为`d4122f59944d168658111205f7b1f01e57c8eb163ceadc8b994d0736bb6dce89`。

[恢复验收](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-quality-v1/recovery-verification.json)已实际`passed`，SHA256为`112eb6025220e59e0662e94b16ff19c1c0893a5954c63eb9b15b4753417548c2`。在硬阻断socket、子进程、`os.system`、runner构造与推理入口的条件下执行`verify → resume → verify`，新增模型／HTTP／网络／子进程／runner构造均0；attempt、event、cache及命令证据没有新增，报告完全一致。36个评估产物、107个共享源文件、27个共享候选文件和26个补充实现／配置／元数据／开发输入文件的SHA、大小、mtime与模式前后不变（仅排除运行锁文件）。这证明完成态恢复复用既有证据，没有再次购买调用；不证明医学正确。

[独立真实审计](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-quality-v1/independent-quality-audit.json)已实际`passed`，SHA256为`2b191467312127e985be2cd47e4bcfe673585a253bf19af427be3e539197b70b`。审计核对9次调用的完整cache、单次attempt、event、命令argv、授权链和全9参考分母，独立手算量化框与原像素IoU，并复核历史pending／拒绝原字节、全部11项旧资产保护记录及源／候选均不变；审计新增模型和网络调用均0。这里通过的是结果与证据一致性，不是对医学标签或可见性的独立裁决。

候选`training_eligible=false`、`production_eligible=false`、合格训练行0不变，本轮不修改原件／候选／基准，不启动100条扩量或训练。
