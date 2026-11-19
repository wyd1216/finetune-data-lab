# ULS23：固定10个新来源前缀的CT病灶候选批次

2026-11-04，阶段实测报告。**已取得10份CT、9份原始病灶mask，交付9条来源监督的工程候选；全部9条通过独立原件／派生审计、v8隔离及真实TRL／LLaMA-Factory预处理。** 这里的10是来源文件前缀数，可靠患者数与临床检查数未知。

原件与候选包均已正式共享发布，候选状态为`partial`（9接受、1拒绝）；从共享原件、包内固定元数据及共享候选路径完整复验通过，不依赖可变run元数据或HTTP正文缓存。全回归2,885项通过，耗时74.56秒；该结果与真实双框架验收分别记录。新增正式合格训练行仍为0，现有1,000条XR训练包不变，未启动数据生成／评估模型或训练。

## 目标与固定范围

本轮从已经冻结的ULS23 v1.0.1候选清单出发，验证“自动取得现有病灶参考 → 原件配对 → 防泄漏 → 确定性派生 → 训练接口预处理”的小批量链路，不新增人工逐例标注。每个不同来源前缀最多一个既定候选，完整保留10个决定；失败不换第11个来源，也不多取相邻层凑数。

按冻结顺序，前缀为`bone_00018、00020、00033、00044、00047、00052、00069、00078、00082、00085`。它们属于官方train中的来源标识；本地交付用途另行定义为`source_supervised_preprocessing_candidates`，`split=train_candidate_only`、`intended_split=train`。两者不是训练资格证明，`training_eligible=false`、`production_eligible=false`、`qualified_training_rows=0`保持明确。

本轮目标是预定位CT VOI内、单个来源mask监督的像素定位。它不覆盖整CT盲扫、良恶性鉴别、原发肿瘤诊断、临床阴性或同患者XR＋CT/MRI联合诊断。来源mask是既有参考，不是本项目独立验证的医学真值；未验证目标视觉唯一性与可回答性。

## 流程、必要性与验收要求

| 阶段 | 为什么需要 | 验收要求与当前事实 |
| --- | --- | --- |
| 冻结候选、完整官方划分与预算 | 防止见到结果后换病例、改划分或无限重试。 | 候选10前缀及顺序固定；独立从完整官方split重推test前缀排除，整个`bone_00002`开发前缀排除。来源前缀不当作患者身份。 |
| 有界采集CT与原mask | 文件名与索引命中不足以证明实际可用。 | 精确Range、响应长度、原CT gzip的冻结中央目录CRC／大小、原label ZIP的canonical Git blob SHA1及ZIP CRC分别检查；保存原字节与每次请求结果。完整分卷档案MD5未验，未声称下载了来源全集。 |
| 显式处理来源错误 | 下载失败不能变成医学拒绝，也不能靠静默重购掩盖未知消费。 | 首轮4份mask成功，5个已完整观察的API403保留原结果，另建官方raw适配契约取同一Git blob字节；`bone_00078`的标注请求结果未知，保持隔离且不重购。 |
| 独立原件配对 | CT与mask同名不保证数组、缩放和坐标相符。 | 9对有界解码通过；原单例第四轴保留，空间shape均256×256×128，缩放、qform／sform、原生网格及严格0／1非空mask一致。原件SHA、mtime与模式前后不变。 |
| 分层防泄漏与重复检查 | 通用PNG过滤无法代替源前缀和NIfTI身份检查。 | 官方test／开发前缀门禁、`bone_00002`原CT字节与规范化native voxel别名排除、批内相同CT体素组整组拒绝，以及实际`quality.exclude_benchmark_groups(v8)`清洁PNG检查全部通过。缺mask但已取得的CT也参与重复组检查；未发现批内相同体素组。独立审计确认9张新clean图的字节及RGB像素身份均不在固定v8内。 |
| 固定选层与图像／mask同步派生 | 防止错轴、错框及挑层改善结果。 | mask各k层面积最大、并列取最小k；CT／mask同步`[:, :, k].T`，列=i、行=j。保留所有前景分量，框取非零外缘max+1，再向外整数化至0–1000。每个合格来源最多一条。 |
| 固定显示、输入与参考隔离 | 来源标注不能泄漏进图像或问题，显示规则不能按结果调节。 | 数值区间固定`[-500,1500]`，中性PNG及统一问题进入prompt；mask、源ID、k、坐标与显示审计留旁路，框仅为assistant目标。记录所选层数值范围及区间内／外比例，不据此换窗、换层、裁剪或解释为HU。 |
| 全包重推与真实框架预处理 | 仅校验JSON、PNG或manifest摘要不能证明能够训练预处理。 | 产品验证从原件重算选择、像素、mask、答案、适配器、排除与manifest并通过；独立手解源文件再次核对全部9例。实际TRL和LLaMA-Factory loader／processor／collator均覆盖9行9图、4／4／1三批、图像标记及完整答案监督边界，详见下表。 |

全部9对源文件的`xyzt_units=0`，因此间距数字只按原生坐标保存，不默认毫米。未知单位不否定已经证明的数组／体素网格对应；本配方不需要物理单位，也不据此解除毫米几何隔离、计算临床尺寸或体积。CT数值范围不构成HU校准证据。

## 实际采集、异常与预算

| 指标 | 实际结果 |
| --- | --- |
| 固定来源前缀／原CT／原mask | 10／10／9 |
| 首轮API正常取得mask | 4：00018、00020、00044、00047 |
| 官方raw恢复同一原Git blob | 5：00033、00052、00069、00082、00085 |
| 未知标注结果保持隔离 | 1：00078；保留CT，不生成参考、阴性或替代标签 |
| 本批次HTTP尝试 | 35次，包含首轮与补采 |
| 观察到的应用响应体 | 140,469,928 bytes |
| 未知消费保守预留 | 262,144 bytes，继续保留 |
| 计账响应体合计 | 140,732,072 bytes，约140.73 MB |
| 本批次上限 | 80次HTTP／350,000,000计账bytes |
| 模型调用／训练／新增人工标注 | 0／0／0 |

这些是本批次应用响应体账目，不是TLS／代理／全链路网络流量。早先试点、元数据调研及其旧扣账单独保留，不退款，也不把既有成果重计为本轮新增产量。

补采使用独立`additional-label-adapter.json`、新账本及`resolved-pairs.json`，通过原`pairs.json`摘要关联父证据。原4个成功条目、原403错误、未知00078条目和首轮合同／账本均保持原字节；只有完整已观察403的5例允许改用官方仓库raw入口，并必须重算ZIP原Git blob SHA1精确一致。新入口没有冒充原API调用成功，也没有更换标签版本。

## 实际交付与验收状态

| 验收事实 | 当前状态 |
| --- | --- |
| 10份CT／9份mask来源完整性 | 已完成；采集终态及显式补采血缘已保存。 |
| 独立原件审计 | 已完成，9对native voxel配对通过；1例缺未知标注保持隔离。 |
| 便携共享源 | 已正式发布至[uls-ct-batch10-originals-v1](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/sources/uls-ct-batch10-originals-v1)；107个文件、144,807,178 bytes，排除35个HTTP body缓存。manifest SHA256为`260a6ffbedc869c4626193dc4846fceeae9ec407e677dd14eea7c5d64c882027`。 |
| 正式工程候选包 | 已构建并完整复验：9接受、1拒绝、全部10个决定保留，状态`partial`；未知00078不生成答案或阴性。27个文件，manifest SHA256为`14b3a7a44eadf8616218afc28a283d08158dd34ecb92ab108d5059450fed3ecd`。全部v8门禁与独立候选审计通过。 |
| TRL真实预处理 | 已通过全部9行9图、3批（4／4／1），逐例完整答案19 tokens；总计171 tokens。真实像素、坐标、prompt／image／padding屏蔽和无截断均通过；未加载模型权重。 |
| LLaMA-Factory真实预处理 | 已通过同样9行9图、4／4／1三批和171答案tokens，包含实际尾批；不是移用旧单例开发样例结果。未加载模型权重。 |
| 断点恢复／无网络复验 | 已通过硬阻断网络及子进程的恢复检查：新增HTTP、网络请求、模型调用均0；348个受保护文件的摘要、大小、mtime、模式前后不变；旧用量与未知消费预留未退款。 |
| 最终候选共享发布 | **已发布并复验通过**：[27文件只读候选包](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/candidates/uls-ct-localization-batch10-v1)、[数据卡](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/candidates/uls-ct-localization-batch10-v1.card.md)、[验收记录](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/candidates/uls-ct-localization-batch10-v1.validation.json)、[出版回执](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/candidates/uls-ct-localization-batch10-v1.publication.json)。三侧边件不改包内精确manifest。本轮仅发布工程候选，不加入evaluation-only的`benchmarks`或改成训练release。 |
| 正式训练资格、医学／视觉质量与训练收益 | **未验收**。来源用途资格仍`undetermined`，合格训练行0，不启动训练。 |

两框架实测批次如下；每个框架独立执行，表中计数不可相加为18条数据。

| 顺序范围（0起、右端不含） | 样本／图像 | `pixel_values`形状 | 完整答案监督tokens |
| --- | --- | --- | --- |
| [0,4) | 4／4 | `[4,3,896,896]` | 76 |
| [4,8) | 4／4 | `[4,3,896,896]` | 76 |
| [8,9) | 1／1 | `[1,3,896,896]` | 19 |
| 合计 | 9／9 | 分批处理，不创建合并张量 | 171，各例19 |

两框架均通过4类反例控制：空间翻转、多图顺序错误、prompt被监督、截断。另用明确合成的3行／5图检验多图顺序和padding，形状`[5,3,896,896]`，padding tokens为270、答案监督tokens为20；合成控制不计入来源数据产量。原始9例长度相同，padding tokens为0，因此不能以它们替代这个padding控制。

本次实际环境版本从[框架报告](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-batch10-v1/framework-preprocessing/report.json)读取：

| 环境 | Python | torch | transformers | 主框架 | datasets／tokenizers／Pillow |
| --- | --- | --- | --- | --- | --- |
| TRL | 3.11.15 | 2.11.0+cu128 | 5.20.2 | TRL 1.16.0 | 5.1.0／0.23.3／13.0.0 |
| LLaMA-Factory | 3.11.15 | 2.11.0+cu128 | 5.6.0 | LLaMA-Factory 0.9.5（环境另含TRL 0.24.0） | 4.0.0／0.22.2／11.3.0 |

均使用固定本地MedGemma 1.5 processor，CPU执行显式整图resize配置；未启动训练。当前验收证明该配置的预处理与答案边界，不代表任意后续训练配置都兼容。独立候选审计另行手解NIfTI、重算全k面积、clean／mask像素、外缘框及适配器；对真实框架证据做逐例／逐批回执核对，未在该独立审计中再次运行collator。

原件checkpoint保存CT、mask、原label ZIP及小体量合同／账本／回执，HTTP body与原DEFLATE等缓存继续留在项目runs中，以路径和摘要记录。独立网络传输完整复查需要这些外部缓存；便携原件／产物重推通过CT原gzip CRC／大小、label Git blob SHA1／ZIP CRC和原mask字节绑定执行，不要求再次复制HTTP缓存。新checkpoint的整个文件清单成为新构建身份，不能与旧包缓存混用。

候选包包含`accepted.jsonl`、完整`decisions.jsonl`／`rejected.jsonl`、中性`images/`、旁路`reference_masks/`、`trl/candidates.jsonl`、`llamafactory/candidates.jsonl`、`contract.json`、`batch.json`、许可原文及文件manifest。正式文件名不包含train加载入口；框架验收可在隔离scratch构建临时train视图，这不会改变用途或资格。

来源许可为CC BY-NC-SA 4.0，原文摘要已固定并随候选包保存；本轮没有作出商业、临床或其他具体用途已获授权的判断。患者／检查身份未知、来源标注未独立验证、可见性与唯一性未独立评估，与工程配对是否通过分开记录。

## 复现入口

以下命令从已发布的不可变共享原件，在新目录重推本次已验收流程；官方split、冻结候选及v8均读取源包的`input-metadata/`，不依赖可变的下载缓存。每次选择新的输出目录，不得覆盖已有资产。**本批构建正常返回`partial`并以CLI退出码2结束**，因此不要用`set -e`盲串联：先确认JSON中的9接受／1拒绝和退出码2对应部分交付，再执行独立复验；其他错误不能当作已完成。

```bash
cd /data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab

.venv/bin/python -m finetune_data_lab.cli build-uls-voi-batch \
  --acquisition ../datasets/bone_tumor/sources/uls-ct-batch10-originals-v1 \
  --candidates ../datasets/bone_tumor/sources/uls-ct-batch10-originals-v1/input-metadata/next-batch-candidates.json \
  --official-split ../datasets/bone_tumor/sources/uls-ct-batch10-originals-v1/input-metadata/official-train-test-split.json \
  --benchmark-manifest ../datasets/bone_tumor/sources/uls-ct-batch10-originals-v1/input-metadata/identity-union-v8.json \
  --output runs/REPLAY_ULS_BATCH10/candidates

.venv/bin/python -m finetune_data_lab.cli verify-uls-voi-batch \
  runs/REPLAY_ULS_BATCH10/candidates \
  --acquisition ../datasets/bone_tumor/sources/uls-ct-batch10-originals-v1 \
  --candidates ../datasets/bone_tumor/sources/uls-ct-batch10-originals-v1/input-metadata/next-batch-candidates.json \
  --official-split ../datasets/bone_tumor/sources/uls-ct-batch10-originals-v1/input-metadata/official-train-test-split.json \
  --benchmark-manifest ../datasets/bone_tumor/sources/uls-ct-batch10-originals-v1/input-metadata/identity-union-v8.json

.venv/bin/python -m finetune_data_lab.cli verify-uls-voi-batch-frameworks \
  runs/REPLAY_ULS_BATCH10/candidates \
  --acquisition ../datasets/bone_tumor/sources/uls-ct-batch10-originals-v1 \
  --candidates ../datasets/bone_tumor/sources/uls-ct-batch10-originals-v1/input-metadata/next-batch-candidates.json \
  --official-split ../datasets/bone_tumor/sources/uls-ct-batch10-originals-v1/input-metadata/official-train-test-split.json \
  --benchmark-manifest ../datasets/bone_tumor/sources/uls-ct-batch10-originals-v1/input-metadata/identity-union-v8.json \
  --processor /data/workdir/collection/wyd/LLM/models/snapshots/medgemma-1.5-4b-it/91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b \
  --trl-python /data/workdir/collection/wyd/LLM/Model_tuning/hf-finetune-lab/.venv/bin/python \
  --llamafactory-python /data/workdir/collection/wyd/LLM/Model_tuning/llm-finetune-lab/.venv/bin/python \
  --batch-size 4 \
  --output runs/REPLAY_ULS_BATCH10/framework-preprocessing
```

固定输入摘要：候选`737554b90cd33642dee3970c166f891ef794439eafb5e15947425eb4a67f7671`；完整官方split `4d781d5c1f5fae991295b41f5d4cc2d3a27cbd781071fae97f17ee0a6d135c0a`；v8 `34be87bd3c586105f28603b1fc6ce6b7fabe944156d6128cff9520969136e9a6`。原始采集合同、代码、补采合同、旧试点依赖及开发源原件也进入对应契约指纹，不能仅替换配置名重用旧结果。

证据入口：[阶段计划](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-batch10-v1/phase-plan.json)、[原采集条目](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-batch10-v1/acquisition/pairs.json)、[补采终态及用量](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-batch10-v1/acquisition/additional-label-result.json)、[显式合并条目](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-batch10-v1/acquisition/resolved-pairs.json)、[独立原件审计](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-batch10-v1/independent-source-audit.json)。

实际交付证据：[共享源manifest](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/sources/uls-ct-batch10-originals-v1/manifest.json)、[源发布回执](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/sources/uls-ct-batch10-originals-v1.publication.json)、[构建结果](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-batch10-v1/build-result.json)、[候选manifest](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-batch10-v1/candidates/manifest.json)、[真实双框架报告](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-batch10-v1/framework-preprocessing/report.json)、[独立候选审计](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-batch10-v1/independent-candidate-audit.json)、[硬阻断网络的恢复复验](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-voi-batch10-acquisition-replay-v1/report.json)。

共享catalog从41项增至43项：分别新增原件与候选，旧41项逐对象保留。候选发布阶段还复核v6–v8、Spine、GRAZ、旧ULS开发原件及1,000条XR的受保护文件SHA、mtime、权限不变；新源完整文件不变。不创建v9评估身份，避免将训练意向候选反向登记为测试材料。数据卡SHA为`15c5a87dbc11958ed43500d12260d8f43a1d461db758443d0f9a906f87240fb5`，候选manifest仍为`14b3a7a44eadf8616218afc28a283d08158dd34ecb92ab108d5059450fed3ecd`。

下一步重点转为**来源具体用途条件与独立视觉质量准入**：明确许可对应的拟用场景，评估固定显示下目标可见性、参考支持、问题可回答性及错误接受／拒绝表现。通过后再另立契约与预算推进目标100条，继而依据产率和质量决定1,000–3,000条扩量；不重复已通过的工程验收来代替这些缺口。新批继续冻结来源顺序、官方test／开发前缀及重复组，不能将本批9个来源参考或既有1,000条XR直接相加，宣布临床辅助诊断主集达到目标。
