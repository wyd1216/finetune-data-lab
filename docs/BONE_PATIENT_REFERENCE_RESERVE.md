# 患者分组评估参考：新阳性储备与阴性来源缺口

日期：2026-11-04。本阶段已取得并发布 **17 张 GRAZ 原始腕部 XR、17 份原始标注及 17 张固定显示图，覆盖 10 位来源患者**。17 个单 polygon 定位参考全部通过原件与几何复核；这些是来源相对阳性储备，不是 17 位患者、临床诊断真值或完整正负临床测试集。训练集保持 [bone-detection-v3](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/bone_tumor/releases/bone-detection-v3/) 的 **1,000 条**，本轮新增训练行和模型调用均为 0，没有启动训练。

## 为什么先完成这一步

千条训练包已能通过指定训练框架预处理，但来源患者／检查未知，单靠继续扩量不能回答泛化与临床误报问题。本阶段并行核查正常参考访问条件、调查更匹配的原始队列，并将可公开取得的既有阳性标签变成新的患者分组参考储备。标签来自原发布，未新增人工标注或模型补标。

| 步骤 | 动机 | 本轮验收结果 |
| --- | --- | --- |
| 官方访问与监督核查 | 公开论文、可访问元数据和可下载影像是不同状态，正常／异常也未必匹配肿瘤检测。 | MURA 固定官方 API 仅匿名 metadata，无 sample；BTXRD 官方仍只有 v1，无新增患者映射；更匹配的原作者队列仍需申请及核验。 |
| 先冻结患者完整范围 | 只排除入选图片会遗漏同患者的其他检查或视角。 | 17 候选／10 来源患者／11 来源患者检查键；其完整 CSV 范围为 **50 图／27 键**，全部预留为 evaluation-only；原 12 患者／39 图保持原划分。 |
| 补齐已有生产身份 | 旧审计遗漏后续发布图，会漏检重叠。 | 核对当前全部骨肿瘤训练发布，补解码旧审计之后新增的 3 张已发布图；共固定 10,402 个已知训练／旧参考字节身份。不是重新解码全部源语料。 |
| 有界原件采集 | 无需下载全部约 16 GB 的影像归档，也不能只相信检索索引框。 | 固定原档成员的 Range、中央目录、成员头、CRC、长度、原 PNG16 与原 JSON 配对均通过；没有换患者或候选。 |
| 参考重建与隔离 | 数值合法不能当医学正确，重复图片也不能算独立患者。 | 17 个合法单 polygon 的顶点 extrema 确定性量化框，无合框、裁图或重标；原字节／原生像素／显示身份无重复或已知训练／旧参考重叠。 |
| 独立复核与恢复 | 构建器可能共享错误，恢复不应重新下载或改写完成收据。 | 独立脚本从原 CSV、ZIP、PNG16、JSON、Fraction 几何及固定显示重算通过；159 文件 SHA256、大小和 mtime 恢复前后不变，新增 HTTP／模型调用为 0。 |
| 实际评分接口与发布 | 参考需可进入明确接口，身份清单需兼容现有排除器。 | 公共评分文件接口的参考回放、全弃答、缺测三组控制通过；原包及外置身份适配／v5 合并清单发布完成，34 个原图／显示图在实际排除接口中逐个拦截。 |

## 实际资产与用途

共享入口为 [graz-patient-positive-reserve-v1](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/benchmarks/graz-patient-positive-reserve-v1/)，原运行目录保留相对链接；[外置验收回执](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/benchmarks/graz-patient-positive-reserve-v1.validation.json)绑定 manifest。包共 **159 文件、56,223,054 bytes**，其中原图与显示图各 17 张，是同一批数据的两种表示，不应相加为 34 个独立病例。全部为 evaluation_reserve，没有训练适配器或 SFT。

患者 ID 只在固定 GRAZ v2 来源内可靠。27 是 CSV 的患者＋study_number 组合键，不是独立核实的临床检查数；跨来源患者独立性、临床真值和模型预训练曝光未知。来源为儿童腕部 bonelesion 类别，不说明恶性、病理或全身骨肿瘤诊断。患者 674、2737 曾有开发用原标注探针，故不称全流程盲测；本阶段这些新图未调用模型。

框依据原 polygon 顶点极值，连续边界按宽高归一化至 0–1000，最小边 floor、最大边 ceil，不栅格化加一或改变原图。原图保留 16 位数值身份，显示复用固定全范围 `png-u16-fullrange-round-1`，没有逐图增强、裁剪或标注叠加。这是数值／配对验收，非医学显示或诊断准确率证明。

本次完整离线回归 **2,399 passed**；[独立原件复核](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-patient-reference-readiness-v1/independent-reference-audit.json)、[恢复回执](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-patient-reference-readiness-v1/resume-verification.json)及[评分接口控制](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-patient-reference-readiness-v1/scoring-adapter-controls.json)分别记录。参考回放 IoU=1、全弃答覆盖率=0、缺测数=17 仅验证评分逻辑，不是模型表现。现有 `evaluate-detection` 仍保留原固定 12 患者契约；新储备的模型评估需另立协议／适配与调用预算，不把本次准备等同已完成推理或训练预处理。

## 阴性参考为何仍有缺口

[MURA 本轮官方访问核查](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-patient-reference-readiness-v1/mura-access-review.md)得到新的明确证据：固定版本 API 返回 `publicAccessLevel=metadata`、`accessLevel=metadata`、`sampleConfiguration=null`，当前没有匿名图像／样本访问。平台支持部分匿名公开数据，障碍是本数据集的实际访问级别；不是所有 Redivis API 都需要账号。[官方数据入口](https://stanford.redivis.com/datasets/cv1a-apytk3j44?v=1.0)、[本次读取的 API](https://redivis.com/api/v1/datasets/AIMI.mura_msk_xrays:cv1a:v1_0)。

MURA 的原 normal／abnormal 是检查级广义肌骨监督，取得授权后也应另立来源正常任务，保留患者及全部视角；不能直接拼接为本项目骨肿瘤临床二分类真值。实际影像、患者目录及具体使用条款尚未取得。本轮没有注册、接受新协议或发送申请消息。

[替代来源核查](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-patient-reference-readiness-v1/alternative-sources-review.md)确认 BTXRD 目前官方仍只有原 v1／单一归档，无新增可靠患者映射；镜像或论文声称患者划分不能补造该字段。Rambam 原作者队列具有更匹配的 normal、病灶框及患者划分描述，但数据按请求提供，原包、许可及映射尚未取得。CNUH 等候选也尚未完成可获取性与身份核验。以上不是全领域穷尽结论，本轮新取得任务匹配的临床阴性参考为 **0**。

## 预算、发布修复及防泄漏边界

采集上限 80 HTTP／60 MB，实际 **68 次 HTTP、14,620,791 响应体 bytes**，没有失败或未知传输，成员 CRC 与长度通过；不是全 ZIP MD5 验证。另有官方元数据 5 次本地 HTTP／20,119 bytes；网页工具共 38 次可见检索／打开操作，底层重定向与字节不可精确观测，没有将其混称为下载账本。模型调用、训练和新人工逐例标注为 0；本地开发计算未折算美元成本。

发布时发现内部身份文件用整数版号，通用合并器要求字符串版号。保留原包全部字节，增加[外置身份适配清单](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/benchmarks/graz-patient-positive-reserve-v1.identities.json)，绑定原 manifest／身份文件摘要后合并为 [identity-union-v5](/data/workdir/collection/wyd/LLM/Model_tuning/datasets/benchmarks/identity-union-v5.json)：**177 个显示身份、29 个原字节身份、2 篇原文献排除**。失败及恢复记录见[发布修复回执](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/bone-patient-reference-readiness-v1/publication-recovery.json)。没有重新下载、改写原图或改变参考标准。

v5 只落实已获图像的字节／像素排除，通用合并器不执行 `patient_groups`。完整 50 图的患者预留作为独立来源约束保留；GRAZ 继续 evaluation-only。未来生产连接器须在采样前落实患者范围，不能将 34 次已知图像拦截称作未知同患者图像、任意裁剪或跨来源患者的全局保证。新骨任务可显式使用 `--benchmark-manifest ../datasets/benchmarks/identity-union-v5.json`；旧运行继续原 v4 及原指纹，不改写历史数据。

## 复验入口及下一步

```bash
.venv/bin/python -m finetune_data_lab.cli benchmark verify-graz-positive-reserve \
  ../datasets/benchmarks/graz-patient-positive-reserve-v1
```

该命令本地重建参考、原成员、显示与证据，不联网或调用模型。`benchmark reserve-graz`／`verify-graz-reserve` 管理元数据冻结，`benchmark acquire-graz-reserve` 在新输出目录执行有界采集；具体输入与预算见运行目录和模块契约。

本阶段交付的是新的患者分组**来源阳性储备**、自动采集／验证能力和可执行的访问缺口报告。独立正负临床评估仍未完成，训练仍为 1,000 行。下一优先级是取得任务匹配的阴性原始监督、可靠患者映射及许可；获得后先做有界原件核验，再预登记患者整体划分与模型协议，不靠重复增加阳性或借用来源 normal 字样宣布临床测试集已就绪。
