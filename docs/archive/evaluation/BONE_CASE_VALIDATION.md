# 同病例多模态影像：配对与交付验收

本轮优先改进来源与图像关联质量。新增可选的 PMC `single_case` 采集模式，适用于原文明确属于同一病例的二维影像。其训练输入仍然是图片和问题；临床上下文输入、病理确诊监督及诊断收益没有因这项改进而得到验收。

## 配对规则

- 只接受 JATS `article-type=case-report`、唯一明确的病例章节及明确的单人叙述。病例系列、第二患者、含糊的病例关系自动拒绝。
- 依据正文 `xref` 选择已通过许可与文件检查的 figure；至少两种明确模态，合计 2–8 张图片。当前不拆分一幅图中的多个面板，混合模态的单个 figure 保守拒绝。
- 图注和正文分别保存，正文中的嵌套 figure 不得重复混入病例段落。仅与影像引用关联的段落进入生成证据，其他病史、病理等段落保留为旁路参考。
- 保存每张图片的顺序、模态、字节摘要、来源 figure 及原文定位。原始 JATS XML 保存于运行来源目录，凭据记录其版本 URL 和摘要。
- 保持文档级隔离与 `patient_id=null`；不因来源声称单病例而推断跨文献患者身份。
- 交付使用 schema 2，声明 `pmc_pairing_mode`，逐样本审计绑定 `case_linkage_sha256`。普通图注与病例混装时必须显式记录 `mixed`；缺少病例凭据或图序变化会拒绝。

三篇固定原始资料的离线装配覆盖 XR＋CT、XR＋MRI 和 XR＋CT＋MRI；这只验证实际文件结构，不计入自动发现产率或已接受 SFT 数量。资料与限定语复核见 [病例来源研究](../sources/BONE_CASE_EVIDENCE_RESEARCH.md)。尤其不能将“病理提示某亚型”改写成“确诊该亚型”，也不能忽略模态及解剖范围，把原文不一致合并为统一结论。

## 首次自动运行及修复

`runs/bone-case-pilot-v1` 从自然语言任务开始，由 Codex 规划查询，按 relevance 自动检索最多 12 个候选并采集。实际得到 1 条、2 图的病例记录，生成阶段判定任务不相关，最终 **0/3，partial，sources_exhausted**。2 次调用、49,074 reported tokens。结果保持冻结，未将固定研究资料手工塞入该运行，也未把空结果称为完成。

运行和代码复核暴露出以下问题，已实施修复：

1. 规划把可选疾病同时放进一个查询，且通用影像检索优先命中综述。提示版本 `medical-vqa-5` 要求分别查询可选疾病；病例模式追加 `[sect]` 的病例章节条件，并记录完整 `effective_query`。PMC 没有 PubMed 的 Publication Type 字段，不能用静默退化成全文搜索的字段假装完成类型过滤。[PMC 官方检索字段](https://pmc.ncbi.nlm.nih.gov/about/userguide/#search-field-descriptions-and-tags)
2. 仅写 STIR／T1WI／T1W 等序列名的 MRI 图注在来源预筛中被遗漏，而后续病例装配能识别这些简称。来源模式已补齐对应识别和反例回归。
3. 仅靠可删的病例 ID 前缀不足以保留交付模式。新包增加显式模式与逐样本病例摘要绑定；仍支持历史包只读验证。

来源策略升级至 `public-sources-7`。来源和提示变化要求新建运行，不复用旧策略响应。生成和双路评估的严格接受门槛保持不变。四次额外只读检索对照、官方字段响应及候选标题记录于 `runs/bone-case-search-research-v1/`；这些检索结果只指导实现，不作为人工挑选生产病例的列表。

## 第二轮真实结果与最终修复

`runs/bone-case-pilot-v2` 使用提示 5、来源策略 7，从同一自然语言任务重新开始，未人工固定文章 ID。实际收集 3 个病例记录、10 张图，生成 2 条问答并接受 1 条，目标 3，按 **partial、缺口 2、sources_exhausted** 交付。

接受来源为 `PMC8756681.1`，原文题为 *Intraosseous ganglion cyst mimicking chondrosarcoma on MRI: a case report*。这是一例骨内囊性病变模拟骨肿瘤的影像观察材料，不能把该问答当成病理确诊监督。输入含同一病例的 5 张图，覆盖 XR／CT／MRI；问题比较 XR 病灶与 CT 可见信息，不证明模型需要或已学会综合全部 5 张图。

另一条问答虽有原文支持，却把原文的“右侧”带入答案，而视觉评估找不到可靠左右标记，因此被拒绝。另两条来源（腱鞘巨细胞瘤、兽医猫病例）在生成阶段判为任务不相关，未生成可接受样本。最终 train=1、validation/test=0，只有 1 个接受来源组。包保留 3 条来源和 10 张图用于追溯，训练 JSONL 仅引用接受病例的 5 张图；不能把 10 张都计为训练影像。

本轮 8 次 Codex 调用、213,906 reported tokens，下载 7,818,878 bytes。与首轮合计 **10 次调用、262,980 reported tokens**，两次运行下载合计 11,221,843 bytes；额外来源研究和此前 CT 原始获取分别记录，不包含在该下载合计中。少量结果只反映当前流程开销，不外推稳定单样本生产成本。

兽医病例在来源预筛漏过、后续模型拒绝，促使来源策略升级到 **`public-sources-8`**：下载前识别明确的猫／狗兽医语境，同时保留 CAT scan、人的犬齿、猫抓病和狗咬伤等歧义负例。没有改写原 v2 运行或重新宣称它使用策略 8。随后使用冻结的 v2 HTTP 响应离线重放：猫病例图片请求为 0，接受病例的图像及关联摘要不变，额外模型和网络调用均为 0。因提前排除猫病例而出现的 1 个未缓存候选明确跳过；该重放不等于新的完整联网检索或再次模型评估。

## 交付及框架验收

共享包：[bone-case-pilot-v2](../../../../datasets/bone_tumor/releases/bone-case-pilot-v2/)，清单 SHA256 为 `5668e1451af61bcfc8f6a9c798843e3839170cadf4850516c29abe560cc023e8`。[独立验收回执](../../../../datasets/bone_tumor/releases/bone-case-pilot-v2.validation.json) 绑定该清单、原始 XML 核验、源码规则重放、框架报告和回归日志。原始目录保留兼容符号链接，发布前后全部 24 个文件的 SHA256 一致。

两套真实预处理均通过：TRL `1.16.0`、LLaMA-Factory `0.9.5`，使用本地 MedGemma processor 快照 `91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b`。真实样本保留 5 张图，像素张量形状均为 `[5, 3, 896, 896]`，24 个答案监督 token，提示／图像／padding 的 loss mask 和未截断检查通过。额外明确标识的合成材料检查多图正反顺序、padding 和截断拦截；没有将这些材料当作真实医学样本。

最终完整回归 **610 passed**，见 `runs/bone-case-regression-v3.txt`；依赖锁离线检查通过。旧 5 条 AI 问答包与 100 条来源标签包只读复验通过、清单摘要不变。没有启动训练。独立医学质量、患者独立评估、足量病例覆盖和训练收益仍未完成。

## 可复现入口

```bash
.venv/bin/python -m finetune_data_lab.cli run \
  --config configs/bone-case-pilot.yaml --task-file configs/bone-case-task.txt \
  --target 3 --language Chinese --population human \
  --modality 'radiograph CT MRI' --disease 'bone tumors' \
  --run-dir runs/my-bone-case-pilot
```

配置为最多 12 个候选、3 个病例记录、30 MB 下载、20 次模型调用、500,000 reported tokens、一次重试。token 上限在调用间检查，不承诺单次调用硬截断或订阅美元成本。仅使用已登录 Codex；默认模型标识尚未解析，不宣称不同模型或独立医学验证。`identity-union-v2.json` 排除 142 个 VQA-RAD、FracAtlas 与 CT 参考图像身份；精确像素排除不识别有损重编码或裁剪近重复。

单病例组合是来源证据约束，不是新增医学真值。合格数量不足时保持 partial；工程交付、指定自动质量检查、实际训练预处理及训练收益分开记录。
