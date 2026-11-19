# 新版逐项评估的来源相对回归

本轮为 `image-claims-1` 增加直接调用生产 `ClaimJudgment` 的质量回归。旧 VQA-RAD／FracAtlas 测的是单图 `Judgment` 路径，不能作为新版逐项评估已通过的依据。

## 测什么，以及不测什么

`caption-claim-regression-1` 从原始 JATS 图注确定性提取支持句，使用有限的显示动词否定构造明确与该句冲突的候选。模型不生成参考真值；准备后再次从原 XML、图片、图注范围和规则完整重建候选及参考标签。否定保留同一对象和图像，不随意替换侧别或图片，不把来源未提及解释成阴性。含条件、情态、关系从句、不确定性或已列明诊断词的句子被保守跳过。

每个候选保留完整 XR＋CT/MRI 问答、全部陈述及原图索引，只改变一个目标陈述。文本评估、视觉评估直接复用生产提示词、结构和同一输入构造函数。视觉评估没有图注、证据引文、来源诊断或预期标签。

主指标只计目标 `ClaimVerdict.evidence_supported` 的来源相对误接受／误拒绝，不能以整个问答的其他门槛失败代替目标错误检出。视觉判断作为模型输出留档；没有独立视觉参考时，其准确率和临床准确率均为 `not_measured`、参考分母 0。模型失败或预算耗尽属于缺测，不能计作正确拒绝。重复正控制可复用缓存，陈述数不等于独立病例数。

这是英文原文开发回归，不是盲测集。原图注可能有错；复合原句也不能证明其每个子事实均被正确判断。尚未测中文自由生成答案、视觉答案锚定偏差、病理亚型诊断或训练收益。更广的外部参考研究见 [来源研究](../sources/BONE_CLAIM_REFERENCE_RESEARCH.md)。

## 来源与自动筛选

使用先前自动采集、此次通过当前连接器规则离线重放的 PMC11022668 和 PMC12893187：两篇、六张原图。原 JATS、版本元数据、许可与原文件摘要保留在 `runs/bone-claims-reference-v1`，没有新下载或模型生成参考。

PMC11022668 的 CT 图注包含 osteosarcoma 诊断，且没有满足本版句法的 XR＋CT 可用组合，自动跳过。PMC12893187 的 XR 与 CT 图注各提供一条合格原句，形成 2 组正／反候选，共 4 次目标陈述测量、3 个不同完整候选答案、1 个来源病例组、2 张实际评估图。完整原材料仍保留，且两篇全部纳入生产排除范围。

两例原图的阶段均为 unknown；默认阶段策略允许未知并如实记录，严格术前策略不接受这些图。没有证明同日、同次检查或已建立病灶级对应。

## 文献级评估隔离

图片摘要只能排除已知图及当前连接组。新增可选清单扩展：

```json
{
  "purpose": "evaluation_only",
  "source_documents_version": "source-documents-1",
  "source_documents": [{"source": "pmc", "source_id": "PMC12893187"}],
  "images": []
}
```

生产流程按规范 PMCID 命中后排除整个来源连接组，包括同文献未列在图片摘要中的其他图。跨连接器依赖明确的全局文献键，不把来源局部 ID 当患者或文献身份。未知版本、非法 ID 与歧义字段拒绝；合并清单保留文献来源摘要。旧图像清单仍保持原行为。清单全文已进入运行指纹，修改清单必须使用新运行，不能混用旧缓存。

## 命令与预算

本地输入 JSON 为 `[{"record": <EvidenceRecord>, "xml_path": "..."}]`；相对图片／原图／XML 路径以该 JSON 所在目录解析。准备不进行联网或推理，输出必须是新的空目录。

```bash
.venv/bin/python -m finetune_data_lab.cli benchmark prepare-claims \
  --inputs runs/my-reference-inputs.json --task runs/my-reference-task.json \
  --output runs/my-claims-prepared
.venv/bin/python -m finetune_data_lab.cli benchmark verify-claims runs/my-claims-prepared
.venv/bin/python -m finetune_data_lab.cli benchmark evaluate-claims runs/my-claims-prepared \
  --config configs/bone-claims-benchmark.yaml --run-dir runs/my-claims-evaluation --max-cases 4
```

重复最后一条命令会核验输入、规则、角色、模型标识及记录，然后复用已完成判断与持久缓存。配置上限为 10 次 Codex 调用、300,000 reported tokens，使用现有登录，不添加 API 密钥。token 上限在调用间检查，不是单次调用硬上限或美元费用保证。

合成回归覆盖原文与标签重放、重算摘要后篡改标签、缺图／换原图血缘、模型输入隔离、预算缺测与断点恢复。它们只验证工程行为，真实指标另见验收记录。

## 实际验收与共享状态

真实运行 `runs/bone-claims-benchmark-evaluation-v1` 完成全部 4 个候选的文本与视觉判断。目标陈述的来源相对误接受 **0/2**、误拒绝 **0/2**，无缺测；仅 1 个来源病例组、2 条不同参考陈述。此处的分母不能扩大为病例数，也不能外推到诊断准确率。

视觉评估拒绝了原图注支持的 XR 肯定陈述，理由是其结构与皮质细节超过该图足够明确显示的范围；CT 肯定陈述得到视觉支持。没有独立视觉真值可裁决这次分歧，不能把 XR 拒绝直接计作视觉误拒绝，也不能把原图注标为错误。该结果支持保留两路检查的语义分离。

共 **6 次 Codex 调用、146,156 reported tokens、2 次缓存命中**；默认模型标识未解析，不能称为不同模型验证。已完成运行恢复时 **0 新调用**，参考文件、判断记录和用量账本摘要不变。完整回归 **874 passed**；切换新隔离清单后的 CLI／清单定向回归 **70 passed**。未训练，也没有新增 SFT 样本。

原始参考包核对了 8 个共享生产发布包、全量 BTXRD 和 IU 历史版本：10,390 次字节身份、10,388 次像素身份核验，没有候选文献或精确图像命中。2 个既知不支持格式的 BTXRD 文件仅核对字节。该检查不覆盖外部模型预训练、未共享实验、裁剪／重压缩近重复或未识别患者关联；这些已参与设计的文献仍属于开发参考。

已发布到共享评估目录，旧 run 路径保留相对链接；所有文件发布前后摘要一致：

- [原始参考及重叠审计](../../../../datasets/benchmarks/pmc-claims-source-v1/)：28 文件、4,760,059 bytes。
- [可重建的回归材料](../../../../datasets/benchmarks/pmc-claims-regression-v1/)：18 文件、1,193,263 bytes。
- [验收回执](../../../../datasets/benchmarks/pmc-claims-regression-v1.validation.json)：绑定原始清单、参考准备、实际判断、模型用量、恢复和测试结果。
- [新生产排除清单](../../../../datasets/benchmarks/identity-union-v3.json)：148 个图像身份及 2 篇整文献身份。骨任务配置和来源标签 CLI 的默认值已切换至此清单；旧运行须用其保存的原配置恢复。

原始材料与旧训练交付没有被重标；来源回归完成、工程隔离通过，与独立医学质量通过是不同状态。下一步应优先扩大有原始征象参考的错误检出覆盖，并测量答案盲视觉对照，再决定生产扩量。
