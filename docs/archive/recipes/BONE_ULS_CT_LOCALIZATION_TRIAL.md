# ULS23：CT病灶像素定位配方与真实训练预处理

2026-11-04。已从固定原始CT／三维病灶mask构建 **1条开发评估样例**，TRL与LLaMA-Factory均实际预处理通过，完整 **2,768项回归通过**。输入是清洁CT图及统一问题，监督是来源mask派生的像素框；新增生产训练行0，已有1,000条XR训练包不变。

## 任务与验收边界

本次独立契约为`uls-source-lesion-voi-localization-trial-1`，框架验收为`uls-voi-evaluation-framework-preprocessing-1`。它使用已经核验且已用于开发的`bone_00002_lesion_01`，不将其重新称为盲测病例。整个`bone_00002`前缀继续预留开发；原官方train身份和本地`development_evaluation_only`用途分别保留，可靠患者／检查数仍未知。

源文件`xyzt_units=0`保持原样。新任务仅使用体素／二维像素索引，不需要毫米单位，因此可以验证定位工程；旧毫米几何与生产门禁仍隔离。未推导病灶毫米尺寸、体积、HU、良恶性、原发起源、临床阴性或XR＋CT/MRI同病例关系。原始病灶标签、确定性几何派生和工程验收结论分开保存。

## 流程、动机与实际结果

| 步骤 | 动机及验收标准 | 实际结果 |
| --- | --- | --- |
| 固定父资产与实现 | 避免根据结果换图、换窗或改开发身份。 | 父manifest、原CT／mask SHA和全部原件清单绑定；执行前冻结阶段计划、代码快照及源文件状态。 |
| 最小NIfTI读取 | 确认源数组与坐标，而非按文件名推配。 | 有界gzip／scalar NIfTI-1读取；原单例第四轴、缩放、qform／sform和未知单位保留，CT／mask原生网格一致。只支持本配方明确范围，不是通用影像连接器。 |
| 确定性选层 | 避免挑多张相邻层凑数量，或选择结果更好的层。 | 完整mask沿第3空间轴统计面积，最大值取最小k；固定选中零起点k=58，面积394像素，仅生成1条。 |
| 显示与mask同步 | 防止轴交换、翻转或缩放造成错框。 | CT／mask均`[:, :, k].T`，列=i、行=j；256×256，无裁剪、翻转、插值或叠加。这个排列不赋予临床左右识别结论。 |
| 来源框推导 | 保留全部原前景，不把连通分量编成新病灶。 | 取所有前景的外缘max+1，像素框`[112,119,128,149]`；0–1000向外整数化为`[437,464,500,583]`。 |
| 参考与输入隔离 | 来源标签不能泄漏进问题或图像。 | 原mask、k、身份、原生affine和显示收据留旁路；中性PNG及统一问题进入prompt，框仅作为assistant监督目标。 |
| 独立逐值复核 | 防止调用同一个派生函数自证。 | 从原NIfTI独立重算选层、显示、mask与框，并核对正式适配器及原件不变，结果随阶段验收保存。 |
| 真实框架预处理 | JSON／Pillow加载不能代替训练接口。 | 实际loader／processor／collator、图像标记、整图像素、坐标、完整答案与监督边界通过；未加载模型权重或启动训练。 |

显示使用固定数值区间`[-500,1500]`，映射为`floor(clip((value+500)/2000,0,1)*255+0.5)`。它不是HU校准。选中层源数值范围`-8477…1273`，全图64.6393%低于区间，目标mask内全部数值处于区间；这些数值只作审计，不据此重新择层、调窗或解释异常低值的临床含义。

样例是依据mask选择的预定位VOI横断面，不证明全扫描盲检、可见病灶完整性、目标视觉唯一性或模型医学准确率。来源专家mask可以提供参考监督，本轮没有新增人工标注或模型自评分。

## 两框架的实际结果

| 框架环境 | 原样例／图像 | 实际批次及像素张量 | 答案监督tokens |
| --- | --- | --- | --- |
| TRL 1.16.0／Transformers 5.20.2 | 1／1 | 1批，`[1,3,896,896]` | 19 |
| LLaMA-Factory 0.9.5／Transformers 5.6.0 | 1／1 | 1批，`[1,3,896,896]` | 19 |

两者均使用已验收的`medgemma-whole-image-localization-1`整图profile，关闭额外裁剪和pan-and-scan。独立重建缩放像素、坐标外包关系，检查prompt／图像／padding不参与答案监督且答案未截断。合成多图顺序控制及错误监督、截断、图像顺序错误、空间翻转四类反例均通过；合成控制不是新增医疗样本或真实多图联合诊断。

正式包只提供`trl/eval.jsonl`和`llamafactory/eval.jsonl`。框架在临时scratch内以train文件名加载后清理，未把开发数据变成训练发布。框架解释器保留虚拟环境路径，代码、父资产、全部样例文件与processor资源在parent／worker前后复核。

新增48项配方测试和75项框架适配测试，覆盖非方形轴序、并列选层、单像素边界、未知单位、空／非法mask、截断输入、错配网格、篡改图像／答案／适配器及写入别名；完整回归 **2,768项通过**。

## 可复用入口与交付

```bash
.venv/bin/python -m finetune_data_lab.cli build-uls-voi-trial \
  --source ../datasets/benchmarks/uls-bone-voi-original-probe-v1 \
  --output runs/NEW_ULS_TRIAL/trial

.venv/bin/python -m finetune_data_lab.cli verify-uls-voi-trial \
  runs/NEW_ULS_TRIAL/trial \
  --source ../datasets/benchmarks/uls-bone-voi-original-probe-v1

.venv/bin/python -m finetune_data_lab.cli verify-uls-voi-frameworks \
  runs/NEW_ULS_TRIAL/trial \
  --source ../datasets/benchmarks/uls-bone-voi-original-probe-v1 \
  --processor /data/workdir/collection/wyd/LLM/models/snapshots/medgemma-1.5-4b-it/91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b \
  --output runs/NEW_ULS_TRIAL/framework-preprocessing \
  --trl-python /data/workdir/collection/wyd/LLM/Model_tuning/hf-finetune-lab/.venv/bin/python \
  --llamafactory-python /data/workdir/collection/wyd/LLM/Model_tuning/llm-finetune-lab/.venv/bin/python
```

所有输出要求新目录；验证重算源数据、选择、PNG、框和适配器，额外文件、篡改或实现不符均拒绝。旧来源与历史任务语义保持不变。

- [共享CT病灶定位开发包](../../../../datasets/benchmarks/uls-ct-lesion-localization-trial-v1/)与[原始配对](../../../../datasets/benchmarks/uls-bone-voi-original-probe-v1/)。
- [阶段验收](../../../runs/uls-voi-localization-trial-v1/acceptance.json)、[独立复核](../../../runs/uls-voi-localization-trial-v1/independent-audit.json)、[真实框架结果](../../../runs/uls-voi-localization-trial-v1/framework-preprocessing/report.json)。
- [下一批元数据候选](../../../runs/uls-voi-localization-trial-v1/next-batch-candidates.json)：排除开发前缀和原官方test，每个不同来源前缀最多一个候选；候选不是已取得或已验收样本，不能称独立患者。

实际可见目录有566个完整成员记录；排除72个官方test、4个可见开发前缀成员及29个缺当前标签者后，剩 **461个元数据配对／128个来源前缀**。按前缀字典序、数字病灶后缀及原ID排序，已固定10个不同前缀。原目录前缀仍有18,589字节未取得，故只称“最小可见候选”；不把部分目录当来源全集。预选CT压缩payload元数据合计140,376,204字节，未包含后续标签、请求头探针或重试，也不是本轮发生的下载量或已批准采集预算。

本轮新增来源HTTP／下载、数据生成／评估模型调用、人工标注和训练均为0。新增开发图与mask身份另建v8清单供后续构建显式使用；原NIfTI身份仍由父manifest绑定。当前通用PNG过滤不执行来源前缀／患者预留，也不能直接解码NIfTI，不能据图像摘要隔离声称全局患者独立。

[v8身份清单](../../../../datasets/benchmarks/identity-union-v8.json)实际为189个显示身份／768个原字节身份／2篇文献身份，原v7全部身份保留。清洁图与mask使用不同来源组，分别经实际生产排除函数拦截，合成控制保留。目录39项增至41项，旧39项完整保留。共享发布首次因提前只读化staging根目录导致rename权限错误，发生在任何新共享输出提交前；失败回执保留，发布脚本改为rename后只读化，再次发布及公共复验通过，未修改产品配方、原件或历史资产。

下一批应以这条已通过接口验收的链路为基础，先冻结新来源组与有界采集预算，再取得新CT／原mask并逐件重验。生产配方需要执行开发前缀排除、适用用途条件和对应质量门禁；不会将本开发样例改标为训练行，或将千条XR与新增CT开发样例相加当作临床诊断主集。
