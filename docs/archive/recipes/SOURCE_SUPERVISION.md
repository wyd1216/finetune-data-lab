# 骨肿瘤来源标签监督

2026-11-01，新增不调用模型的 `build-labels` 路径：读取版本化 BTXRD 质量索引，重新核验原始资料和全来源质量判断，从已有标签确定性构建中文 SFT。原始标签、派生训练目标、AI 生成及模型判断分别保存。项目仍可按原路径生成开放问答。

## 已支持的三个配方

| 配方 | 原始字段 | 目标与边界 |
|---|---|---|
| `body_region` | upper limb / lower limb / pelvis | 上肢／下肢／骨盆；是主要成像区域，不自动解释为病灶位置 |
| `projection` | frontal / lateral / oblique | 正位／侧位／斜位；不推断 AP 与 PA |
| `tumor_class` | tumor / benign / malignant | 无肿瘤对照／良性／恶性；仅复用来源分类，不声称逐例病理确诊 |

配方版本 `btxrd-source-recipes-1`，模板、字段和目标映射进入配方摘要。标签不明确的配方跳过，保持原值。正常类细粒度解剖字段全部为零，因此没有生成“图中不含某骨骼”的负例；未将细粒度字段解释为完整视野标注。

读取器核验原始文件清单、XLSX、全量来源标注、质量索引及实际图片，重新执行来源质量规则。基准排除先覆盖全来源，而非只比较最终选中样本。采用按任务、目标类别和来源类别轮换的确定性抽样，每张像素不同的图片最多分配一个任务。BTXRD 没有可靠患者标识，全部来源保持一个组，仅输出 train。

## 真实构建结果

运行目录 `runs/bone-tumor-labels-target100-v1/`；共享交付为 `../datasets/bone_tumor/releases/bone-tumor-source-labels-v1/`，配套 `.validation.json` 记录构建后的验收。原运行数据路径保留兼容链接，逐文件 SHA256 在移动前后保持一致。

| 项目 | 实测 |
|---|---:|
| 质量索引候选 | 3,638 张 |
| 目标／交付 | 100／100 条 |
| 不同图像／来源组 | 100／1 |
| 成像区域 | 34：下肢 12，上肢 11，骨盆 11 |
| 投照方向 | 33：三类各 11 |
| 来源三分类 | 33：三类各 11 |
| train／validation／test | 100／0／0 |
| 标签构建模型调用／报告 tokens | 0／0 |

此处均衡是验证配方覆盖的采样选择，不代表疾病患病率。现有 100 个不同图像也不能视作 100 个独立患者；不应与历史问答包的条数相加宣称新的独立样本量。

数据包 schema 3，manifest SHA256 为 `27312707c797a074fb490ac4694f5261cbb8b8fb674ba87cb2238592c82e5ffc`。父质量索引 manifest SHA256 为 `438e8aab44365f8cb564a1bf62793d6c7248525487595699ce568dbda92f85b0`。

## 训练预处理验收

`runs/bone-tumor-labels-validation-v1/frameworks/report.json` 绑定上述数据包摘要。全部 100 条通过真实 TRL 1.16.0 和 LLaMA-Factory 0.9.5 的 processor／collator；使用本机 MedGemma 1.5 4B IT processor 快照 `91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b`。

两路均检查到 100 张图片、411 个答案监督 token、25,800 个图像 token，图像 tensor 为 `[100, 3, 896, 896]`。prompt／图像／padding 屏蔽、完整答案边界均通过；附加合成多图反序材料及长度 8 的截断拦截通过。未加载模型权重，未训练。依赖和方法见 [框架验收](../evaluation/FRAMEWORK_VALIDATION.md)。

冻结数据包的 `framework_preprocessing=not_run` 是构建时状态；后续验收以单独报告及绑定 manifest 的发布回执为准，不修改旧包。

## 复现与边界

```bash
uv run --locked finetune-data build-labels \
  --index ../datasets/bone_tumor/curated/btxrd-quality-v1 \
  --run-dir runs/my-source-labels --target 100 \
  --benchmark-manifest ../datasets/benchmarks/vqarad/identity_manifest.json
```

可重复 `--recipe` 只选择部分配方；原参数加 `--resume` 会校验并复用完成结果。改变质量索引、任务配方、种子、数量或基准清单须创建新运行，不能混用旧结果。需要同时排除所有已配置外部基准，上例仅展示 VQA-RAD。

上例保留首次构建的参数。后续 CLI 默认与 `configs/bone-tumor-pilot.yaml` 已改用 `../datasets/benchmarks/identity-union-v1.json`，同时覆盖 VQA-RAD 与 FracAtlas；复现旧运行必须显式指定原清单。

实际样本的独立视觉模型评估、独立医学验证和训练收益仍未完成。外部 FracAtlas 材料用于成像区域／投照方向的小规模回归，不能证明本包每条标签正确或证明良恶性诊断能力；来源与缺口见 [外部参考调研](../sources/BONE_TUMOR_REFERENCE_RESEARCH.md)。后续扩量应以任务覆盖与独立评估结果为依据，避免仅增加同质分类样本。

本轮构建时配置 VQA-RAD 身份清单；发布前另将 FracAtlas 的全部 24 张原始图字节、23 张可解码像素与 BTXRD 全来源 3,746 个字节身份／3,744 个像素身份比较，无匹配。两张 BTXRD 不支持格式已隔离，没有捏造像素摘要。该检查未覆盖裁剪或有损重编码近重复，也不证明患者绝对独立。

最终代码回归 **486 passed**，完整日志为 `runs/bone-tumor-labels-validation-v1/regression.txt`。新增检查覆盖质量索引／原始证据绑定、标签派生、审计篡改、全来源基准排除、恢复、不可变源路径保护、外部参考映射与文本比较契约。该测试结果与上述真实框架、真实模型运行分开记录。
