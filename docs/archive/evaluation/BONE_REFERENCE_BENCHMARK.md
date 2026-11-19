# 外部骨骼影像来源参考回归

本基准检查来源标签相对的评估表现：模型能否接受正确的成像区域／投照方向答案，拒绝明确冲突的答案。它不验证原发骨肿瘤良恶性诊断，也不把原始数据集标签视为绝对医学真值。

## 来源与固定材料

原始来源为 [FracAtlas Figshare v7](https://doi.org/10.6084/m9.figshare.22363012.v7)，固定文件 `65518038`，记录许可 CC BY 4.0。使用原始 CSV 的 `hand/leg` 和 `frontal/lateral/oblique` 字段，排除混合影像、多次检查拼图、非唯一标签以及 `hip/shoulder`。hand 映射上肢，leg 映射下肢；不将 frontal 推断为 AP 或 PA。

固定选择 24 张原图，23 张严格解码通过，1 张原始 JPEG 截断被隔离且未替换。全部原始图、CSV 行、ZIP 成员 CRC、HTTP Range 回执和图像摘要保留。只下载固定成员，未核验整个 338 MB ZIP 的 MD5；不能把子集完整性检查描述为全归档验证。来源描述、CSV 和 ZIP 文件数不一致及重名歧义详见 [调研记录](../sources/BONE_TUMOR_REFERENCE_RESEARCH.md)。

可用 23 张图每张两个问题，形成 46 个参考问题及 92 个正反案例。正例答案直接映射原始标签；反例为该分类中确定互斥的替代项，不使用任意换图负例，也不由待评模型生成参考真值。中文问题与来源标签训练配方固定绑定，映射版本为 `fracatlas-hand-leg-projection-1`。

按规范化像素和固定种子分组，4 张 calibration、19 张 holdout；同图两个任务继承同一划分。没有可靠患者标识，不能声称患者级独立。全部材料仅供评估。

## 本地准备与有界评估

```bash
uv run --locked finetune-data benchmark prepare-fracatlas \
  --raw-dir runs/bone-reference-discovery-v1 \
  --output runs/benchmarks/fracatlas-source-v1

uv run --locked finetune-data benchmark evaluate \
  runs/benchmarks/fracatlas-source-v1 \
  --config configs/bone-reference-benchmark.yaml \
  --run-dir runs/my-bone-reference-evaluation-v2 \
  --max-cases 12 --split holdout
```

准备接口只接受本地已固定的原始获取材料，不伪装成任意数据集下载器。每次评估前，验证器从冻结的原始 CSV、图片、获取记录和映射重新推导参考与案例，避免只重写 manifest 即可替换标签。临时测试材料无法冒充真实来源验收。

比较 `candidate_visible`（看到候选答案的视觉评估）与 `answer_then_compare`（先独立回答，再与候选比较）。参考标签及正反属性不进入提示词。每次请求绑定任务、映射、来源摘要、提示及模型身份。默认 Codex 登录调用；本次专用配置上限 32 次进程调用、700,000 reported tokens、单次 240 秒、一次重试。token 上限在调用间检查，不能保证运行中的单次调用硬截断。

报告分别保留各方法的错误接受、错误拒绝、错误类型、调用和时延，以及两种方法均完成的共同案例指标。失败和缺失响应不计为正确拒绝。少量案例只作为回归信号，不外推为临床准确率，不据此直接重标训练数据。

## 首轮真实结果与发现的问题

2026-11-01，`runs/bone-reference-evaluation-v1/report.json` 完成 12 个案例（6 个参考问题的正确／错误答案对）、24 个判定；成像区域和投照方向各 3 个参考问题。使用已登录 Codex CLI 0.166.0，具体默认模型未解析，因此不声称不同模型验证。

| 方法 | 错误答案被接受 | 正确答案被拒绝 |
|---|---:|---:|
| 看到候选的视觉评估 | 0/6 | 0/6 |
| 先独立回答再比较，原接口 | 0/6 | 2/6 |

实际 30 次调用、671,665 reported tokens，6 次缓存命中，本次执行约 366 秒。标签训练包的 0 模型调用与这里的独立评估开销分别统计。

两次误拒绝均发生在投照问题：独立视觉阶段回答“正位”且可回答，文本比较阶段也确认答案一致，却因未提供图像而将视觉／证据布尔项置为 false。原接口要求不接收图片的比较器输出 `Judgment` 视觉字段，污染了方法比较。这是已确认的工程接口问题，不能据此认定原始标签错误或独立回答方法较差。

原运行结果保持不变。后续修复将文本比较结果与视觉可答性分开，改变评估指纹并使用新运行目录；参考数据和错误标签定义保持冻结。本轮已查看的 holdout 案例之后只能称为协议回归材料，不能把修复后的重复结果视为新的盲测。

## 接口修复与真实回归

已实现 `evaluation_version=visual-answer-text-comparison-2`。`TextComparison` 仅包含答案一致性、任务相关性、问题质量和理由。接受条件由实际看图阶段的 `answerable`、文本一致性、任务相关性及质量至少 4/5 共同决定；比较阶段不接收图片，也不输出声称再次核验了影像的字段。提示词、schema 和聚合规则进入指纹，旧运行拒绝混用。

`runs/bone-reference-protocol-v2-smoke/report.json` 实际复测固定的 2 个参考问题／4 个正反案例，包括先前受接口问题影响的一条投照问题。两种方法分别完成 4 次判定，错误接受 0/2、错误拒绝 0/2。10 次 Codex 调用、224,455 reported tokens、2 次缓存命中，约 89 秒。这个样本量只支持协议修复回归通过，不足以证明方法优劣或泛化能力。

两轮共 40 次调用、896,120 reported tokens；不折算订阅美元成本。原始标签训练构建仍为 0 次模型调用。当前继续保留原有生产视觉门槛，没有依据这次小回归增加每条生产样本的推理次数。

## 防止训练泄漏

新增基准后，生产构建应同时排除现有全部评估清单：

```bash
uv run --locked finetune-data benchmark merge-identities \
  ../datasets/benchmarks/vqarad/identity_manifest.json \
  ../datasets/benchmarks/fracatlas-source-v1/identity_manifest.json \
  --output ../datasets/benchmarks/identity-union-v1.json

uv run --locked finetune-data build-labels \
  --index ../datasets/bone_tumor/curated/btxrd-quality-v1 \
  --run-dir runs/my-bone-labels-union --target 100 \
  --benchmark-manifest ../datasets/benchmarks/identity-union-v1.json
```

合并保留父文件摘要和语义摘要，拒绝字节身份与像素身份冲突，保持编码不同但像素相同的条目。不可解码图像的字节身份单独列出，现有 `images` 排除接口仅消费具有两类有效摘要的条目；隔离的损坏图不得进入训练。该精确身份检查不覆盖裁剪、有损重压缩等感知近重复。

发布前，所有 24 张原始参考图字节和 23 张可解码像素与 BTXRD 全来源比较，未发现匹配；BTXRD 的两个不支持格式原件保留字节检查，未捏造其像素摘要。无精确匹配不等同于证明不同患者。
