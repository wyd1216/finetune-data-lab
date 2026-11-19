# 训练框架预处理验收

2026-10-31 已通过 **真实 TRL 与 LLaMA-Factory 的预处理和 batch collator** 验收。使用本机已有 MedGemma 1.5 4B IT processor 快照，不加载模型权重，不启动训练。

这项验收说明交付数据可通过指定版本的训练预处理路径；它不证明医学正确性、训练收益、完整训练配置或其他模型的兼容性。

## 已验证结果

本地结果位于 `runs/framework-validation/report.json`，对应的两路 worker 结果和日志在同目录。报告记录交付包 manifest 摘要、processor 配置摘要、依赖版本和解释器路径。资源摘要同时覆盖实际存在的 `chat_template.jinja/json`、`tokenizer.model`、`spiece.model` 等模板与分词资源，排除模型权重。

| 检查 | TRL | LLaMA-Factory |
|---|---|---|
| 实际框架版本 | 1.16.0 | 0.9.5 |
| Transformers | 5.20.2 | 5.6.0 |
| 真实公开医学样本 | `live-codex-smoke-v3` 的 1 条训练样本 | 同一交付包 |
| 真实图像 tensor | `[1, 3, 896, 896]` | `[1, 3, 896, 896]` |
| 图像相关 token / 答案监督 token | 258 / 7 | 258 / 7 |
| 合成结构测试 | AB、BA、A 共 3 条、5 张图像 | 相同 |
| 多图反序及 padding 检查 | 通过，270 个 padding token 屏蔽 | 通过，270 个 padding token 屏蔽 |
| 强制长度为 8 的截断测试 | 完整序列校验拦截 | 完整序列校验拦截 |

合成图像只是红、蓝色块，答案是颜色名称，专门验证排列及监督边界；不计入医学数据验收。每个框架均对完整 prompt 和 answer token 序列、prompt 屏蔽、图像 token 屏蔽、padding 屏蔽、答案结束标记做检查。

两套框架的低长度设置均能产生被截断的输入，本项目的校验会拒绝它；报告中的截断测试通过表示**成功检测到截断**，不是声称上游库会自动拒绝所有危险截断。

## 使用接口

在项目根目录运行：

```bash
.venv/bin/finetune-data verify-frameworks runs/live-codex-smoke-v3/dataset \
  --processor /data/workdir/collection/wyd/LLM/models/snapshots/medgemma-1.5-4b-it/91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b \
  --output runs/framework-validation \
  --trl-python /data/workdir/collection/wyd/LLM/Model_tuning/hf-finetune-lab/.venv/bin/python \
  --llamafactory-python /data/workdir/collection/wyd/LLM/Model_tuning/llm-finetune-lab/.venv/bin/python
```

这次验收只读使用相邻项目现有解释器，未修改其依赖或仓库。worker 设置 CPU、离线加载、禁写 Python bytecode 和临时缓存。模型路径必须为已经取得的本地 processor 快照。

公共 Python 接口：

```python
from finetune_data_lab.framework_validation import validate_frameworks

report = validate_frameworks(
    package_root, processor_path, output,
    trl_python=trl_python,
    llamafactory_python=llamafactory_python,
    max_samples=4,
    timeout=600,  # 每个 framework worker 的秒数
)
```

默认检查真实训练 split 的前 4 条样本，并总是额外检查 3 条合成结构材料。默认检查数不是全量验收。输出目录必须位于不可变交付包外；通过时退出码为 0，任一路失败或依赖缺失时为 2，报告 `partial`。旧成功结果不会掩盖本次启动失败或超时。

## 独立可选环境

`validation/trl.lock.txt` 和 `validation/llamafactory.lock.txt` 固定本次实际使用环境中所有已安装包的版本；PyTorch 三个包使用原锁文件中的官方 wheel URL 和 SHA256。它们面向 **Python 3.11.15、Linux x86_64**，与核心流水线依赖隔离。版本列表包含已有环境的附加包，不代表最小安装集合；当前验收复用了原环境，未额外声称从空环境重建通过。

需要独立复现时：

```bash
uv venv --python 3.11.15 runs/validation-envs/trl
uv pip sync --python runs/validation-envs/trl/bin/python validation/trl.lock.txt
uv venv --python 3.11.15 runs/validation-envs/llamafactory
uv pip sync --python runs/validation-envs/llamafactory/bin/python validation/llamafactory.lock.txt
```

随后将 `--trl-python` 和 `--llamafactory-python` 指向这两个环境。锁文件保留已有 CUDA wheel 以复现确切版本，下载体积较大；预处理运行仍在 CPU 上进行。核心流水线不要求安装这两个可选环境。

## 实际执行路径及边界

- TRL：实际 `datasets.load_dataset` 读取交付 JSONL 并解码图像，`trl.trainer.sft_trainer.DataCollatorForVisionLanguageModeling` 使用 `completion_only_loss=True` 生成 batch。这也是已安装 SFTTrainer 的视觉 prompt/completion collator；未实例化模型或 Trainer。
- LLaMA-Factory：公开导出的 `get_dataset` 读取 `dataset_info.json`，执行 ShareGPT 对齐和 `SupervisedDatasetProcessor`，再由 `SFTDataCollatorWith4DAttentionMask` 构造 batch。使用 `gemma3` 模板、`train_on_prompt=False`、不打包。
- processor：两个 worker 都读取同一快照，关闭 pan-and-scan，保证每张输入图像对应一个 image tensor；沿用各框架既有图像缩放路径。没有声称两套框架像素值逐位相同。
- 正常 TRL 检查关闭截断；LLaMA-Factory 使用 131072 的上限，仍由完整 token 比较拒绝任何实际截断。训练时应对实际样本长度和所选训练 cutoff 再做检查，不能将此处配置当成训练建议。
- 仅证明当前单轮图文 QA 导出、指定 processor 和依赖版本的预处理兼容性。未进行前向传播、loss 数值验证、优化器更新或训练收益测量。

## 有界分批全量验收

可选 `--max-samples 1000 --batch-size 64 --timeout 1800` 将全部所选真实样本按原序分批，保留单一全量整图 profile。报告逐批范围、适配器摘要、实际张量形状及全量计数；漏尾、重复、错序、profile 变化或任一批失败均不通过。默认不传 batch-size 保持单批兼容。实际 1,000 条 schema 7 已通过 TRL 与 LLaMA-Factory 各 16 批检查，见[本轮实践](../recipes/BONE_SOURCE_DETECTION_SCALE1000.md)。Factory 目前重复预处理累计前缀，代价约 O(N²/B)，尚不是最优吞吐实现。
