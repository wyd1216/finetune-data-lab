# ULS：另立保留数值尾部的单图显示版本

本阶段保持原来的九个来源、中心层、目标点、问题与参考框，只更改显示映射。目的在于准备可复验的显示对照，实际模型可回答性与医学质量需要后续独立验证。

## 方法与必要性

上一轮离线审计确认旧 PNG 转换正确，但固定 `[-500,1500]` 数值范围裁掉了部分尾部。全 VOI 百分位方案也会裁掉稀有目标，不能直接按全局裁剪率选用。本轮采用明确的工程对照：完整原 CT VOI 的最小值、最大值映射到 0–255，固定 `floor((value-min)/(max-min)*255+0.5)`；先确定参数，再统计 mask 区域。

完整 VOI 包含背景、零值和离群值，不把零值当已知 padding。任意非有限值、非有限跨度或常数体积均拒绝，不回退百分位或其他范围。映射只使用原缩放数值，不减 1024，不声称 HU、毫米或临床窗。原生浮点证据继续保存在不可变 NIfTI 中；8bit PNG 仍有舍入和量化损失，宽范围可能使量化更粗。

旧显示完整保留作外部单图对照。新输入仍是一张完整的 `CT[:,:,64].T`，问题和目标点 `[502,502]` 不变，参考仍取同层原 mask 的全部前景及向外量化框。不是双图或邻层配方，不新增患者、检查或独立病例；缺 mask 的第008项继续隔离，不造阴性。

## 验收边界

工程验收要求原件与旧候选、旧评估、v8、共享目录索引及 XR 1,000 条不变；从原件重推全部新像素、窗口、量化误差和任务关联；新 PNG 单独执行实际 v8 排除，并检查两种候选适配器没有来源私有字段。

真实训练预处理必须覆盖全部新候选及尾批，检查整图像素、图像顺序、目标点、框、答案监督边界和截断反例。临时 loader 的 train 文件名不改变 `train_candidate_only`，不代表正式训练资格。

本轮不运行模型推理、不外发新图、不下载数据、不加载模型权重或启动训练、不发布共享版本。已曝光的九个来源只能作为开发回归，不是盲测。新显示的模型效果、独立医学准确性、来源用途资格和训练收益均未验收。

## 实际结果

从冻结原件实际构建 **9接受／1隔离**，状态 `partial`，CLI退出码2表示这项已知数量缺口。新包27文件、463,323 bytes，其中9张清洁显示PNG合计266,345 bytes。原mask副本仅作参考，不是新增标注。来源数、患者／检查未知状态及训练资格不变。

|样本|完整VOI显示范围|新量化步长|目标严格窗外裁剪|
|---|---|---:|---:|
|001|[0,2720]|10.667|0|
|002|[0,2358]|9.247|0|
|003|[0,2414]|9.467|0|
|004|[0,2388]|9.365|0|
|005|[0,2816]|11.043|0|
|006|[−1085,1353]|9.561|0|
|007|[0,2582]|10.125|0|
|009|[0,2606]|10.220|0|
|010|[0,2342]|9.184|0|

步长单位是原生数值／级，非HU。九例完整VOI、中心层与目标区域的严格窗外裁剪均为0，实际重建误差均在各自半步界内；但**全部九例都比旧步长7.843更粗**。PNG仍有端点及内部舍入饱和，零裁剪不代表完整保留每个源灰度值。九条问题、点、原mask、框和答案逐条保持不变，未按原模型输出挑选显示。

实际 build → verify 在硬阻断网络、模型后端构造和子进程条件下通过，禁止操作触发记录为空。独立验收另行手解10份CT／9份mask，检查全部9张新PNG及9张旧对照PNG每个像素、全VOI参数及全部统计、点框答案、单图适配器、v8字节／RGB身份与旧资产保护，通过；没有调用产品解码器或产品重推函数充当数值真值。[执行凭据](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-tail-display-v1/execution-display.json)、[独立原件审计](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-tail-display-v1/independent-audit.json)、[逐例数值摘要](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-tail-display-v1/local-result-summary.json)

TRL和LLaMA-Factory已分别实际通过新包全部9行／9图，按4／4／1三批进行本地MedGemma processor的CPU预处理；各171个完整答案监督tokens，每例19个。整图张量分别为 `[4,3,896,896]`、`[4,3,896,896]`、`[1,3,896,896]`，核对实际新图像素、原点与框、图序、prompt／图像／padding mask、答案边界及无截断。两框架各通过prompt误监督、截断、图序错误、空间翻转、错误点和点不在目标mask六类反例，另含纯合成多图控制；真实输入仍为单图。两个worker的网络／模型后端／子进程阻断记录为空。未加载模型权重或训练。[真实框架报告](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-tail-display-v1/framework-preprocessing/report.json)

processor、解释器、依赖版本和实际加载Python实现摘要保存在框架凭据中；这不是全部原生库ABI审计，也不证明不同框架版本下结果普遍成立。新包manifest为 `6685887ab92ff690a1ff084c30a1aae231225acffbd7baeaeda1ff6ce088d5e8`；原对照manifest仍为 `d9481235c5aa9a3e90e48ea96c414078192871733a3bac3b5afdef3442931511`。

专项测试分别为显示39项／42.02秒、框架51项／7.25秒、CLI路由4项／0.26秒；完整回归 **3,218项通过，149.64秒**。实际框架CLI先执行恰好两个已固定的本地worker，完成后在硬阻断所有子进程时执行 `--verify-saved` 和原命令重入，两路均通过且新worker为0；复核不重新采购模型响应或补写损坏结果。[实际框架与恢复凭据](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-tail-display-v1/execution-frameworks.json)、[完整回归日志](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-tail-display-v1/full-regression.log)

最终独立总验收通过，绑定实际构建、原件复算、两worker的逐批适配器摘要、像素与逐例token凭据、2,784个已加载Python文件摘要，以及原资产和旧实现未变的记录；未重复运行processor或调用模型。[独立总验收](/data/workdir/collection/wyd/LLM/Model_tuning/finetune-data-lab/runs/uls-tail-display-v1/acceptance-independent.json)

本阶段完成后，应以冻结的新图和原任务开展有界视觉开发评估，逐条与旧显示结果比较，完整保留弃答及失败分母。未完成该实测前不采用新显示作生产默认，不称模型改善；若后端确切模型身份无法锁定或确认一致，差异也不能仅归因于显示。新图外发和模型调用需绑定具体负载及预算，原九图的授权和响应不自动转用。

## 本地复现

以下入口只做显示构建和CPU预处理，先设置与旧配方相同的不可变来源参数，并为每次新构建选择不存在的输出目录。build的已知partial退出码为2，其他异常不得忽略。

```bash
uls_source=../datasets/bone_tumor/sources/uls-ct-batch10-originals-v1
uls_inputs=(
  --acquisition "$uls_source"
  --candidates "$uls_source/input-metadata/next-batch-candidates.json"
  --official-split "$uls_source/input-metadata/official-train-test-split.json"
  --benchmark-manifest "$uls_source/input-metadata/identity-union-v8.json"
  --parent-package ../datasets/bone_tumor/candidates/uls-ct-localization-batch10-v1
  --seeded-package ../datasets/bone_tumor/candidates/uls-ct-seeded-localization-v1
)
.venv/bin/python -m finetune_data_lab.cli build-uls-voi-tail-display \
  "${uls_inputs[@]}" --output runs/REPLAY_TAIL/candidates
.venv/bin/python -m finetune_data_lab.cli verify-uls-voi-tail-display \
  runs/REPLAY_TAIL/candidates "${uls_inputs[@]}"
.venv/bin/python -m finetune_data_lab.cli verify-uls-voi-tail-frameworks \
  runs/REPLAY_TAIL/candidates "${uls_inputs[@]}" \
  --processor /data/workdir/collection/wyd/LLM/models/snapshots/medgemma-1.5-4b-it/91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b \
  --trl-python /data/workdir/collection/wyd/LLM/Model_tuning/hf-finetune-lab/.venv/bin/python \
  --llamafactory-python /data/workdir/collection/wyd/LLM/Model_tuning/llm-finetune-lab/.venv/bin/python \
  --batch-size 4 --output runs/REPLAY_TAIL/framework-preprocessing
```

同一完整框架输出重入只复核，不重跑worker；也可在最后一条加入 `--verify-saved` 显式只读复核。损坏或部分结果拒绝自动补写。执行凭据保存在 `runs/uls-tail-display-v1/`，数据未发布到共享目录。
