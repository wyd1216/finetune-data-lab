# PMC 有界分页采集

`sources.pmc_collection_mode: paged` 是可选的 PMC 专用采集路径。默认 `legacy` 保留历史行为及配置序列化；分页模式当前不与其他连接器混用，也不改变已有来源许可、病例、模态和图像检查。

## 执行顺序与恢复

输入任务经过规划产生查询，按 `pmc_batch_candidates` 分批检索并保留每个查询的游标、已观察总量、返回页及已考虑 PMCID。各批共享 `max_candidates`、`max_records`、`max_download_bytes` 和 `pmc_max_batches`，不能每批重置额度。候选在处理前先预约，原始图像及 XML 按摘要保存；网络缓存命中不重复计下载量。下载失败或不支持的来源分别记录。

本版先完成有界批次采集，再对全体来源统一规范化、排除评估材料、分组、队列准入和生成。它不是根据每轮问答合格率不断补采的自适应循环，也不会在生成后重新划分已有来源。

运行锁覆盖整个构建；`discover` 命令也持有同一目录锁。`sources/pmc_collection_state.json` 保存请求和状态摘要，`sources/collection_receipt.json` 是汇总回执。恢复要求原任务、查询、配置、预算和实现指纹一致，原图／XML、完成记录、问题清单及下载账本均须复验。`collected.json` 存在时仍须通过终态采集复验，不能绕过或伪造回执。终态复用不产生新的 HTTP 请求。

交付回执不包含本地路径，保留采集时的来源 ID、按序原图摘要、病例关系摘要及 XML 摘要。筛后交付来源允许是原采集集合的子集，但身份必须匹配，原始采集数必须与报告一致。便携校验验证来源绑定和回执自洽，不独立认证网络服务器或医学真实性。

## 停止原因

| 原因 | 含义 |
| --- | --- |
| `candidate_limit_reached` | 已考虑候选达到配置上限 |
| `record_limit_reached` | 收集记录达到上限 |
| `download_limit_reached` | 累计下载达到上限或下一个对象无法在预算内取得 |
| `batch_limit_reached` | 达到批次上限 |
| `collection_errors` | 查询或来源读取失败，不能声称结果完整 |
| `query_results_exhausted` | 本次查询所观察的结果已遍历，无尚未披露的读取失败 |

生成还可提前因 `target_reached` 或 `model_limit_reached` 终止；此时采集回执保留采集自身的停止原因。固定父包质量重建用 `fixed_source_pool_exhausted`，普通一次性收集池用 `collected_source_pool_exhausted`。上述均不代表公开医学资料已经耗尽；观察总命中不能相加为独立可用病例数。

## 有界骨病例配置

```bash
.venv/bin/python -m finetune_data_lab.cli run \
  --task-file configs/bone-case-task.txt \
  --config configs/bone-case-paged.yaml \
  --target 3 --language Chinese --modality 'radiograph CT MRI' \
  --disease 'bone tumors' --population human \
  --run-dir runs/my-bone-case-paged
```

同一目录恢复时加 `--resume`；修改规则、预算或任务应使用新目录。该示例最多考虑 40 个候选、保留 6 个来源、下载 60,000,000 字节、执行 8 批，每批最多 10 个新候选；推理共用 24 次调用、700,000 reported tokens 上限。token 上限在调用间检查，不是硬美元费用或单次调用 token 上限。

原始模型响应和缓存留在项目 `runs/`。包中只有实际合格样本进入训练 JSONL；空训练集不会执行或冒充框架预处理验收。真实结果另见 [本轮质量验收](../evaluation/BONE_COHORT_VALIDATION.md)。
