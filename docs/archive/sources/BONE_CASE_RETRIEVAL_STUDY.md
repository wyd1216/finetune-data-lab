# 骨肿瘤病例检索对照：标题锚定与结构化主题

日期：2026-11-01。结论：**优先将任务疾病表达为可替换的结构化检索主题，再按病种分配标题锚定的病例检索名额；病例章节为主分支，病例标题摘要为备用。** 这能改善候选排序与任务聚焦，但不能替代当前病例、患者、模态、许可和图像证据检查。

## 实际八次对照

每次使用官方 PMC ESearch，`sort=relevance`、`retmax=25`；只查看返回标题与少量官方版本元数据，不下载全文、图片或调用模型。疾病来自任务的 osteoblastoma、chondroblastoma、giant cell tumor、osteosarcoma，查询中没有文章 ID。

| 查询 | 全部匹配数 | 已核验三篇病例在前 25 的位置 |
|---|---:|---|
| 当前四条全文查询的 OR 池＋病例章节 | 14,657 | 均未出现 |
| 结构化病种 OR、全文字段＋病例章节 | 1,939 | 均未出现 |
| 相同病种 OR、标题字段＋病例章节 | 423 | PMC8493501 第 10 |
| 标题病种＋病例标题摘要 | 326 | 均未出现 |
| osteoblastoma 标题＋病例章节 | 30 | 均未出现 |
| chondroblastoma 标题＋病例章节 | 34 | PMC8493501 第 5 |
| giant cell tumor 标题＋病例章节 | 169 | PMC12893187 第 15 |
| osteosarcoma 标题＋病例章节 | 193 | 均未出现 |

第 2、3 行只改变疾病字段，其余条件相同：检索集合缩小约 78.2%，既有软骨母细胞瘤病例进入前 25。不能据此称精确率提高 78.2%，没有逐篇验证临床合格率。第一行是当前四条 query 的合并池近似，不模拟生产中的逐查询配额和去重顺序。

已知病例核对仅在检索返回后进行：PMC8493501 能经普通病种检索出现；PMC12893187 能在 GCT 专项第 15 出现；PMC11022668 未出现在本轮任何前 25。后者只表示本轮有界截断没有取得，不能推断未被索引或所有查询均不匹配。

## 前列结果揭示的缺口

- **GCT 标题仍然歧义。** 专项前 25 有 7 篇标题明确 tenosynovial／tendon sheath；第 2 篇 PMC5530458 还是纵隔软组织 GCT。标题锚定没有解决原发骨肿瘤与软组织来源的区别。搜索到骨受累也不能自动视作原发骨肿瘤。
- **单病例不能由搜索词担保。** chondroblastoma 专项第 2 篇 PMC4937641 标题明确两病例，第 9 篇也是两病例；章节检索会召回它们。骨肉瘤前 25 也包含猫和狗病例。
- **`case report[tiab]` 不能取代章节分支。** PMC8493501 的标题没有这两个词，标题摘要分支前 25 未见它，但章节分支可检到。严格章节点必须继续由 JATS 验证，备用检索不意味着放宽解析要求。
- **存在新的值得自动核查的候选。** osteosarcoma 专项第 1 篇 [PMC2769378](https://pmc.ncbi.nlm.nih.gov/articles/PMC2769378/) 的标题明确 X-ray、CT、MRI 与毛细血管扩张型骨肉瘤病例；osteoblastoma 专项第 4 篇 [PMC3320550](https://pmc.ncbi.nlm.nih.gov/articles/PMC3320550/) 为肋骨病例的 CT／MR 影像。它们仅是检索候选，本轮没有验证同病例多文件、影像顺序、病理或可训练性。

## 通用 `search_topics` 建议

建议在任务规划中区分“要找什么”与“某个搜索服务的语法”，例如：

```json
{
  "search_topics": [
    {"concept": "osteoblastoma", "terms": ["osteoblastoma"]},
    {"concept": "chondroblastoma", "terms": ["chondroblastoma"]},
    {
      "concept": "giant cell tumor of bone",
      "terms": ["giant cell tumor", "giant cell tumour"],
      "out_of_scope_title_terms": ["tenosynovial", "tendon sheath", "giant cell tumor of soft tissue"]
    },
    {"concept": "osteosarcoma", "terms": ["osteosarcoma"]}
  ]
}
```

这是任务配置示例，不是要求连接器永久内置这些疾病。别名属于同一主题内 OR；不同主题保留独立预算，避免 `osteoblastoma chondroblastoma imaging` 意外要求两病种共同出现，也避免一个大 OR 的高排序主题占满配额。示例中的英国拼写及排除词是后续建议，本轮八次没有额外验证这些新增组合。

PMC 渲染器负责安全转义词项、使用允许的字段及组合方式。已实测模板如下，`topic` 由结构化主题替换：

```text
"{topic}"[ti]
AND ("case report"[sect] OR "case presentation"[sect] OR "presentation of case"[sect])
AND (radiograph*[all] OR "X-ray"[all])
AND (CT[all] OR "computed tomography"[all] OR MRI[all] OR "magnetic resonance"[all])
AND (open_access[filter] NOT pmc embargo[filter]
     AND (cc_by_license[filter] OR cc0_license[filter]))
```

备用分支将病例章节条件替换为 `"case report"[tiab]`，其余不变；本轮仅对合并主题池验证了这一备用分支。影像词用于提高候选相关性，不能证明病例实际包含这些模态。此模板研究固定“X-ray＋CT/MRI”；通用实现应从任务所需模态派生，不应使仅需 CT＋MRI 的任务被 X-ray 条件误删。

搜索结果的标题可先做低成本任务范围分流，例如明确腱鞘来源、动物或多病例标记；排除原因应保存，不调用模型去弥补明显错域。不要简单对全文加入 `NOT tenosynovial` 等否定，因为合法骨病例也可能在鉴别诊断或参考文献中出现该词。标题模糊时继续依据原文，不能编造原发部位。

固定总候选预算内，建议为每个主题保留检索名额，并允许查询多取少量标题以跳过明确错域项，再进入昂贵图片下载／生成。分别统计“搜索标题数量、原文检查数量、图像下载数量、模型调用数量”，不能通过改名绕过总下载和候选预算。已知病例本轮位于第 5／15，说明每主题仅看前 3 并不一定能取得适用病例；是否增加名额应由下一次有界构建的实际产率决定。

## 许可与语法验证

当前配置允许 CC BY 3.0／4.0 与 CC0 1.0。查询按 CC BY／CC0 许可族过滤，抽查 13 个返回来源的最新官方固定版本元数据均为 CC BY，且未标撤稿。但元数据未给出具体版本，仍须由 JATS 检查版本及第三方图片限制；本轮不能宣称 13 篇全部满足最终许可检查。

PMC 的 `[ti]`、`[tiab]`、`[sect]` 和许可过滤器见[官方用户指南](https://pmc.ncbi.nlm.nih.gov/about/userguide/#search-field-descriptions-and-tags)。当前代码已采用病例章节字段。之前已证实 `[Publication Type]` 会退化成普通全文搜索，不能用于 PMC 病例类型过滤；本轮没有重复浪费查询预算测试该字段。显式 `CT[all]`、`MRI[all]` 避免缩写被自动映射成期刊名称；实际查询翻译已保存。

## 工件与边界

完整精确查询、129 个不同候选标题及排序、许可小样本见 `runs/bone-case-retrieval-study-v2/RESEARCH.md`、`comparison.json`、`observations.json`；原始响应和 SHA-256 回执保存在同目录。`study.py` 是固定八次研究脚本，拒绝覆盖旧响应，不是生产检索实现。

实际 8 次 ESearch、2 批 ESummary、13 个来源的版本枚举及元数据，共 **135,556 bytes**；36 份响应回执与文件摘要全部核验通过。新全文下载 0、图片下载 0、模型调用 0。未改生产代码，也未把检索匹配数当作通过质量检查的数据量。下一步应在既有门槛下测量“按主题标题检索 → 病例验证 → 图像验证 → 合格输出”的实际产率。
