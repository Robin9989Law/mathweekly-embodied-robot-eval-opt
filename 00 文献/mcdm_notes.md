# 多指标评价与稳健排名英文文献笔记（4 篇）

任务编号：MATHWEEKLY-SOLVE-20261127-01。检索范围为 2024—2026 年英文期刊论文，围绕问题二的“客观赋权—多模型评价—前 15 名短名单—权重扰动与稳健性”方法链筛选。最终 4 篇均已取得合法 OA 正文，未下载补充材料（`--no-si`）。本地文件、页数、来源、许可证和 SHA-256 见 `PDFs/mcdm/manifest.json`。

## 与赛题的直接关系

赛题要求对 48 款产品建立性能、经济、适配、安全、TRL 和产能指标，形成统一排序、全局前 15 名及权重扰动分析。附件还包含量纲不同的效益型/成本型指标、指标相关性和适配矩阵 `-1` 不可行标记。因此文献只用于支持评价方法设计；不可行组合必须先按硬约束处理，不能把 `-1` 当作 0 分送入熵权、TOPSIS、VIKOR 或 GRA。

## 1. TOPSIS 权重与排名的可解释性

**Susmaga, Szczęch & Brzeziński (2024), Applied Soft Computing, 153, 111279.**  
DOI：[10.1016/j.asoc.2024.111279](https://doi.org/10.1016/j.asoc.2024.111279)；BibTeX：`susmaga2024towards`。

- **方法贡献**：把等权 MSD-space 推广为任意非负权重下的 WMSD-space，以权重缩放均值（WM）和权重缩放标准差（WSD）在二维平面解释多指标 TOPSIS。IA-WMSD 性质连接理想/反理想距离与 WM、WSD，可比较不同权重及理想距离、反理想距离、相对距离三类聚合。额外计算坐标的时间复杂度为 \(O(mn)\)。
- **可引用位置**：问题二 TOPSIS 公式之后，用于解释“权重如何改变产品位置与名次”；权重扰动部分可用 WMSD 图辅助解释前 15 名边界产品和名次反转，而不是只报告秩相关。
- **使用边界**：这是标准 TOPSIS 的可视化与解释方法，不是新的排序模型或稳健性定理；依赖欧氏距离和标准乘法赋权，输入不确定性需另做扰动实验。
- **下载状态**：`open_access_downloaded`（绿色 OA，arXiv:2306.07706 v2 作者稿，32 页；对应 2024 年期刊版，并非出版社 VOR）。文件：`PDFs/mcdm/Susmaga_2024_AppliedSoftComputing_ExplainableTOPSIS.pdf`。

## 2. CRITIC 的非线性依赖改进

**Zhang, Fan & Gao (2024), Scientific Reports, 14, 25094.**  
DOI：[10.1038/s41598-024-75992-z](https://doi.org/10.1038/s41598-024-75992-z)；BibTeX：`zhang2024critid`。

- **方法贡献**：CRITID 以具有“独立当且仅当系数为零”性质的依赖度量替代 Pearson 相关；CRITID-Dcor 使用距离相关，保留“标准差 × 指标间独立性”的客观赋权结构，同时识别非线性依赖。原文还指出传统 CRITIC 对强负相关指标可能给出过高权重、造成重复计分。多分布模拟、500 次重复和离群值实验用于比较权重合理性及变化率。
- **可引用位置**：问题二 CRITIC 权重定义及其缺陷讨论；在基准 Pearson-CRITIC 之外，将 CRITID-Dcor 作为相关性口径稳健性实验，检查性能、经济和适配指标非线性关联时的权重变化。
- **使用边界**：距离相关的总体时间复杂度为 \(O(n^2)\)，本题 48 个产品计算规模可控；客观权重只反映数据差异与冗余，不等于政策重要性，不能据此省略透明规则权重或情景权重。
- **下载状态**：`open_access_downloaded`（Nature 出版社 VOR，CC BY 4.0，22 页）。文件：`PDFs/mcdm/Zhang_2024_ScientificReports_CRITID.pdf`。

## 3. 熵权 VIKOR 与跨模型稳健排名

**Qu et al. (2026), Scientific Reports, 16, 23530.**  
DOI：[10.1038/s41598-026-53060-y](https://doi.org/10.1038/s41598-026-53060-y)；BibTeX：`qu2026entropy`。

- **方法贡献**：以熵权确定客观权重，并行使用 VIKOR 的群体效用 \(S\)、个体遗憾 \(R\)、折中指数 \(Q\) 与 ELECTRE 的一致性/不一致性超越关系，形成不同排序机制的交叉检查。单指标权重分别施加 ±10%、±20%、±30% 扰动，最优方案保持稳定，但中间方案存在方法敏感和条件性换位。
- **可引用位置**：问题二 VIKOR 备选模型、TOPSIS/VIKOR 排名对照、稳健核心与条件性推荐产品划分；灵敏度分析可借鉴逐指标多幅度扰动，并报告名次区间和前 15 名入选情况。
- **使用边界**：原文仅扰动权重，没有同时扰动性能得分；本题还需增加指标簇、预处理、适配聚合和随机/情景权重试验。原文使用专家评分，本题不得仿造专家问卷，应仅使用附件真实字段。
- **下载状态**：`open_access_downloaded`（Nature 出版社 VOR，CC BY-NC-ND 4.0，16 页）。文件：`PDFs/mcdm/Qu_2026_ScientificReports_EntropyVIKOR.pdf`。

## 4. 熵权 GRA-TOPSIS 与参数敏感性

**Han et al. (2026), Energies, 19(15), 3517.**  
DOI：[10.3390/en19153517](https://doi.org/10.3390/en19153517)；BibTeX：`han2026ewm`。

- **方法贡献**：先区分正、负指标并做极差标准化，再用熵权计算权重；以 TOPSIS 的几何距离和 GRA 的形态关联构造 \(S_i=\eta C_i+(1-\eta)R_i\)。文中还引入带正则化协方差矩阵的 Mahalanobis 距离以处理指标相关，比较欧氏/马氏距离、AHP/EWM 与 GRA/TOPSIS 组合，并扫描组合系数 \(\eta=0,0.1,\ldots,1\) 和正则化参数 \(\lambda=10^{-8},\ldots,10^{-3}\)。熵计算明确约定 \(p_{ij}=0\) 时 \(p_{ij}\ln p_{ij}=0\)。
- **可引用位置**：问题二 GRA-TOPSIS 组合模型、成本型指标正向化、组合参数和距离口径敏感性；本题指标数相对产品数较多，马氏距离可作为相关性感知对照，但必须正则化并保留欧氏距离基准。
- **使用边界**：原文案例只有 4 个备选情景，其排名不变结论不能直接外推到 48 款机器人；\(\eta=0.5\) 也只是平衡设定，不是普遍最优值，应在本题中重新扫描。
- **下载状态**：`open_access_downloaded`（MDPI 官方 CDN 的出版社 VOR，CC BY 4.0，28 页）。文件：`PDFs/mcdm/Han_2026_Energies_EWM-GRA-TOPSIS.pdf`。

## 建议的论文章节映射

1. **指标预处理与权重依据**：引用 `han2026ewm` 支持正负向指标、极差标准化、熵权及零概率约定；引用 `zhang2024critid` 支持 CRITIC 的冗余诊断与非线性扩展。
2. **综合评价模型**：以 TOPSIS 为主模型时引用 `susmaga2024towards`；以 VIKOR 为折中对照时引用 `qu2026entropy`；以 GRA-TOPSIS 为距离—形态联合对照时引用 `han2026ewm`。
3. **统一排名与稳健性**：引用 `qu2026entropy` 支持逐指标权重扰动和跨模型比较，引用 `susmaga2024towards` 支持名次变化的图形解释，引用 `han2026ewm` 支持组合参数、距离和正则化参数扫描。
4. **本题应实际报告**：48 款完整排名、全局前 15 名、Spearman/Kendall 秩相关、前 15 名重合率、名次区间、入选概率及名次反转条件。以上是建议交付，不是本笔记已经计算出的赛题结果。

## 元数据、检索与下载核验

- 元数据采用 **Crossref REST + OpenAlex + 出版商页面/论文首页** 交叉核验，年份、题名、期刊、卷期和文章号一致后入录。Crossref、PubMed、arXiv 预检均可达。
- OpenAlex 将 Qu 文第三作者缩写/误配为 `Yue Wang`，Crossref 与 PDF 首页均为 `Yongzhi Wang`；OpenAlex 将 Han 文第四作者标为 `S X Liu`，Crossref 与 PDF 首页均为 `Shenghong Liu`。BibTeX 采用后两者一致的版本。
- Susmaga 文的预印本最早年份为 2023，但正式期刊记录明确为 *Applied Soft Computing* 153（2024）111279，故按正式期刊论文纳入。
- 初筛的两篇 ESWA 论文虽为 2024 卷期，但 OpenAlex 显示 2023 年在线发表且闭源，未纳入。另两篇高度相关的 Elsevier OA 候选在本机持续遭遇 ScienceDirect 403，最终替换为可直接取得全文的 VIKOR/GRA 论文，确保 4 篇均有实际 PDF。
- 批量下载器的 OA 自动解析曾返回 `oa_not_found`，直链模式又对若干有效 PDF 返回 `not_fulltext_html`；因此最终保留失败审计后，使用已确认的 arXiv、Nature 和 MDPI 官方 CDN 直链完成下载，没有使用机构访问或非授权镜像。
- 4 个文件均通过 `%PDF` 文件头、非零页数及首页题名/摘要文本检查；最终校验脚本还检查 BibTeX 恰好 4 条、DOI 唯一且与本地文件一一对应。

## 未形成的结果

本分工只完成文献筛选、元数据核验、正文获取和方法映射，未计算 48 款产品的权重、得分、排名或前 15 名；这些必须由问题二代码基于更正版 Excel 另行生成。
