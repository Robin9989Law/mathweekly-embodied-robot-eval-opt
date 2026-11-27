# 动态采购、设备存量与政策反事实文献笔记

任务编号：MATHWEEKLY-SOLVE-20261127-01  
检索与下载日期：2026-11-27  
范围：2024—2026 年英文期刊论文，恰好 4 篇；仅正文，不下载 Supporting Information。BibTeX 见 `00 文献/dynamic_policy.bib`，未生成总 Bib。

## 1. 赛题需求与筛选口径

已实际读取赛题 PDF、`02 题目和任务拆解/任务拆解.xlsx` 和更正版附件 Excel。问题四需要：

- 比较一次性采购、逐年独立静态采购与滚动优化，输出 2027—2029 年采购、部署、覆盖、缺口和现金流；
- 使用设备存量状态，并处理预算结转、存量运维、质保、技术降价、折现和残值；
- 检验需求预测误差与定期再优化，区分固定原方案的事后表现和重新优化后的最优响应；
- 对补贴退坡、年度额度、结转、运维与充电配套支持开展反事实实验。

附件 4 的基准补贴路径为 2027/2028/2029 年 30%/25%/15%，单台补贴上限 25 万元；技术降价系数为 1/0.88/0.80，折现率 5%，设计寿命 6 年，残值率 10%。因此选文强调多期采购、滚动信息更新、设备选择/替换、政策退出和不确定性，而不是泛机器人综述。

检索使用 OpenAlex（关键词、语义与 OA/Core Source 筛选）、Crossref REST、出版社页面、机构仓储及网页学术搜索。每条均以 Crossref 与 OpenAlex 核对 DOI、作者、刊名、卷期和页码/文章号，再以出版社或机构仓储记录核对全文版本与开放状态。四刊均为运筹、生产经济、经济动态或交通政策领域的专业权威期刊。

## 2. 入选文献与下载状态

### 2.1 de Moor et al. (2024)：多期采购、鲁棒优化与滚动时域

**书目信息**  
Danique de Moor, Joris Wagenaar, Robert Poos, Dick den Hertog, Hein Fleuren. “A robust approach to food aid supply chains.” *European Journal of Operational Research*, 318(1), 269–285.  
DOI：[10.1016/j.ejor.2024.04.034](https://doi.org/10.1016/j.ejor.2024.04.034)

**多源核验与全文**  
Crossref 和 OpenAlex 的题名、作者、318(1)、269–285 一致；出版社页面标记 Open access，Crossref/OpenAlex 均记录 CC BY。阿姆斯特丹大学 UvA-DARE 提供 Final published version 和 CC BY 记录。  
正文：[UvA-DARE PDF](https://pure.uva.nl/ws/files/238092770/1-s2.0-S0377221724003333-main.pdf)  
本地：`00 文献/PDFs/dynamic_policy/deMoor_2024_EJOR_robust-food-aid.pdf`  
状态：`open_access_downloaded`；18 页；1,432,810 bytes；SHA-256 `9e0bbda1e4af2991f159dd4182021736b48545b1bbec3f9b626512345db3a674`。

**核心结论**  
论文把采购价格不确定性纳入多期供应网络，比较名义优化、鲁棒优化、自适应鲁棒优化及 folding-horizon（滚动时域）执行。其叙利亚案例中，不可调整后续承诺时，（自适应）鲁棒方法改善最坏情景表现；允许逐期修正承诺时，简单的名义滚动优化已能取得接近或更好的表现。结论不是“鲁棒方法总是更优”，而是信息更新和可调整性会改变方法排序。

**对本题的直接关联**  
2027—2029 年应同时实现“全期一次决策”和“每年观察价格/需求后重优化”，并保证同一初始数据、预算与情景用于公平比较。可先将当年采购设为必须执行的 here-and-now 决策，后续年份为随信息更新的决策；再比较名义滚动、鲁棒滚动与静态策略。滚动价值应报告成本、覆盖、最坏缺口与预算余量，不能只报告目标函数值。

### 2.2 Karimi et al. (2026)：设备选择、替换、复用与自适应鲁棒决策

**书目信息**  
Tourandokht Karimi, S. Ehsan Hashemi-Petroodi, Simon Thevenin. “Adaptive robust optimization for sustainable assembly line design under product evolution.” *International Journal of Production Economics*, 300, 110136.  
DOI：[10.1016/j.ijpe.2026.110136](https://doi.org/10.1016/j.ijpe.2026.110136)

**多源核验与全文**  
Crossref 与 OpenAlex 均给出卷 300、文章号 110136、2026 年及相同作者；出版社 VOR 为 CC BY。HAL 记录 `hal-05696087v2` 提供合法公开作者稿，OpenAlex 将其标为 submitted version，故本地文件不冒充出版社排版 VOR。  
正文：[HAL v2](https://hal.science/hal-05696087v2/document)  
本地：`00 文献/PDFs/dynamic_policy/Karimi_2026_IJPE_adaptive-robust-assembly.pdf`  
状态：`open_access_downloaded`；21 页；2,436,788 bytes；SHA-256 `4d755ae567f5c922bf25825ef2ce2c185b0c0e01a127fdd5d3309f4bb975b8bb`。

**核心结论**  
论文研究产品族演进不确定下的资源选择与替换，将购买、租赁、出租、出售、残值回收和维护纳入自适应鲁棒 MILP，并用场景树与 C&CG 求解。工业实例中，相对逐代规划，所提方法在四代/六代时域分别降低 26.6%/31.3% 生命周期成本；复用机制又带来额外改善。作者同时指出不确定集预设和决策规则近似是局限。

**对本题的直接关联**  
设备不能被视为每年重新购买的流量。基准状态可写为 \(N_{ir,t}=N_{ir,t-1}+x_{ir,t}\)，覆盖由累计有效存量产生；若扩展寿命、质保和残值，应按采购年份设置 cohort（批次），避免把不同机龄设备运维和残值混算。租赁、出售、共享与提前替换只能作为独立结构情景，不应无依据加入基准模型。该文也支持把“逐年独立静态采购”与“预见多期但自适应执行”分开比较。

### 2.3 Hagspiel et al. (2025)：技术降价、补贴撤回公告与提前投资

**书目信息**  
Verena Hagspiel, Peter M. Kort, Xingang Wen. “Green technology investment: Announced vs. unannounced subsidy retraction.” *Journal of Economic Dynamics and Control*, 170, 105030.  
DOI：[10.1016/j.jedc.2024.105030](https://doi.org/10.1016/j.jedc.2024.105030)

**多源核验与全文**  
Crossref 的正式卷期为 2025 年、卷 170、105030；OpenAlex 以 2024-12-13 在线日期记为 2024，Tilburg、Bielefeld 与 NVA 机构记录均确认正式引用年为 2025。因此 BibTeX 取 2025，DOI 中的“2024”不是卷期年。NVA 官方 API 记录为 PublishedVersion、CC BY，文件权限含 `download`。  
记录与正文入口：[NVA publication API](https://api.nva.unit.no/publication/0198cc943839-6e2ca0a2-b13d-4a7b-aac2-8d8fd25d3541)（通过其公开 `filelink` 返回的临时地址下载，未保存临时凭证 URL）。  
本地：`00 文献/PDFs/dynamic_policy/Hagspiel_2025_JEDC_subsidy-retraction.pdf`  
状态：`open_access_downloaded`；23 页；1,555,747 bytes；SHA-256 `f427b4433e45b415db819778a5942578783d6b5938bc282ba6d9243dc29f1bb3`。

**核心结论**  
在技术成本预期下降时，企业决定投资时机和规模，政府撤回补贴。提前公布退出可能诱使企业为“赶上补贴”而过早投资；在中等补贴区间，不提前公告反而可能带来更高社会福利，技术发展不确定性越大，这一效应越值得注意。论文还区分投资成本补贴与 feed-in-premium 对投资速度和规模的不同激励。

**对本题的直接关联**  
基准 30%→25%→15% 与技术降价并存，等待既可能降低设备价格，也会损失补贴和延迟覆盖。因此应计算“提前采购—等待”的净现值、覆盖损失和等待价值，寻找采购时机切换点。另设“已知确定退坡路径”和“退坡时点/比例不确定”作为信息结构实验；公告与不看公告不是简单改一个补贴数值，而是改变决策时可用的信息。文献的福利结论不能直接替代本题模拟结果。

### 2.4 Zhu et al. (2026)：补贴退坡组合、财政成本与政策反事实

**书目信息**  
Lijing Zhu, Runze Li, Jingzhou Wang, Haibo Chen, Ondrej Havran, Wen-Long Shang. “Agent-based modeling of electric vehicle diffusion under the phase-out of charging infrastructure subsidies in China.” *Transport Policy*, 175, 103876.  
DOI：[10.1016/j.tranpol.2025.103876](https://doi.org/10.1016/j.tranpol.2025.103876)

**多源核验与全文**  
Crossref 给出正式卷期 2026 年、卷 175、103876；OpenAlex 以 2025-10-30 在线日期记为 2025，White Rose 与出版社正式卷期均支持 BibTeX 取 2026。出版社 VOR 为 CC BY-NC-ND；White Rose Research Online 提供合法公开正文。  
记录：[White Rose](https://eprints.whiterose.ac.uk/id/eprint/238160/)；正文：[White Rose PDF](https://eprints.whiterose.ac.uk/id/eprint/238160/1/1-s2.0-S0967070X25004196-main.pdf)  
本地：`00 文献/PDFs/dynamic_policy/Zhu_2026_TransportPolicy_subsidy-phase-out.pdf`  
状态：`open_access_downloaded`；28 页；18,156,357 bytes；SHA-256 `e3f4ac16213f2e3f1b406cc7f953ba1d443e096a504df94c3289f92386cabc23`。

**核心结论**  
论文用包含运营商、异质消费者和政府的 ABM 比较 50 种退坡组合。其特定模型和校准下，补贴对扩散的作用集中于早中期；所分析退坡方案相对不退坡可减少约 91% 累计财政支出，而 EV 保有量变化约 0.05%。高初始运营补贴、较低初始建设补贴与较快退坡的组合在其情景中更具成本有效性。以上数值属于该文 EV 情景，不可直接写成机器人政策效果。

**对本题的直接关联**  
政策反事实不能只比较“有/无购置补贴”。至少分别扫描购置补贴、运维支持、充电配套支持及其退坡速度，统一输出财政成本、采购结构、覆盖、缺口和公平性。可检验补贴边际效果是否随存量上升而下降，以及“补购置”与“补运维/配套”在不同年份的相对效率。本题的 0.05 个覆盖率点、财政节省等结论必须来自自身实验，而非移植该文百分比。

## 3. 可落地的统一建模框架

1. **状态与执行**：以 \(N_{ir,t}\) 表示站点—产品—年份存量，基准为 \(N_{ir,t}=N_{ir,t-1}+x_{ir,t}\)，\(x_{ir,t}\in\mathbb{Z}_{\ge0}\)；覆盖使用累计有效产能 \(0.92 C_r\)。扩展寿命时再按采购批次扣减退役。
2. **跨期预算**：分别记录年度新增额度、最多一年结转、采购、运维、配套与残值现金流；补贴只抵扣一次采购支出，避免与残值、运维减免重复计算。
3. **策略对照**：一次性采购、每年独立静态采购、全期动态规划、滚动重优化采用相同情景流；同时保留固定原方案压力测试，不能与重优化结果混称。
4. **不确定性**：价格、任务量、有效产能和预测偏差分别扫描，再构造联合情景；记录分布、相关性、样本量、随机种子。可比较名义滚动和鲁棒滚动，而非预设复杂模型必然更好。
5. **采购时机**：联合改变技术降价、补贴退坡和需求增长，输出等待价值、提前采购成本、延迟覆盖损失与时机切换点。
6. **政策实验**：基准路径为 30%/25%/15%；反事实可含不退坡、更快/更慢退坡、运维或充电支持替代购置补贴、公告信息差异。每项同时报告效果与财政/预算代价。
7. **证据边界**：文献用于模型结构和实验设计依据；本题所有数值结论须由更正版附件与可复现实验重新计算。

## 4. 检索与下载异常记录

- `nature-downloader` 的 DOI 批量 OA 首轮对 4 个初始候选返回 `oa_not_found`：其记录显示只读取 Crossref 首条 TDM 许可，未利用同记录中的 CC 许可，且未配置 Unpaywall 邮箱。随后改经出版社或合法机构仓储的实际 OA 链接下载。
- 初筛设备论文 Tomelleri & Brunelli (2026), DOI `10.1016/j.cie.2026.112010`，正文与题意高度相关，但本机对特伦托大学 PDF 的多次请求均返回 403，出版社 API 也要求授权；该候选未纳入最终 4 条，改选可合法取得全文的 Karimi et al. (2026)。
- Hagspiel 论文首次从 SFB 预印本页面解析到的 PDF 经题名检查是另一篇数学论文，已判为不合格并替换；最终采用 NVA 官方 PublishedVersion，重新通过题名、页数和文本检查。
- 全程使用 `--no-si`，未下载补充材料。最终目录只保留上述 4 份已核验正文 PDF。
