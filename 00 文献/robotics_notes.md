# 具身智能机器人评价、部署与人机协作：英文文献笔记

任务编号：MATHWEEKLY-SOLVE-20261127-01（英文文献 A）  
检索与文件核验日期：2026-11-27  
范围：仅英文期刊论文，正式卷期年限于 2024—2026 年，恰好 4 篇；不涉及中文文献或其他主题。

## 1. 与赛题的对齐及筛选方法

已实际读取赛题 PDF、`02 题目和任务拆解/任务拆解.xlsx` 和更正版附件工作表。选题围绕以下显性需求展开：

- 问题一、二：产品性能、经济、适配、安全、TRL 的多维评价，以及场景需求和供给缺口；
- 问题三：真实任务覆盖、部署绩效、人机协同和应急场景中的方案比较；
- 问题四：扰动、真实环境适应性、分阶段部署和政策建议的证据边界。

实际执行了 OpenAlex 多组主题检索（`embodied AI / humanoid / evaluation / deployment / human-robot collaboration`），限定 2024—2026、英文、article/review、OpenAlex core sources 和可开放获取，再用 Exa 查找出版社与机构仓储页面。逐篇以 OpenAlex `get_work`、Crossref REST `works/{doi}`、出版社或机构页面三方核对题名、作者、年份、卷期页码和 DOI。最终四篇分别覆盖人机协作综述、真实部署、真实任务对照、人类工效导向的具身人形机器人设计。

期刊权威性按出版机构、期刊在本领域的核心地位及论文证据类型判断，不在未查验 JCR 的情况下杜撰影响因子或分区：Nature Machine Intelligence 是 Nature Portfolio 的机器智能核心期刊；Science Robotics 是 AAAS 的机器人学专门期刊；Robotics and Computer-Integrated Manufacturing 是机器人与智能制造领域的重要国际期刊；ACM Transactions on Human-Robot Interaction 是 ACM 的人机交互专门期刊。四者均出现在本次 OpenAlex core-source 筛选结果中。

## 2. 逐篇记录

### 2.1 Dhanda et al. (2025)：制造业人机协作综述

**书目信息**：Mandeep Dhanda, Benedict Alexander Rogers, Stephanie Hall, Elies Dekoninck, Vimal Dhokia. “Reviewing human-robot collaboration in manufacturing: Opportunities and challenges in the context of industry 5.0.” *Robotics and Computer-Integrated Manufacturing*, 93, 102937. DOI: [10.1016/j.rcim.2024.102937](https://doi.org/10.1016/j.rcim.2024.102937).

**多源核验**：

- [OpenAlex W4405928941](https://openalex.org/W4405928941)：题名、5 位作者、卷 93、文章号 102937、CC BY、hybrid OA；
- [Crossref](https://api.crossref.org/works/10.1016%2Fj.rcim.2024.102937)：Elsevier、卷 93、文章号 102937、2024-12-13 的 VOR CC BY 许可起点；
- [出版社卷期页](https://www.sciencedirect.com/journal/robotics-and-computer-integrated-manufacturing/vol/93/suppl/C)与[巴斯大学机构页](https://researchportal.bath.ac.uk/en/publications/reviewing-human-robot-collaboration-in-manufacturing-opportunitie/)：卷 93 对应 2025 年 6 月。

**相关性**：综述制造业装配与巡检中的 HRC，区分共存、合作、协作，讨论安全、效率、生产率、AI/ML、LLM、数字孪生、AR/VR 与人因。可用于问题二指标池的人因与安全维度、问题四部署建议，并提醒评价不能只纳入本体硬件参数。原文报告从 2073 条候选记录筛入 397 篇，适合作为概念与指标来源，而非单一产品权重来源。

**证据边界**：这是制造业综述，检索证据主要覆盖 2013—2023 年，不是新的采购对照实验；不能据此推出赛题 48 款产品的权重、排名或经济收益，也不能直接外推至养老、政务等全部场景。

**年份口径**：DOI 含 2024 且 OpenAlex 记 2024 年（在线先发），Crossref 正式卷期和出版社卷 93 均为 2025 年；BibTeX 采用 2025。

### 2.2 Radosavovic et al. (2024)：人形机器人真实环境部署

**书目信息**：Ilija Radosavovic, Tete Xiao, Bike Zhang, Trevor Darrell, Jitendra Malik, Koushil Sreenath. “Real-world humanoid locomotion with reinforcement learning.” *Science Robotics*, 9(89), eadi9579. DOI: [10.1126/scirobotics.adi9579](https://doi.org/10.1126/scirobotics.adi9579).

**多源核验**：

- [OpenAlex W4394872716](https://openalex.org/W4394872716)：6 位作者、2024-04-17、9(89)、eadi9579、green OA 和 arXiv 链接；
- [Crossref](https://api.crossref.org/works/10.1126%2Fscirobotics.adi9579)：AAAS、完整作者、卷期、文章号与出版日期；
- [Science Robotics 出版社页](https://www.science.org/doi/10.1126/scirobotics.adi9579)：题名、摘要、卷 9 期 89 及真实部署实验内容一致。

**相关性**：在 Digit 人形机器人上把仿真强化学习策略零样本部署到真实世界，测试户外地形、外力扰动、坡面、负载和速度跟踪。可支撑赛题对“智能泛化”“环境适应性”“部署鲁棒性”的概念界定，并说明实验室标称性能与真实场景能力应区分。

**证据边界**：论文证明的是特定 Digit 平台与控制器的运动能力，不是多品牌产品比较，也不提供采购成本、TRL 或人机协作绩效。户外一周测试未观察到跌倒不等于长期可靠性；作者明确指出无摄像头导致碰撞/受困风险、控制不对称、速度跟踪误差及极端扰动下仍可能跌倒。

### 2.3 Robinson et al. (2025 卷期；2024 在线)：真实搜救任务中的人机团队对照

**书目信息**：Nicole Robinson, Jason Williams, David Howard, Brendan Tidd, Fletcher Talbot, Brett Wood, Alex Pitt, Navinda Kottege, Dana Kulić. “Human-Robot Team Performance Compared to Full Robot Autonomy in 16 Real-World Search and Rescue Missions: Adaptation of the DARPA Subterranean Challenge.” *ACM Transactions on Human-Robot Interaction*, 14(1), 1–30. DOI: [10.1145/3665319](https://doi.org/10.1145/3665319).

**多源核验**：

- [OpenAlex W4402862324](https://openalex.org/W4402862324)：9 位作者、2024-12-03 在线、14(1)、1–30、hybrid OA；
- [Crossref](https://api.crossref.org/works/10.1145%2F3665319)：ACM、2024-12-03 在线、2025-03-31 印刷、卷期与页码；
- [ACM 出版社全文页](https://dl.acm.org/doi/full/10.1145/3665319)及 [Monash 机构记录](https://research.monash.edu/en/publications/human-robot-team-performance-compared-to-full-robot-autonomy-in-1/)：题名、作者、摘要与实验数据一致。

**相关性**：16 次真实任务（摘要报告合计 10 小时）比较人机团队与全自主机器人。人机团队在定向自主模式占 70% 任务时间，发现物品数增加 10.52%、行进距离增加 12.71%、独立覆盖面积增加 10.56%，安全相关事件间隔改善 34%。这些指标可为应急救援场景的任务覆盖、恢复能力、安全与人工监督成本提供实证参照。

**证据边界**：常规且地形可通过时，两种模式的部分结果相近；人机团队复核机器人信息的响应反而较慢。实验限于特定 CSIRO 场地、异构机器人团队与训练过的操作员，不能把百分比提升直接移植为赛题参数，也不能推断所有场景都应保留同样的人工接管比例。

**年份口径**：在线首发为 2024，正式 14(1) 印刷卷期为 2025；BibTeX 采用 2025，并在 `note` 中保留在线日期。

### 2.4 Sartore et al. (2026)：面向人体工效的共享具身智能 ergoCub

**书目信息**：Carlotta Sartore, Mohamed Elobaid, Lorenzo Rapetti, Giulio Romualdi, Stefano Dafarra, Nicola A. Piga, Ines Sorrentino, Paolo Maria Viceconte, Silvio Traversaro, Ugo Pattacini, Luca Fiorio, Francesco Draicchio, Giovanna Tranfo, Lorenzo Natale, Marco Maggiali, Daniele Pucci. “Towards shared embodied intelligence in humanoid robots through optimization, development and testing of the human-aware ergoCub robot.” *Nature Machine Intelligence*, 8(8), 1221–1237. DOI: [10.1038/s42256-026-01272-2](https://doi.org/10.1038/s42256-026-01272-2).

**多源核验**：

- [OpenAlex W7168186946](https://openalex.org/W7168186946)：16 位作者、2026-07-13、8(8)、1221–1237、CC BY-NC-ND、出版社 OA PDF；
- [Crossref](https://api.crossref.org/works/10.1038%2Fs42256-026-01272-2)：Springer Nature、完整作者、卷期页码、VOR 的 CC BY-NC-ND 4.0 许可；
- [Nature Machine Intelligence 出版社页](https://www.nature.com/articles/s42256-026-01272-2)：题名、摘要、方法和真实 ergoCub 协作实验一致。

**相关性**：将人体模型与人体工效指标嵌入人形机器人硬件及控制参数优化，兼顾协作搬举和行走，是“性能—安全—能耗—人体负荷”多目标评价的直接方法参照。真实 ergoCub 实验覆盖空载、1 kg、2 kg 协作负载；报告机器人跟随人手的平均误差 0.0084 m、平均最大误差 0.0339 m，并测量 L5–S1 关节力矩变化。适合支撑问题二安全/工效指标与问题四以人为本的部署建议。

**证据边界**：结果针对 ergoCub、特定搬举任务和小负载实验，不是产品通用安全认证或临床工效结论。腰骶关节力矩是生物力学指标，不等同于主观舒适或长期疲劳；控制器未纳入人体动作预测，实验中存在跟随延迟，且跟随高度范围预设为 0.8—1.2 m。不能将单次实验的力矩下降幅度直接设为赛题安全得分。

## 3. 下载清单、OA/授权与实际文件校验

统一仅下载正文，所有调用均带 `--no-si`；未下载独立 Supporting Information。未使用机构账号、Cookie、代理或任何付费墙绕过方式。

| 文献 | 本地文件（均位于 `00 文献/PDFs/robotics/`） | 获取与版本状态 | 页数 | 字节数 | SHA-256 |
|---|---|---|---:|---:|---|
| Dhanda et al. | `Dhanda_2025_RCIM_Human-Robot-Collaboration.pdf` | `open_access_downloaded`；巴斯大学机构仓储；出版社 VOR，CC BY；含仓储封面 | 40 | 11,834,545 | `72ccd0880a6258adbe288439da1fb6be1cb0a62034cbff5824e952cfbf8aeced` |
| Radosavovic et al. | `Radosavovic_2024_Science-Robotics_Real-World-Humanoid-Locomotion.pdf` | `open_access_downloaded`；arXiv:2303.03381 作者公开稿；green OA，非出版社排版 VOR | 32 | 9,586,709 | `9b310e368242b5d3856bcbe55990261fdd2072fba966c5f9887cc896c5e5ee5a` |
| Robinson et al. | `Robinson_2025_ACM-THRI_Human-Robot-Team-Performance.pdf` | `open_access_downloaded`；arXiv:2212.05626 作者公开稿；非出版社排版 VOR | 43 | 89,780,533 | `6dec860b68e7cadf2381b136357e7801692b9528a9f4cffb3ac8f2464bd8478b` |
| Sartore et al. | `Sartore_2026_Nature-Machine-Intelligence_Shared-Embodied-Intelligence-ergoCub.pdf` | 出版社文章为 hybrid OA（CC BY-NC-ND）；本地为 arXiv:2605.26991 作者公开稿，非出版社排版 VOR | 42 | 25,285,532 | `baa9d056336f655e502968c2b3a9692218cfa005f2b0b880d1ae579e5d84eb3b` |

实际下载源：

1. Dhanda: <https://purehost.bath.ac.uk/ws/files/352823728/Reviewing_human-robot_collaboration_in_manufacturing_Opportunities_and_challenges_in_context_of_Industry_5.0.pdf>
2. Radosavovic: <https://arxiv.org/pdf/2303.03381>
3. Robinson: <https://arxiv.org/pdf/2212.05626>
4. Sartore: <https://arxiv.org/pdf/2605.26991>

**实际验证**：逐文件运行 `pdfinfo` 和 `nature-downloader/scripts/extract_pdf_text.py --pages 3`，并计算首 5 字节、文件大小及 SHA-256。四文件均以 `%PDF-` 开头，页数非零，前 3 页均可提取对应题名、作者和摘要；不是登录页、HTML 错误页或空文件。结果已汇总到同目录 `manifest.json`。

**下载异常与处理留痕**：

- DOI 批量 OA 路由首次返回 4 条 `oa_not_found`：Unpaywall 未配置联系邮箱而未执行，脚本未生成 PDF。随后仅使用已由 OpenAlex/出版社/机构页确认的合法公开直链逐篇下载。
- Nature 出版社 OA PDF 的 HEAD 检查为 PDF，但下载器 GET 返回 `pdf_fetch_failed / not_fulltext_html`，故未保存该响应，改用 arXiv 作者公开稿。
- ACM 出版社 PDF 直链 HEAD 返回 403，改用 arXiv 作者公开稿。该公开稿保留 ACM 模板占位卷期/DOI，不能用作书目元数据；本笔记与 BibTeX 仅采用 Crossref 和出版社正式记录。
- 自动 BibTeX 转换脚本因本机缺少 `defusedxml` 而未运行成功；未为此引入新依赖。`robotics.bib` 改由上述已核验的 Crossref/OpenAlex/出版社字段手工生成，并另行执行条目数与 DOI 校验。

## 4. 可供建模使用与不可越界的结论

- 产品评价应覆盖任务绩效、真实环境适应、安全/人体工效和运维中的人机协同，而不能把自由度、负载等硬件指标当作全部“具身智能”。
- 部署评价宜同时记录任务覆盖、时间、扰动恢复、安全事件与人工监督投入；人机协作并非在所有常规场景都优于全自主，应按场景实证。
- 真实部署证据具有平台、任务和样本边界。四篇论文可以支撑指标定义、机制解释和政策讨论，但不能直接提供赛题模拟产品的得分、权重、采购量或成本参数。
- 作者公开稿用于阅读正文；引用卷期页码以正式期刊记录为准。若后续需要逐字引用出版社排版或补充材料，应另行合法获取并重新核对版本。
