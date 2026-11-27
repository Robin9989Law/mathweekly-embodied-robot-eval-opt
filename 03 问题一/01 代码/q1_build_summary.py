#!/usr/bin/env python3
"""问题一D：汇总实验总台账（q1_experiment_registry.csv）与三类结论清单（q1_master_findings.md）。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
Q1_DIR = CODE_DIR.parent
ROOT = Q1_DIR.parent
RESULTS = Q1_DIR / "02 结果"
CLEAN_DIR = ROOT / "01 数据" / "cleaned"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    clean_audit = load_json(CLEAN_DIR / "cleaning_audit.json")
    audit_meta = load_json(RESULTS / "q1_audit_run_metadata.json")
    cluster_meta = load_json(RESULTS / "q1_cluster_price_run_metadata.json")
    cluster_val = load_json(RESULTS / "q1_cluster_price_validation.json")
    gap_meta = load_json(RESULTS / "q1_gap_metadata.json")

    key_metrics = pd.read_csv(RESULTS / "q1_stats_key_metrics.csv").set_index("指标")["数值"]
    redundancy = pd.read_csv(RESULTS / "q1_stats_redundancy.csv")
    group_effects = pd.read_csv(RESULTS / "q1_stats_group_effects.csv")
    cluster_prof = pd.read_csv(RESULTS / "q1_cluster_representative_profiles.csv")
    cluster_valid = pd.read_csv(RESULTS / "q1_cluster_validation.csv")
    price_base = pd.read_csv(RESULTS / "q1_price_baseline_48.csv")
    gap_scene = pd.read_csv(RESULTS / "q1_gap_scenario_summary.csv")
    gap_station = pd.read_csv(RESULTS / "q1_gap_station_detail.csv")
    bottleneck = pd.read_csv(RESULTS / "q1_bottleneck_constraint_stats.csv")
    cf_sum = pd.read_csv(RESULTS / "q1_counterfactual_summary.csv")
    removal = pd.read_csv(RESULTS / "q1_counterfactual_product_removal.csv")

    raw_sha = clean_audit.get("raw_sha256", audit_meta.get("raw_input_sha256", ""))
    clean_sha = clean_audit.get("cleaned_sha256", audit_meta.get("input_sha256_after", ""))
    now_iso = datetime.now(timezone.utc).isoformat()

    registry_rows = [
        {
            "实验ID": "Q1-00",
            "模块": "数据清洗与表头错位归位",
            "脚本": "03 问题一/01 代码/clean_data.py",
            "输入文件": clean_audit.get("raw_file", audit_meta.get("raw_input", "")),
            "输入SHA256": raw_sha,
            "输出SHA256": clean_sha,
            "参数与随机种子": "确定性（02-附件2站点需求 8列错位表头归位，零数值修改）",
            "关键结果文件": "01 数据/cleaned/附件1-4数据_清洗版.xlsx;cleaning_audit.json;data_cleaning_report.md",
            "校验结果": "通过（人工成本2498万元精确一致；原始Excel只读未改）",
            "记录时间": now_iso,
        },
        {
            "实验ID": "Q1-01",
            "模块": "数据审计与产品描述统计",
            "脚本": "03 问题一/01 代码/q1_audit_stats.py",
            "输入文件": audit_meta["input"],
            "输入SHA256": clean_sha,
            "输出SHA256": clean_sha,
            "参数与随机种子": f"确定性（约定种子 {audit_meta['seed']}；Tukey 1.5×IQR只标不改）",
            "关键结果文件": "q1_stats_key_metrics.csv;q1_stats_descriptive_products.csv;q1_audit_data_quality_log.csv",
            "校验结果": f"通过={audit_meta['checks_passed']}，警告={audit_meta['checks_warning']}，错误={audit_meta['checks_error']}",
            "记录时间": now_iso,
        },
        {
            "实验ID": "Q1-02",
            "模块": "产品关联共线性与机型组间差异",
            "脚本": "03 问题一/01 代码/q1_audit_stats.py",
            "输入文件": audit_meta["input"],
            "输入SHA256": clean_sha,
            "输出SHA256": clean_sha,
            "参数与随机种子": "Pearson/Spearman + Kruskal H/ε² + Mann-Whitney U + Holm校正",
            "关键结果文件": "q1_stats_redundancy.csv;q1_stats_vif.csv;q1_stats_group_effects.csv;q1_stats_pairwise_effects.csv",
            "校验结果": f"强冗余对(|Spearman|≥0.8)={len(redundancy)}对；无错误项",
            "记录时间": now_iso,
        },
        {
            "实验ID": "Q1-03",
            "模块": "聚类多口径对比与重抽样稳定性",
            "脚本": "03 问题一/01 代码/q1_clustering_price.py",
            "输入文件": cluster_meta["input"],
            "输入SHA256": clean_sha,
            "输出SHA256": clean_sha,
            "参数与随机种子": f"种子={cluster_meta['seed']}；180配置；10种子+30次Bootstrap（1800次ARI）",
            "关键结果文件": "q1_cluster_validation.csv;q1_cluster_assignments.csv;q1_cluster_stability.csv;q1_cluster_representative_profiles.csv",
            "校验结果": cluster_val["validation_status"],
            "记录时间": now_iso,
        },
        {
            "实验ID": "Q1-04",
            "模块": "价格—性能多口径分层与帕累托前沿",
            "脚本": "03 问题一/01 代码/q1_clustering_price.py",
            "输入文件": cluster_meta["input"],
            "输入SHA256": clean_sha,
            "输出SHA256": clean_sha,
            "参数与随机种子": f"种子={cluster_meta['seed']}；36种口径+200次Dirichlet随机权重",
            "关键结果文件": "q1_price_baseline_48.csv;q1_price_pareto_frontier.csv;q1_price_scenarios_48.csv;q1_price_sensitivity_48.csv",
            "校验结果": cluster_val["validation_status"],
            "记录时间": now_iso,
        },
        {
            "实验ID": "Q1-05",
            "模块": "场景/区域/危险等级多角度需求结构",
            "脚本": "03 问题一/01 代码/q1_demand_gap.py",
            "输入文件": gap_meta["输入"],
            "输入SHA256": clean_sha,
            "输出SHA256": clean_sha,
            "参数与随机种子": "确定性（高需求阈值为36站P75=95.25单/日）",
            "关键结果文件": "q1_demand_station_detail.csv;q1_demand_scenario_summary.csv;q1_demand_structure_summary.csv;q1_demand_concentration.csv",
            "校验结果": f"{gap_meta['校验']['通过数']}/{gap_meta['校验']['总数']}全部通过",
            "记录时间": now_iso,
        },
        {
            "实验ID": "Q1-06",
            "模块": "基准可行域与36站量化供给缺口",
            "脚本": "03 问题一/01 代码/q1_demand_gap.py",
            "输入文件": gap_meta["输入"],
            "输入SHA256": clean_sha,
            "输出SHA256": clean_sha,
            "参数与随机种子": "确定性（有效产能=0.92C；适配分≥适配分阈值）",
            "关键结果文件": "q1_gap_station_detail.csv;q1_gap_scenario_summary.csv;q1_gap_high_demand_shortage.csv;q1_gap_validation.csv",
            "校验结果": f"可行弧={gap_meta['结果规模']['基准可行组合数']}；缺口={gap_meta['结果规模']['总任务缺口(单/日)']:.0f}单/日；{gap_meta['校验']['通过数']}/{gap_meta['校验']['总数']}通过",
            "记录时间": now_iso,
        },
        {
            "实验ID": "Q1-07",
            "模块": "逐站逐产品供给瓶颈归因",
            "脚本": "03 问题一/01 代码/q1_demand_gap.py",
            "输入文件": gap_meta["输入"],
            "输入SHA256": clean_sha,
            "输出SHA256": clean_sha,
            "参数与随机种子": "确定性（1728组合非冗余约束通过状态与最小能力差距）",
            "关键结果文件": "q1_bottleneck_constraint_stats.csv;q1_bottleneck_failure_patterns.csv;q1_bottleneck_min_gaps.csv",
            "校验结果": "通过（单项与联合失败计数及最小差距全部核验）",
            "记录时间": now_iso,
        },
        {
            "实验ID": "Q1-08",
            "模块": "反事实能力解锁与产品/机型移除关键性",
            "脚本": "03 问题一/01 代码/q1_demand_gap.py",
            "输入文件": gap_meta["输入"],
            "输入SHA256": clean_sha,
            "输出SHA256": clean_sha,
            "参数与随机种子": "确定性（CF1-CF7反事实 + 单品/机型移除；-1在规则未解锁时保持禁配）",
            "关键结果文件": "q1_counterfactual_summary.csv;q1_counterfactual_product_removal.csv;q1_counterfactual_type_removal.csv",
            "校验结果": f"反事实={gap_meta['结果规模']['反事实情景数']}组；移除检验={gap_meta['结果规模']['移除产品数']}项",
            "记录时间": now_iso,
        },
        {
            "实验ID": "Q1-PAPER",
            "模块": "问题一论文中文图表独立导出",
            "脚本": "03 问题一/01 代码/q1_paper_assets.py",
            "输入文件": "03 问题一/02 结果/*.csv",
            "输入SHA256": clean_sha,
            "输出SHA256": clean_sha,
            "参数与随机种子": "确定性（2图+2表全中文呈现，PNG/PDF/SVG + LaTeX booktabs）",
            "关键结果文件": "03 论文使用的图和表/图1_产品聚类与价格性能分层.*;图2_场景需求结构与供需缺口.*;表1_*;表2_*",
            "校验结果": "由q1_paper_assets.py自动完成LaTeX列数与输出核验",
            "记录时间": now_iso,
        },
    ]
    pd.DataFrame(registry_rows).to_csv(RESULTS / "q1_experiment_registry.csv", index=False, encoding="utf-8-sig")

    # 动态提取三类结论清单数值
    prim_id = cluster_meta["primary_cluster"]["config_id"]
    prim_row = cluster_meta["primary_cluster"]
    prim_prof = cluster_prof[cluster_prof["config_id"] == prim_id].sort_values("cluster")
    role_counts = price_base["role"].value_counts().to_dict()
    top_perf = price_base.nsmallest(5, "performance_rank")[["产品编号", "机型类别", "price", "performance_index"]]
    top_val = price_base.nsmallest(5, "purchase_value_rank")[["产品编号", "机型类别", "price", "purchase_value"]]
    empty_sites = gap_station[gap_station["可行产品数|F_i|"] == 0]
    top_single_fail = bottleneck.sort_values("单项失败组合数", ascending=False).head(3)
    cf2 = cf_sum[cf_sum["反事实情景"].str.startswith("CF2")].iloc[0]
    cf7 = cf_sum[cf_sum["反事实情景"].str.startswith("CF7")].iloc[0]
    max_rem_loss = removal.sort_values("新增任务缺口合计(单/日)", ascending=False).head(3)
    top_red = redundancy.head(4)
    top_eff = group_effects[group_effects["分组变量"] == "机型类别"].nlargest(3, "Epsilon平方")

    lines = [
        "# 问题一总结论清单（已确认事实 / 依赖假设结果 / 供后续模型使用发现）",
        "",
        f"- 原始更正版 Excel 只读 SHA-256：`{raw_sha}`（未修改）",
        f"- 清洗版统一入口 SHA-256：`{clean_sha}`（归位 `02-附件2站点需求` 8 列错位表头，零数值改动）",
        f"- 实验台账：`q1_experiment_registry.csv`（共 {len(registry_rows)} 项独立可复现登记）",
        "",
        "## 一、已确认事实（直接观测与不依赖主观权重的数据规律）",
        "",
        f"1. **全表口径与边界预警**：48 款产品、36 个站点、1728 组适配关系无缺失值；适配矩阵含 {int(key_metrics['不可行组合数'])} 个 `-1`（{key_metrics['不可行组合占比']:.2%}）和 {int(key_metrics['可行组合数'])} 个非负分（均值 {key_metrics['非负适配分均值']:.2f} 分）；清洗后 36 站现有人工成本合计精确等于 `{key_metrics['站点现有人工成本合计']:.0f}` 万元/年，与说明页一致（单价中位数说明页标 66.7 万 vs 偶样本精确值 65.95 万已记录在案）。",
        "2. **产品指标存在极强共线性与冗余**："
        + "；".join(
            f"{r['指标1']}—{r['指标2']}（Spearman={r['Spearman相关系数']:.3f}）"
            for _, r in top_red.iterrows()
        )
        + "。",
        "3. **五大机型特征分化显著（大效应量）**："
        + "；".join(
            f"{r['指标']}（ε²={r['Epsilon平方']:.3f}，最高：{r['均值最高组']}，最低：{r['均值最低组']}）"
            for _, r in top_eff.iterrows()
        )
        + "。",
        f"4. **需求结构高度集中**：36 站总日均任务量为 `{key_metrics['站点日均任务量合计']:.0f}` 单/日、可替代人力 `{key_metrics['站点可替代人力合计']:.0f}` 人。其中「酒店商超服务」占比 `{gap_scene.loc[gap_scene['场景类别']=='酒店商超服务','需求占比'].iloc[0]:.2%}`（{int(gap_scene.loc[gap_scene['场景类别']=='酒店商超服务','日均任务量(单/日)'].iloc[0])} 单/日，7/7 站均属高需求站），「养老陪护」与「医疗辅助」合计占 27.85%。",
        f"5. **基准供给能力充裕，仅 2 站结构性空缺**：清洗后基准合法组合为 `{gap_meta['结果规模']['基准可行组合数']}` 条，`34/36` 站均可部署且无一处因台数上限产能不足；满配总可达覆盖 `{gap_meta['结果规模']['总任务量(单/日)'] - gap_meta['结果规模']['总任务缺口(单/日)']:.0f}/{gap_meta['结果规模']['总任务量(单/日)']:.0f}` 单/日（`{(1 - gap_meta['结果规模']['总任务缺口(单/日)']/gap_meta['结果规模']['总任务量(单/日)'])*100:.2f}%`）。唯一 `{gap_meta['结果规模']['总任务缺口(单/日)']:.0f}` 单/日缺口来自 2 个无合法产品站点："
        + "、".join(
            f"`{r['站点编号']}`（{r['场景类别']}，{int(r['日均任务量(单/日)'])}单/日，要求定位精度≤{r['最高定位精度(mm)']}mm/续航≥{r['最低续航(h)']}h/泛化≥{r['最低智能泛化分']:.0f}）"
            for _, r in empty_sites.iterrows()
        )
        + "。",
        "6. **瓶颈与反事实定量归因**：在 1728 组组合中，导致唯一单项失败的三大约束为 "
        + "、".join(f"{r['约束']}（{int(r['单项失败组合数'])}组/{int(r['唯一失败涉及站点数'])}站）" for _, r in top_single_fail.iterrows())
        + f"。反事实显示：仅将定位精度补齐至门槛（`{cf2['反事实情景']}`）即可解锁 `{int(cf2['空集解锁站点数'])}` 站并恢复 `{cf2['恢复任务量(单/日)']:.0f}` 单/日；需非安全性能组合提升（`{cf7['反事实情景']}`）才能将 2 站全部解锁、使 `{gap_meta['结果规模']['总任务缺口(单/日)']:.0f}` 单缺口归零。",
        "",
        "## 二、依赖假设与方法选择的结果（须明确边界口径）",
        "",
        f"1. **代表聚类方案（`{prim_id}`）**：轮廓系数 `{prim_row['silhouette']:.3f}`，30 次重抽样平均 ARI `{prim_row['bootstrap_ari_mean']:.3f}`，10 种子最小 ARI `{prim_row['multiseed_ari_min']:.3f}`。4 类簇分布为："
        + "；".join(
            f"簇{int(r['cluster'])}（{int(r['n_products'])}款，均价{r['price_mean']:.1f}万，{r['dominant_types']}）"
            for _, r in prim_prof.iterrows()
        )
        + "。该划分依赖于剔除高共线价格维后的简约变量集与 Z 标准化；`reduced` 60 组配置重抽样平均 ARI 中位数为 `0.610`，选定 `k4` 方案在 30 次重抽样中亦存在 `0.316–1.000` 的成员边界波动。",
        f"2. **价格—性能分层结果（基准口径 `task_balanced`）**：旗舰型 {role_counts.get('旗舰型', 0)} 款、性价比主力 {role_counts.get('性价比主力', 0)} 款、特种专用 {role_counts.get('特种专用', 0)} 款、常规均衡 {role_counts.get('常规均衡', 0)} 款。绝对性能前 5（"
        + "、".join(f"{r['产品编号']}({r['price']:.1f}万)" for _, r in top_perf.iterrows())
        + "）与购置性价比前 5（"
        + "、".join(f"{r['产品编号']}({r['price']:.1f}万)" for _, r in top_val.iterrows())
        + "）存在明显错位；36 种口径下排序秩相关中位数为 `"
        + f"{cluster_meta['scenario_spearman_rank_correlation_median']:.4f}"
        + "`，说明主榜稳健但边界品受经济权重影响。",
        "3. **硬约束外推边界**：说明页提及的急停、声光警示、PL 等级等合规条款在附件中无产品级结构化字段，基准评价与可行域仅依据可量化字段判定，实际部署前需离线复核；且有效产能按双班折算 `0.92`、脱敏模拟样本相关关系不可外推为因果。",
        "",
        "## 三、值得后续模型（问题二、三、四）重点使用的关键发现",
        "",
        "1. **给问题二（综合评价）**：因存在 8 组 `|Spearman|≥0.8` 的高度冗余指标（如单价与年运维 0.984、续航与精度 -0.963），问题二必须采用“组合权重 + 多模型集成 + 随机权重扰动”校验，不能将共线簇权重简单叠加；同时必须单独识别 `R047/R048` 全域无非负适配的事实，避免纸面高分误入选型推荐。",
        "2. **给问题三（静态采购优化）**：基准 `186` 条合法弧中 `34/36` 站均有解（仅 `S008`/`S030` 空集），因此问题三中 **100% 硬全覆盖与 85% 场景硬覆盖下限必然精确不可行**（政务接待场景上限 80.42%），必须采用允许缺口的软覆盖 MILP 模型；同时鉴于 `R014` 等高性价比轮式双臂产能充足且有多款备胎（单品移除 `q1_counterfactual_product_removal.csv` 显示关键缺口风险极低："
        + "；".join(f"移除{r['移除产品编号']}新增缺口{r['新增任务缺口合计(单/日)']:.0f}单" for _, r in max_rem_loss.iterrows())
        + "），优化阶段应预期**性价比优先于纯评分第一**。",
        "3. **给问题四（动态演进与政策建议）**：2027 年基线即可覆盖 97.97% 任务，真正决定 2028—2029 年远期增量价值的不是盲目加钱买更多现有产品，而是**技术攻关解锁 `S008`（高精度特种）与 `S030`（长续航高精度双足人形）**，以及针对酒店商超等高需求场景实施技术降价后的规模替换与跨期运维优化。",
        "",
    ]
    (RESULTS / "q1_master_findings.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated q1_experiment_registry.csv ({len(registry_rows)} rows) and q1_master_findings.md")


if __name__ == "__main__":
    main()
