#!/usr/bin/env python3
"""问题三论文专用中文制图与制表脚本（纯读 02 结果/，秒级复现）。

输出至 05 问题三/03 论文使用的图和表/：
- 图4_多目标帕累托与智能算法收敛检验.(png|pdf|svg)
- 表5_代表性折中方案与算法性能对照.(tex|csv)
- 表6_推荐采购分配方案汇总与抗断供检验.(tex|csv)
- manifest.json
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.getLogger("fontTools").setLevel(logging.WARNING)

CODE_DIR = Path(__file__).resolve().parent
Q3_DIR = CODE_DIR.parent
RESULTS = Q3_DIR / "02 结果"
PAPER = Q3_DIR / "03 论文使用的图和表"

CJK_FONTS = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "Heiti SC", "Hiragino Sans GB", "Arial Unicode MS", "SimHei", "DejaVu Sans"]


def setup_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": CJK_FONTS,
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.facecolor": "white",
    })


def clean_paper_dir() -> None:
    PAPER.mkdir(parents=True, exist_ok=True)
    for item in PAPER.iterdir():
        if item.is_file() and item.name != ".gitkeep":
            item.unlink()


def save_figure(fig: plt.Figure, stem: str) -> dict[str, int]:
    fig.tight_layout()
    sizes: dict[str, int] = {}
    for ext, kw in [("png", {"dpi": 300}), ("pdf", {}), ("svg", {})]:
        out = PAPER / f"{stem}.{ext}"
        fig.savefig(out, bbox_inches="tight", **kw)
        sizes[ext] = out.stat().st_size
    plt.close(fig)
    return sizes


def write_booktabs_tex(path: Path, col_spec: str, headers: list[str], rows: list[list[str]], note: str | None = None) -> dict:
    ncols = len(headers)
    spec_cols = sum(1 for ch in re.sub(r"\{[^}]*\}", "", col_spec) if ch in "lcrp")
    assert spec_cols == ncols, f"列定义 {col_spec}({spec_cols}) != 表头列数 {ncols}"
    lines = [
        f"\\begin{{tabular}}{{{col_spec}}}",
        "  \\toprule",
        "  " + " & ".join(headers) + r" \\",
        "  \\midrule",
    ]
    for idx, row in enumerate(rows):
        if len(row) == 1 and row[0].startswith("\\midrule"):
            lines.append("  \\midrule")
            continue
        assert len(row) == ncols, f"第{idx+1}行列数{len(row)} != {ncols}: {row}"
        lines.append("  " + " & ".join(row) + r" \\")
    if note:
        lines.append("  \\midrule")
        lines.append(f"  \\multicolumn{{{ncols}}}{{l}}{{{note}}} \\\\")
    lines.extend(["  \\bottomrule", "\\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"tex_file": path.name, "cols": ncols, "data_rows": len(rows), "bytes": path.stat().st_size}


def build_fig4() -> dict:
    budget_df = pd.read_csv(RESULTS / "budget_coverage_scan.csv")
    pareto_df = pd.read_csv(RESULTS / "pareto_front.csv")
    nsga_df = pd.read_csv(RESULTS / "nsga2_pareto_front.csv")
    nsga_m = pd.read_csv(RESULTS / "nsga2_quality_metrics.csv").iloc[0]
    reps = pd.read_csv(RESULTS / "representative_objectives.csv")
    history = pd.read_csv(RESULTS / "ga_convergence_by_generation.csv")
    ga_runs = pd.read_csv(RESULTS / "ga_multiseed_runs.csv")
    heur_df = pd.read_csv(RESULTS / "heuristic_comparison.csv").iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))

    # (a) MILP预算响应主边界 + MILP帕累托 + NSGA-II四目标前沿 + 4个互不重合代表方案
    ax1.plot(budget_df["annual_cost"], budget_df["covered_tasks"], color="#6E9EC5", lw=1.6, alpha=0.85, label="MILP预算响应主边界")
    front = pareto_df[pareto_df["帕累托非支配"]].sort_values("annual_cost")
    ax1.scatter(front["annual_cost"], front["covered_tasks"], s=34, color="#1F4E79", alpha=0.88, label="MILP 帕累托参考解", zorder=3)
    ax1.scatter(
        nsga_df["annual_cost"],
        nsga_df["covered_tasks"],
        s=26,
        marker="d",
        facecolors="none",
        edgecolors="#7B2CBF",
        linewidths=0.9,
        alpha=0.82,
        label=f"NSGA-II 四目标非支配解({len(nsga_df)}点)",
        zorder=3.5,
    )

    rep_markers = {
        "low_cost_85pct_attainable": ("低成本方案", "#2E7D32", "s", (680, 2010)),
        "mid_risk_compromise": ("中段高风险折中", "#7B2CBF", "D", (1520, 2235)),
        "recommended": ("未治理算法基准", "#C62828", "*", (1900, 2560)),
        "coverage_preferred": ("满覆盖偏好", "#D95F02", "^", (2760, 2560)),
    }
    for exp_key, (label, color, marker, offset) in rep_markers.items():
        r = reps[reps["实验"] == exp_key].iloc[0]
        ax1.scatter([r["annual_cost"]], [r["covered_tasks"]], c=color, marker=marker, s=115 if marker == "*" else 72, zorder=5, edgecolor="white", linewidth=0.6, label=label)
        ax1.annotate(
            f"{label}\n({r['annual_cost']:.0f}万, {r['covered_tasks']:.1f}单)",
            (r["annual_cost"], r["covered_tasks"]),
            xytext=offset,
            textcoords="data",
            fontsize=7.3,
            color=color,
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "none", "alpha": 0.90},
            arrowprops={"arrowstyle": "-", "color": color, "lw": 0.8},
        )
    max_cov = float(budget_df["covered_tasks"].max())
    ax1.axhline(max_cov, ls="--", lw=1.0, color="#64748B", label=f"34站可达覆盖上限（{max_cov:.0f} 单/日）")
    ax1.set_xlim(-80, 3480)
    ax1.set_ylim(-60, 2820)
    ax1.text(
        0.02,
        0.97,
        f"NSGA-II(含站点基尼)指标：\n3D IGD={nsga_m['IGD_3D归一化']:.4f}, 4D HV比={nsga_m['HV比值_4D含基尼']:.3f}\n3D支配：MILP胜{int(nsga_m.get('MILP支配NSGA2解数_3D', 0))} vs NSGA-II胜{int(nsga_m.get('NSGA2支配MILP解数_3D', 0))}",
        transform=ax1.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8F9FA", "edgecolor": "#CBD5E1"},
    )
    ax1.set_xlabel("首年总支出（万元）")
    ax1.set_ylabel("日均覆盖任务量（单/日）")
    ax1.set_title("(a) 成本—覆盖帕累托前沿与四套代表方案定位")
    ax1.legend(loc="lower right", fontsize=7.2)
    ax1.grid(alpha=0.22)

    # (b) 12种子改进整数遗传算法收敛轨迹 vs HiGHS 精确解 vs 贪心基线
    ga_only = history[history["stage"] == "ga"]
    ls_only = history[history["stage"] == "local_search"]
    exact_obj = float(ga_runs["精确目标"].iloc[0])
    heur_obj = float(heur_df["weighted_objective"])
    agg = ga_only.groupby("generation")["best_objective"].agg(["mean", "std"]).reset_index()

    for _, group in ga_only.groupby("seed"):
        ax2.plot(group["generation"], group["best_objective"], lw=0.65, alpha=0.20, color="#4A7BB7")
    ax2.plot(agg["generation"], agg["mean"], lw=1.9, color="#1F4E79", label="改进纯 GA 均值（12 种子）")
    ax2.fill_between(
        agg["generation"],
        agg["mean"] - agg["std"].fillna(0.0),
        agg["mean"] + agg["std"].fillna(0.0),
        color="#1F4E79",
        alpha=0.18,
        label="纯 GA 均值 ± 1 标准差",
    )
    ax2.axhline(heur_obj, ls="-.", lw=1.1, color="#D95F02", label=f"简单贪心基线（{heur_obj:.6f}）")
    ax2.axhline(exact_obj, ls="--", lw=1.2, color="#2E7D32", label=f"HiGHS 精确最优（{exact_obj:.6f}）")
    if not ls_only.empty:
        ls_mean = float(ls_only["best_objective"].mean())
        hit_cnt = int(ga_runs["达到精确最优"].sum())
        ax2.scatter(
            [int(ls_only["generation"].iloc[0])],
            [ls_mean],
            c="#C62828",
            s=52,
            zorder=5,
            label=f"末代局部搜索均值（{ls_mean:.6f}，命中{hit_cnt}/{len(ga_runs)}）",
        )
    ax2.set_xlabel("迭代代数")
    ax2.set_ylabel("规范化加权目标函数值（越小越优）")
    ax2.set_title("(b) 改进混合遗传算法多种子收敛与精确/贪心对照")
    ax2.legend(loc="upper right", fontsize=7.4)
    ax2.grid(alpha=0.22)

    sizes = save_figure(fig, "图4_多目标帕累托与智能算法收敛检验")
    return {"id": "图4", "stem": "图4_多目标帕累托与智能算法收敛检验", "title": "多目标成本—覆盖前沿与改进混合遗传算法收敛对照", "files": sizes}


def build_table5() -> dict:
    reps = pd.read_csv(RESULTS / "representative_objectives.csv")
    struct = pd.read_csv(RESULTS / "structure_scenario_comparison.csv")
    gov = pd.read_csv(RESULTS / "governance_and_shift_sensitivity.csv")
    exact_df = pd.read_csv(RESULTS / "ga_exact_comparison.csv").iloc[0]
    heur_df = pd.read_csv(RESULTS / "heuristic_comparison.csv").iloc[0]
    ga_runs = pd.read_csv(RESULTS / "ga_multiseed_runs.csv")
    nsga_m = pd.read_csv(RESULTS / "nsga2_quality_metrics.csv").iloc[0]
    nsga_pf = pd.read_csv(RESULTS / "nsga2_pareto_front.csv")
    small = pd.read_csv(RESULTS / "small_instance_algorithm_comparison.csv")

    shift_row = gov[gov["实验ID"] == "SHIFT-01"].iloc[0]
    gov35_row = gov[gov["实验ID"] == "GOV-35"].iloc[0]
    final_row = gov[gov["实验ID"] == "SHIFT-GOV-35"].iloc[0]
    nsga_seeds = pd.read_csv(RESULTS / "nsga2_multiseed_metrics.csv")

    def _from_rep(row, label, note_txt):
        return (
            label,
            int(row["active_sites"]),
            int(row["total_units"]),
            float(row["covered_tasks"]),
            float(row["coverage_rate"]),
            float(row["annual_cost"]),
            float(row["tco6"]),
            float(row["labor_equiv"]),
            float(row["high_risk_covered"]),
            float(row["coverage_gini_sites"]),
            float(row["coverage_gini_scenes"]),
            note_txt,
        )

    scheme_specs = [
        _from_rep(reps[reps["实验"] == "low_cost_85pct_attainable"].iloc[0], "低成本折中(low\\_cost)", f"HHI={float(reps[reps['实验'] == 'low_cost_85pct_attainable'].iloc[0]['hhi_product']):.3f}"),
        _from_rep(reps[reps["实验"] == "mid_risk_compromise"].iloc[0], "中段高风险折中(mid\\_risk)", f"HHI={float(reps[reps['实验'] == 'mid_risk_compromise'].iloc[0]['hhi_product']):.3f}"),
        _from_rep(reps[reps["实验"] == "recommended"].iloc[0], "未治理推荐/均衡基准(recommended)", f"与balanced同点,HHI={float(reps[reps['实验'] == 'recommended'].iloc[0]['hhi_product']):.3f}"),
        _from_rep(reps[reps["实验"] == "coverage_preferred"].iloc[0], "满覆盖偏好(coverage)", f"34站满覆盖,HHI={float(reps[reps['实验'] == 'coverage_preferred'].iloc[0]['hhi_product']):.3f}"),
        (
            "对照:仅双班不限份额(SHIFT-01)",
            int(shift_row["启用站数"]),
            int(shift_row["总台数"]),
            float(shift_row["覆盖任务量"]),
            float(shift_row["覆盖率"]),
            float(shift_row["首年总支出"]),
            float(shift_row["六年TCO"]),
            float(shift_row["替代人力"]) if "替代人力" in shift_row else np.nan,
            float(shift_row["高风险覆盖"]),
            float(shift_row["站点基尼"]) if "站点基尼" in shift_row else np.nan,
            np.nan,
            f"相对未治理基准{float(shift_row['相对推荐首年成本变化']):+.1f}万",
        ),
        (
            "对照:仅份额$\\le$35\\%的单班(GOV-35)",
            int(gov35_row["启用站数"]),
            int(gov35_row["总台数"]),
            float(gov35_row["覆盖任务量"]),
            float(gov35_row["覆盖率"]),
            float(gov35_row["首年总支出"]),
            float(gov35_row["六年TCO"]),
            float(gov35_row["替代人力"]) if "替代人力" in gov35_row else np.nan,
            float(gov35_row["高风险覆盖"]),
            float(gov35_row["站点基尼"]) if "站点基尼" in gov35_row else np.nan,
            np.nan,
            f"单班对照,HHI={float(gov35_row['产品HHI']):.3f}",
        ),
        (
            "最终:双班且份额$\\le$35\\%",
            int(final_row["启用站数"]),
            int(final_row["总台数"]),
            float(final_row["覆盖任务量"]),
            float(final_row["覆盖率"]),
            float(final_row["首年总支出"]),
            float(final_row["六年TCO"]),
            float(final_row["替代人力"]) if "替代人力" in final_row else np.nan,
            float(final_row["高风险覆盖"]),
            float(final_row["站点基尼"]) if "站点基尼" in final_row else np.nan,
            np.nan,
            f"HHI={float(final_row['产品HHI']):.3f}/{float(final_row['厂商HHI']):.3f}",
        ),
        _from_rep(struct[struct["结构情景"] == "产品升级_硬全覆盖"].iloc[0], "反事实:全性能升级全覆盖", "36站100\\%硬全覆盖"),
        _from_rep(struct[struct["结构情景"] == "产品升级_共享调度_硬全覆盖"].iloc[0], "反事实:升级+7场景共享调度", "含转运125.4万/年"),
    ]
    csv_rows = []
    tex_rows = []
    for label, ast, tun, cov, crate, ann, tco, lab, hrisk, g_site, g_scene, note_txt in scheme_specs:
        csv_rows.append({
            "分组": "代表与敏感/结构情景",
            "方案/算法": label.replace("\\_", "_").replace("\\%", "%"),
            "启用站/台数": f"{ast}站/{tun}台",
            "覆盖任务量(单/日)": round(cov, 1),
            "覆盖率(%)": round(crate * 100, 2),
            "首年总支出(万元)": round(ann, 3),
            "六年TCO(万元)": round(tco, 3),
            "替代人力(人)": round(lab, 1) if not np.isnan(lab) else np.nan,
            "高风险R4/R5覆盖": round(hrisk, 1),
            "站点基尼": round(g_site, 4) if not np.isnan(g_site) else np.nan,
            "场景基尼": round(g_scene, 4) if not np.isnan(g_scene) else np.nan,
            "备注/精确间隙": str(note_txt).replace("\\%", "%"),
        })
        lab_str = f"{lab:.1f}" if not np.isnan(lab) else "---"
        tex_rows.append([
            label,
            f"{ast}/{tun}",
            f"{cov:.1f} ({crate*100:.2f}\\%)",
            f"{ann:.3f}",
            f"{tco:.3f}",
            lab_str,
            f"{hrisk:.0f}",
            note_txt,
        ])

    tex_rows.append(["\\midrule"])

    exact_obj = float(exact_df["weighted_objective"])
    hit_cnt = int(ga_runs["达到精确最优"].sum())
    pure_hit_cnt = int(ga_runs["纯GA达到精确最优"].sum())
    nsga_rep = nsga_pf.iloc[int((nsga_pf["covered_tasks"] - 2413.4).abs().idxmin())]
    algo_specs = [
        ("HiGHS 精确 MILP(186弧)", exact_df["active_sites"], exact_df["total_units"], exact_df["covered_tasks"], exact_df["coverage_rate"], exact_df["annual_cost"], exact_df["tco6"], exact_df["labor_equiv"], exact_df["high_risk_covered"], exact_df["coverage_gini_sites"], exact_df["coverage_gini_scenes"], f"精确最优({float(exact_df['seconds']):.3f}s)"),
        (f"改进纯 GA(均值,{len(ga_runs)}种子)", ga_runs["pure_ga_active_sites"].mean(), ga_runs["pure_ga_total_units"].mean(), ga_runs["pure_ga_covered_tasks"].mean(), ga_runs["pure_ga_coverage_rate"].mean(), ga_runs["pure_ga_annual_cost"].mean(), ga_runs["pure_ga_tco6"].mean(), ga_runs["pure_ga_labor_equiv"].mean(), ga_runs["pure_ga_high_risk_covered"].mean(), ga_runs["pure_ga_coverage_gini_sites"].mean(), ga_runs["pure_ga_coverage_gini_scenes"].mean(), f"纯GA命中{pure_hit_cnt}/{len(ga_runs)},隙{float((ga_runs['纯GA绝对间隙'] / abs(exact_obj)).mean())*100:.4f}\\%"),
        (f"改进混合 GA+LS(均值,{len(ga_runs)}种子)", ga_runs["active_sites"].mean(), ga_runs["total_units"].mean(), ga_runs["covered_tasks"].mean(), ga_runs["coverage_rate"].mean(), ga_runs["annual_cost"].mean(), ga_runs["tco6"].mean(), ga_runs["labor_equiv"].mean(), ga_runs["high_risk_covered"].mean(), ga_runs["coverage_gini_sites"].mean(), ga_runs["coverage_gini_scenes"].mean(), f"命中{hit_cnt}/{len(ga_runs)},相对间隙{float(ga_runs['相对间隙'].mean())*100:.4f}\\%"),
        (f"NSGA-II 四目标(主种子前沿)", nsga_rep["active_sites"], nsga_rep["total_units"], nsga_rep["covered_tasks"], nsga_rep["coverage_rate"], nsga_rep["annual_cost"], nsga_rep["tco6"], nsga_rep["labor_equiv"], nsga_rep["high_risk_covered"], nsga_rep["coverage_gini_sites"], nsga_rep["coverage_gini_scenes"], f"IGD[{float(nsga_seeds['IGD_3D归一化'].min()):.3f},{float(nsga_seeds['IGD_3D归一化'].max()):.3f}]"),
        ("简单逐台贪心基线", heur_df["active_sites"], heur_df["total_units"], heur_df["covered_tasks"], heur_df["coverage_rate"], heur_df["annual_cost"], heur_df["tco6"], heur_df["labor_equiv"], heur_df["high_risk_covered"], heur_df["coverage_gini_sites"], heur_df["coverage_gini_scenes"], f"间隙{float(heur_df['weighted_objective'] - exact_obj):.6f}"),
    ]
    for label, ast, tun, cov, crate, ann, tco, lab, hrisk, g_site, g_scene, note_str in algo_specs:
        csv_rows.append({
            "分组": "算法对照(同一推荐目标/多目标)",
            "方案/算法": label,
            "启用站/台数": f"{ast:.1f}站/{tun:.1f}台",
            "覆盖任务量(单/日)": round(float(cov), 1),
            "覆盖率(%)": round(float(crate) * 100, 2),
            "首年总支出(万元)": round(float(ann), 3),
            "六年TCO(万元)": round(float(tco), 3),
            "替代人力(人)": round(float(lab), 1),
            "高风险R4/R5覆盖": round(float(hrisk), 1),
            "站点基尼": round(float(g_site), 4),
            "场景基尼": round(float(g_scene), 4),
            "备注/精确间隙": note_str.replace("\\%", "%"),
        })
        tex_rows.append([
            label,
            f"{ast:.0f}/{tun:.0f}",
            f"{float(cov):.1f} ({float(crate)*100:.2f}\\%)",
            f"{float(ann):.3f}",
            f"{float(tco):.3f}",
            f"{float(lab):.1f}",
            f"{float(hrisk):.0f}",
            note_str,
        ])

    csv_path = PAPER / "表5_代表性折中方案与算法性能对照.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False, encoding="utf-8-sig")

    small_gap = float(small["与穷举绝对间隙"].abs().max())
    tex_info = write_booktabs_tex(
        PAPER / "表5_代表性折中方案与算法性能对照.tex",
        "lrcrrrrl",
        ["方案/算法名称", "站/台数", "日覆盖量(覆盖率)", "首年支出(万)", "六年TCO(万)", "替代人力", "高风险覆盖", "特征/精确间隙"],
        tex_rows,
        note=(
            "注：基准硬全覆盖不可行（S008/S030 无合法产品）。正式推荐同时要求可部署的24小时站至少2台，且单品与单厂商占比不超过35\\%。"
            "仅双班、仅份额上限和未治理推荐都是对照。NSGA-II备注给出多种子三维IGD区间，不把单个种子的前沿点写成跨环境常数；"
            f"512点小规模测试中间隙={small_gap:.1e}。"
        ),
    )
    return {"id": "表5", "stem": "表5_代表性折中方案与算法性能对照", "csv_bytes": csv_path.stat().st_size, **tex_info}


def build_table6() -> dict:
    # 表6呈现正式采购建议（双班 + 份额上限）。
    alloc = pd.read_csv(RESULTS / "representative_solutions" / "final_recommended_采购分配明细.csv")
    prod_summary = pd.read_csv(RESULTS / "representative_solutions" / "final_recommended_采购汇总.csv")
    summ = pd.read_csv(RESULTS / "representative_solutions" / "final_recommended_成本覆盖摘要.csv").iloc[0]
    alloc = alloc.assign(产品有效产能=alloc["单台有效产能"] * alloc["采购台数"])
    by_prod = alloc.groupby("产品编号", as_index=False).agg(
        部署站点数=("站点编号", "nunique"),
        涉及场景=("场景类别", lambda x: "、".join(dict.fromkeys(x.astype(str)))),
        有效产能合计=("产品有效产能", "sum"),
        补贴后采购=("补贴后采购支出", "sum"),
        首年运维=("首年运维与电费", "sum"),
        六年TCO=("六年TCO_不含站点充电分摊", "sum"),
    )
    merged = prod_summary.merge(by_prod, on="产品编号", how="left")
    csv_rows, tex_rows = [], []
    for r in merged.itertuples(index=False):
        share = float(r.采购台数) / float(summ["total_units"])
        share_txt = f"{share:.1%}"
        csv_rows.append({
            "产品编号": r.产品编号, "型号与机型": f"{r.产品型号}({r.机型类别})",
            "采购台数": int(r.采购台数), "部署站点数": int(r.部署站点数), "涉及场景": r.涉及场景,
            "有效产能合计": round(float(r.有效产能合计), 2),
            "补贴后采购(万元)": round(float(r.补贴后采购), 2),
            "首年运维(万元)": round(float(r.首年运维), 3),
            "六年TCO(万元)": round(float(r.六年TCO), 3), "采购台数占比": share_txt,
        })
        tex_rows.append([
            f"{r.产品编号}({r.机型类别})", str(int(r.采购台数)),
            f"{r.涉及场景}({int(r.部署站点数)}站)", f"{float(r.有效产能合计):.1f}",
            f"{float(r.补贴后采购):.2f}", f"{float(r.首年运维):.3f}",
            f"{float(r.六年TCO):.3f}", share_txt.replace("%", "\\%"),
        ])
    infra_cost = float(summ["station_cost"] + summ["charger_cost"])
    tex_rows.append(["\\midrule"])
    tex_rows.append([
        "全网合计(双班+份额上限)", str(int(summ["total_units"])),
        f"启用{int(summ['active_sites'])}站/{int(summ['total_chargers'])}桩(配套{infra_cost:.0f}万)",
        f"覆盖{summ['covered_tasks']:.1f}/2467", f"{float(summ['net_purchase']):.2f}",
        f"{float(summ['first_om']):.3f}", f"{float(summ['tco6']):.3f}",
        f"首年总支出{float(summ['annual_cost']):.3f}万",
    ])
    csv_path = PAPER / "表6_推荐采购分配方案汇总与抗断供检验.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    base_cost = float(pd.read_csv(RESULTS / "representative_solutions" / "recommended_成本覆盖摘要.csv").iloc[0]["annual_cost"])
    delta = float(summ["annual_cost"]) - base_cost
    note = (
        "注：本表为正式推荐，可部署的24小时站启用后至少2台，且单一产品与单一厂商台数占比均不超过35\\%。"
        "站间具体搭配在近价产品之间可以有等价替换，对外锁定的是台数结构、覆盖和支出。"
        f"各行六年TCO不含站点改造与充电桩合计 {infra_cost:.1f} 万元（全网合计含该配套）。"
        f"相对未治理单班基准，首年支出变化 {delta:+.3f} 万元，覆盖 {float(summ['covered_tasks']):.1f} 单/日，"
        f"产品/厂商HHI分别为{float(summ['hhi_product']):.3f}/{float(summ['hhi_manufacturer']):.3f}。"
    )
    tex_info = write_booktabs_tex(
        PAPER / "表6_推荐采购分配方案汇总与抗断供检验.tex", "lrlrrrrl",
        ["产品(机型)", "台数", "部署场景(站数)", "有效产能", "净采购(万)", "首年运维(万)", "六年TCO(万)", "台数占比"],
        tex_rows, note=note,
    )
    return {"id": "表6", "stem": "表6_推荐采购分配方案汇总与抗断供检验", "csv_bytes": csv_path.stat().st_size, **tex_info}

def build_all() -> dict:
    setup_style()
    clean_paper_dir()
    fig4 = build_fig4()
    tab5 = build_table5()
    tab6 = build_table6()
    manifest = {
        "problem": "问题三",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_results_dir": str(RESULTS.relative_to(Q3_DIR.parent)),
        "figures": [fig4],
        "tables": [tab5, tab6],
    }
    (PAPER / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    out = build_all()
    print(json.dumps(out, ensure_ascii=False, indent=2))
