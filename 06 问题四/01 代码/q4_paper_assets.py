#!/usr/bin/env python3
"""问题四论文专用中文制图与三线表脚本（纯读 02 结果/，秒级复现）。

本脚本负责输出问题四的 1 图 2 表至 ``06 问题四/03 论文使用的图和表/``（全论文图表：Q1 图1/图2/图2b/表1-2, Q2 图3/表3-4, Q3 图4/表5-6, Q4 图5/表7-8）：
- 图5_灵敏度压力跨期滚动与政策解锁综合分析.(png|pdf|svg)
- 表7_压力稳健性与2027至2029分阶段滚动采购明细.(tex|csv)
- 表8_政策杠杆反事实量化效果与五条政策建议证据链.(tex|csv)
- manifest.json
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.getLogger("fontTools").setLevel(logging.WARNING)

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from q4_core import MAX_REACHABLE_COVERAGE, PAPER_DIR, RESULT_ROOT, TOTAL_DEMAND  # noqa: E402

SR_DIR = RESULT_ROOT / "stress_robustness"
DT_DIR = RESULT_ROOT / "dynamic_timing"
PE_DIR = RESULT_ROOT / "policy_evidence"

CJK_FONTS = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "Heiti SC", "Hiragino Sans GB", "Arial Unicode MS", "SimHei", "DejaVu Sans"]


def setup_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": CJK_FONTS,
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.facecolor": "white",
    })


def clean_paper_dir() -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    for item in PAPER_DIR.iterdir():
        if item.is_file() and item.name != ".gitkeep":
            item.unlink()


def save_figure(fig: plt.Figure, stem: str) -> dict[str, int]:
    fig.tight_layout()
    sizes: dict[str, int] = {}
    for ext, kw in [("png", {"dpi": 300}), ("pdf", {}), ("svg", {})]:
        out = PAPER_DIR / f"{stem}.{ext}"
        fig.savefig(out, bbox_inches="tight", **kw)
        sizes[ext] = out.stat().st_size
    plt.close(fig)
    return sizes


def write_booktabs_tex(path: Path, col_spec: str, headers: list[str], rows: list[list[str]], note: str | None = None) -> dict[str, Any]:
    ncols = len(headers)
    spec_cols = sum(1 for ch in re.sub(r"\{[^}]*\}", "", col_spec) if ch in "lcrp")
    assert spec_cols == ncols, f"列定义 {col_spec}({spec_cols}) != 表头列数 {ncols}"
    lines = [
        f"\\begin{{tabular}}{{{col_spec}}}",
        "  \\toprule",
        "  " + " & ".join(headers) + r" \\",
        "  \\midrule",
    ]
    for row in rows:
        if len(row) == 1 and row[0].startswith("\\midrule"):
            lines.append("  \\midrule")
            continue
        assert len(row) == ncols, f"行 {row} 列数 {len(row)} != {ncols}"
        lines.append("  " + " & ".join(row) + r" \\")
    if note:
        lines.append("  \\midrule")
        lines.append(f"  \\multicolumn{{{ncols}}}{{l}}{{{note}}} \\\\")
    lines.extend(["  \\bottomrule", "\\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"tex_file": path.name, "cols": ncols, "data_rows": len(rows), "bytes": path.stat().st_size}


def build_fig5() -> dict[str, Any]:
    """图5：2×2 高密度综合图（灵敏度与失效边界 / 紧预算分阶段滚动 / 等待价值分解 / 需求vs供给解锁）。"""
    price_df = pd.read_csv(SR_DIR / "scan_uniform_price.csv")
    rob_grid = pd.read_csv(SR_DIR / "robustness_grid.csv")
    df4_y = pd.read_csv(DT_DIR / "q4_4_基准方案_逐年明细.csv")
    df6_dec = pd.read_csv(DT_DIR / "q4_6_等待价值分解.csv")
    fr_df = pd.read_csv(PE_DIR / "q4_10_需求侧_额度覆盖前沿.csv")
    sup_df = pd.read_csv(PE_DIR / "q4_10_供给侧_技术维度.csv")

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13.6, 8.8))

    # (a) 固定原方案在任务增长下的底线缺口 & 单价核心区间（叠加双角度稳健对照）
    for sch, col, lbl in [
        ("low_cost", "#2E7D32", "低成本方案 (23台)"),
        ("recommended", "#C62828", "正式推荐(双班+35%)"),
        ("coverage_preferred", "#1565C0", "满覆盖偏好方案 (37台)"),
    ]:
        sub_t = rob_grid[(rob_grid["scan_param"] == "任务量系数") & (rob_grid["scheme"] == sch) & (rob_grid["mode"] == "fixed")].sort_values("scan_val")
        ax1.plot(sub_t["scan_val"], sub_t["gap_vs_floor"], color=col, lw=2.0, label=lbl)
    ax1.axvspan(0.80, 1.20, color="#FFF3E0", alpha=0.50, label="任务量 ±20% 区间")
    p_up = price_df[np.isclose(price_df["value"], 1.15)].iloc[0]
    p_dn = price_df[np.isclose(price_df["value"], 0.85)].iloc[0]
    ax1.text(0.72, max(1.0, ax1.get_ylim()[1] * 0.72),
             f"单价 ±15% 固定推荐支出:\n{p_dn['fixed_recommended_annual']:.0f}—{p_up['fixed_recommended_annual']:.0f} 万元",
             fontsize=7.8, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BDBDBD", alpha=0.9))
    ax1.set_title("(a) 灵敏度与固定原方案任务底线失效边界")
    ax1.set_xlabel("任务量系数")
    ax1.set_ylabel("低于各自覆盖底线缺口 (单/日)")
    ax1.legend(loc="upper left")

    # (b) 与表7下半部同一套正式滚动口径
    colors = {
        "正式滚动_双班35%_g8%_人工上涨": "#1565C0",
        "对照_2027一次买齐正式方案": "#8D6E63",
        "紧预算滚动_1200万_同一规则": "#F57C00",
    }
    sub5 = df4_y if "方案" in df4_y.columns else df5_y
    for st, col in colors.items():
        s = sub5[sub5["方案"] == st].sort_values("年份")
        if s.empty:
            continue
        ax2.plot(s["年份"], s["有效覆盖"], marker="o", lw=2.0, color=col, label=st.replace("_", " "))
    ax2.set_title("(b) 表7同一口径：双班+35%，人工上涨，需求年增8%")
    ax2.set_xticks([2027, 2028, 2029])
    ax2.set_ylabel("有效覆盖任务量 (单/日)")
    ax2.legend()

    # (c) 技术降价强度 theta 下的等待价值分解 (phi=1.0, g=0.0)
    sub6 = df6_dec[(np.isclose(df6_dec["phi"], 1.0)) & (np.isclose(df6_dec["g"], 0.0)) & (df6_dec["pair"] == "front_vs_wait")].sort_values("theta")
    ax3.plot(sub6["theta"], sub6["dC_等待降价收益"], marker="o", color="#2E7D32", lw=2.0, label="等待降价成本节约 ΔC")
    ax3.plot(sub6["theta"], sub6["dB_提前覆盖收益"], marker="s", color="#C62828", lw=2.0, label="提前覆盖人力收益 ΔB")
    ax3.plot(sub6["theta"], sub6["净等待价值"], marker="^", color="#1565C0", ls="--", lw=2.0, label="净等待价值 (ΔC-ΔB)")
    ax3.axhline(0.0, color="#616161", lw=1.0)
    ax3.set_title("(c) 采购时机权衡：等待降价收益 vs 提前覆盖收益")
    ax3.set_xlabel("技术降价强度 θ（基准 θ=1.0）")
    ax3.set_ylabel("现值金额 (万元)")
    ax3.legend(loc="center left", bbox_to_anchor=(0.02, 0.62), fontsize=7.8)

    # (d) 需求侧年度额度覆盖前沿 vs 供给侧 CF2/CF7 技术解锁突破
    f_ok = fr_df[fr_df["可行"]].sort_values("年度额度")
    ax4.plot(f_ok["年度额度"], f_ok["覆盖2029"], marker="o", color="#1565C0", lw=2.0, label="需求侧年度额度前沿")
    ax4.axhline(MAX_REACHABLE_COVERAGE, color="#757575", ls="--", lw=1.2, label=f"需求侧可达上限 ({MAX_REACHABLE_COVERAGE:.0f})")
    ax4.axhline(TOTAL_DEMAND, color="#C62828", ls=":", lw=1.3, label=f"全站总需求 ({TOTAL_DEMAND:.0f})")
    cf2_cov = float(sup_df[sup_df["方案ID"] == "P-SCF2"]["覆盖2029"].iloc[0])
    cf7_cov = float(sup_df[sup_df["方案ID"] == "P-SCF7"]["覆盖2029"].iloc[0])
    ax4.scatter([4000, 4000], [cf2_cov, cf7_cov], color=["#F57C00", "#2E7D32"], s=65, zorder=5)
    ax4.annotate(f"精度突破解锁 S008 ({cf2_cov:.0f})", (4000, cf2_cov), xytext=(2150, cf2_cov - 310),
                 arrowprops=dict(arrowstyle="->", color="#F57C00"), fontsize=7.8,
                 bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.88})
    ax4.annotate(f"非安全组合全达标解锁 ({cf7_cov:.0f})", (4000, cf7_cov), xytext=(2050, cf7_cov - 165),
                 arrowprops=dict(arrowstyle="->", color="#2E7D32"), fontsize=7.8,
                 bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.88})
    ax4.set_ylim(float(f_ok["覆盖2029"].min()) - 80, TOTAL_DEMAND + 120)
    ax4.set_title("(d) 需求侧资金饱和与供给侧技术解锁对照")
    ax4.set_xlabel("年度预算额度 (万元/年)")
    ax4.set_ylabel("2029 有效覆盖 (单/日)")
    ax4.legend(loc="lower right")

    sizes = save_figure(fig, "图5_灵敏度压力跨期滚动与政策解锁综合分析")
    return {"id": "图5", "stem": "图5_灵敏度压力跨期滚动与政策解锁综合分析",
            "title": "参数灵敏度、联合压力边界、跨期滚动与政策解锁综合分析", "files": sizes}


def _tex_escape(text: str) -> str:
    """安全转义 XeLaTeX 特殊字符与常用数学符号（避免重复转义）。"""
    s = str(text)
    s = re.sub(r"(?<!\\)%", r"\\%", s)
    s = re.sub(r"(?<!\\)_", r"\\_", s)
    s = s.replace("<=", r"$\le$").replace(">=", r"$\ge$")
    s = s.replace("≤", r"$\le$").replace("≥", r"$\ge$")
    s = s.replace("->", r"$\to$").replace("→", r"$\to$")
    s = s.replace("±", r"$\pm$").replace("×", r"$\times$")
    s = s.replace("φ", r"$\varphi$").replace("κ", r"$\kappa$").replace("σ", r"$\sigma$")
    return s


def build_tables() -> list[dict[str, Any]]:
    tables_meta: list[dict[str, Any]] = []

    # 表7：上下合并“压力稳健性情景对比 + 2027—2029 分阶段滚动采购逐年明细”
    rob_det = pd.read_csv(SR_DIR / "robustness_deterministic.csv")
    sp_df = pd.read_csv(SR_DIR / "single_point_analysis.csv")
    df4_y = pd.read_csv(DT_DIR / "q4_4_基准方案_逐年明细.csv")

    headers7 = ["板块/情景口径", "时间/对比维度", "覆盖(单/日)", "支出/成本(万)", "固定/净采购", "重优化/结转", "结构/过期", "综合判定"]
    t7_rows: list[list[str]] = []

    pick_sids = ["S00_nominal", "S01_price_up15", "S03_task_up20", "S08_sub_2029", "S09_cap_85", "S12_budget_2800", "C01_mid_stress", "C02_severe_stress"]
    for sid in pick_sids:
        sub = rob_det[rob_det["sid"] == sid]
        fx_rec = sub[(sub["scheme"] == "recommended") & (sub["mode"] == "fixed")].iloc[0]
        ro_rec = sub[(sub["scheme"] == "recommended") & (sub["mode"] == "reopt")].iloc[0]
        fx_low = sub[(sub["scheme"] == "low_cost") & (sub["mode"] == "fixed")].iloc[0]
        rec_ok = "稳健通过" if (fx_rec["feasible"] and not fx_rec["cov_fail"]) else "固定失效"
        low_ok = "低成本通过" if (fx_low["feasible"] and not fx_low["cov_fail"]) else "低成本失效"
        if not ro_rec["feasible"]:
            ro_status = "重优:不可行"
        elif ro_rec["cov_fail"]:
            ro_status = "重优:覆盖不足"
        else:
            ro_status = "重优:达标"
        t7_rows.append([
            sid,
            str(fx_rec["note"]),
            f"{fx_rec['covered_tasks']:.1f}→{ro_rec['covered_tasks']:.1f}",
            f"{fx_rec['annual_cost']:.1f}→{ro_rec['annual_cost']:.1f}",
            rec_ok,
            f"L1变动{int(ro_rec['l1_vs_nominal'])}台",
            ro_status,
            low_ok,
        ])
    for _, r in sp_df.iterrows():
        t7_rows.append([
            f"全情景({r['scheme']})",
            f"{int(r['total_scenarios'])}情景",
            f"最坏缺口{r['worst_fixed_gap_vs_floor']:.1f}",
            f"最坏超支{r['worst_fixed_over_budget']:.1f}",
            f"固定未通过{r['fixed_fail_rate']*100:.1f}%",
            f"重优未通过{r['reopt_fail_rate']*100:.1f}%",
            f"未变{r['reopt_structure_unchanged_rate']*100:.1f}%",
            "单点脆弱" if r["scheme"] == "low_cost" else ("正式方案压力更高" if r["scheme"] == "recommended" else "满覆盖对照"),
        ])

    t7_rows.append([r"\midrule"])
    for _, r in df4_y.iterrows():
        t7_rows.append([
            str(r["方案"]),
            f"{int(r['年份'])}年({int(r['当年采购台数'])}/{int(r['期末存量台数'])}台)",
            f"{r['有效覆盖']:.1f}({r['覆盖率']*100:.1f}%)",
            f"{r['当年现金支出']:.2f}",
            f"净购{r['净采购支出']:.2f}",
            f"结转{r['结转流出']:.2f}",
            (f"预备金{r['过期额度']:.2f}" if str(r["方案"]).startswith("正式滚动") else f"过期{r['过期额度']:.2f}"),
            "近期部署" if int(r["年份"]) <= 2028 else "远期收官",
        ])

    pd.DataFrame([r for r in t7_rows if len(r) == 8], columns=headers7).to_csv(
        PAPER_DIR / "表7_压力稳健性与2027至2029分阶段滚动采购明细.csv", index=False, encoding="utf-8-sig"
    )
    t7_tex_rows = [
        r if (len(r) == 1 and r[0].startswith(r"\midrule")) else [_tex_escape(c) for c in r]
        for r in t7_rows
    ]
    m7 = write_booktabs_tex(
        PAPER_DIR / "表7_压力稳健性与2027至2029分阶段滚动采购明细.tex",
        "llrrrrrl",
        [_tex_escape(h) for h in headers7],
        t7_tex_rows,
        note=_tex_escape("注：上半部对比正式推荐（双班且份额不超过35%）与重优化。情景未通过率只是既定情景集合中的比例。下半部与图5(b)是同一套正式滚动：人工系数1.08/1.17，需求年增8%。正式滚动行的预备金是按每年4000建议额度算下来没用完的部分，基准方案把它留给备机已购之后的技术攻关和需求上修，不把它写成方案失效。"),
    )
    tables_meta.append({"id": "表7", "stem": "表7_压力稳健性与2027至2029分阶段滚动采购明细", **m7})

    # 表8：五条政策建议量化证据链
    adv_df = pd.read_csv(PE_DIR / "q4_10_政策建议证据链.csv")
    headers8 = ["编号", "政策建议", "计算证据", "作用机制与政策动作", "预期影响与适用边界"]
    t8_rows = []
    for _, r in adv_df.iterrows():
        t8_rows.append([
            str(r["建议编号"]),
            str(r["建议标题"]),
            str(r["计算证据"]),
            f"{r['作用机制']} {r['政策动作']}",
            f"{r['预期影响与代价']}（{r['适用边界与证据强度']}）",
        ])
    adv_df.to_csv(PAPER_DIR / "表8_政策杠杆反事实量化效果与五条政策建议证据链.csv", index=False, encoding="utf-8-sig")
    t8_tex_rows = [[_tex_escape(c) for c in r] for r in t8_rows]
    m8 = write_booktabs_tex(
        PAPER_DIR / "表8_政策杠杆反事实量化效果与五条政策建议证据链.tex",
        "lp{2.4cm}p{4.1cm}p{4.1cm}p{3.4cm}",
        [_tex_escape(h) for h in headers8],
        t8_tex_rows,
        note=_tex_escape("注：以上五条政策建议均由问题四跨期反事实与供给侧模拟数值证据支撑，不含无实验依据的口号式建议；模拟结果用于既定假设下的方案比较，不替代现实统计实证。"),
    )
    tables_meta.append({"id": "表8", "stem": "表8_政策杠杆反事实量化效果与五条政策建议证据链", **m8})

    return tables_meta


def build_paper_assets() -> dict[str, Any]:
    t0 = time.perf_counter()
    setup_style()
    clean_paper_dir()
    figs = [build_fig5()]
    tabs = build_tables()
    manifest = {
        "problem": "问题四",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "source_results_dir": "06 问题四/02 结果",
        "figures": figs,
        "tables": tabs,
    }
    (PAPER_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = build_paper_assets()
    print(json.dumps(m, ensure_ascii=False, indent=2))
