#!/usr/bin/env python3
"""问题二论文专用中文制图与制表脚本（纯读 02 结果/，秒级复现）。

输出至 04 问题二/03 论文使用的图和表/：
- 图3_多模型评价前15与权重扰动稳定性.(png|pdf|svg)
- 表3_候选产品评价指标体系与组合权重.(tex|csv)
- 表4_全局前15名短名单与权重扰动稳定性.(tex|csv)
- manifest.json
并更新 04 问题二/02 结果/图件质检/paper_assets_audit.json。
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
Q2_DIR = CODE_DIR.parent
RESULTS = Q2_DIR / "02 结果"
PAPER = Q2_DIR / "03 论文使用的图和表"
QA_DIR = RESULTS / "图件质检"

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


def build_fig3() -> dict:
    baseline = pd.read_csv(RESULTS / "基准48款统一排序.csv")
    robust = pd.read_csv(RESULTS / "稳健核心条件推荐与模型敏感清单.csv")
    rand = pd.read_csv(RESULTS / "随机权重排名区间与前15概率.csv")
    model_corr = pd.read_csv(RESULTS / "基准模型秩相关.csv", index_col=0)

    merged = (
        baseline.merge(robust[["product_id", "recommendation_class", "cross_config_top15_share"]], on="product_id", how="left")
        .merge(rand[["product_id", "top15_probability", "random_rank_q05", "random_rank_median", "random_rank_q95"]], on="product_id", how="left")
    )
    short = merged.loc[merged["deployable_site_count"] > 0].sort_values("unified_score", ascending=True).reset_index(drop=True)
    full_cond = int((robust["recommendation_class"] == "条件性推荐").sum())

    cls_colors = {"稳健核心": "#1F4E79", "模型敏感": "#C56B4A", "条件性推荐": "#2E7D32", "常规备选": "#8D99AE"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.6))

    y1 = np.arange(len(short))
    colors1 = [cls_colors.get(c, "#1F4E79") for c in short["recommendation_class"]]
    bars = ax1.barh(y1, short["unified_score"], color=colors1, alpha=0.92)
    for bar, r in zip(bars, short.itertuples(index=False)):
        ax1.text(r.unified_score + 0.8, bar.get_y() + bar.get_height() / 2, f"{r.unified_score:.2f}（{r.recommendation_class}）", va="center", fontsize=7.8)
    ax1.set_yticks(y1, [f"#{int(r.unified_rank)} {r.product_id}({int(r.deployable_site_count)}站)" for r in short.itertuples(index=False)])
    ax1.set_xlim(0, 168)
    ax1.set_xlabel("样本内相对集成指数（0—100）")
    ax1.set_title("(a) 可部署采购短名单（全库条件性推荐另计）")
    for cls in [c for c in ["稳健核心", "条件性推荐", "模型敏感", "常规备选"] if (short["recommendation_class"] == c).any()]:
        cnt = int((short["recommendation_class"] == cls).sum())
        ax1.barh([], [], color=cls_colors[cls], label=f"短名单内{cls}（{cnt}款）")
    ax1.barh([], [], color="none", label=f"全库条件性推荐（{full_cond}款）")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
    ax1.grid(axis="x", alpha=0.22)

    top20 = merged.nsmallest(20, "unified_rank").sort_values("unified_rank", ascending=False).reset_index(drop=True)
    y2 = np.arange(len(top20))
    colors2 = ["#1F4E79" if p >= 0.8 else "#6E9EC5" if p >= 0.3 else "#CBD5E1" for p in top20["top15_probability"]]
    ax2.barh(y2, top20["top15_probability"] * 100, color=colors2, alpha=0.9)
    ax2.axvline(80.0, color="#C56B4A", ls="--", lw=1.2, label="稳健核心阈值（80%）")
    for idx, r in top20.iterrows():
        prob_pct = r["top15_probability"] * 100.0
        q_lo = int(math.floor(float(r["random_rank_q05"])))
        q_hi = int(math.ceil(float(r["random_rank_q95"])))
        if 64.0 <= prob_pct < 80.0:
            x_txt, ha = max(prob_pct - 2.0, 2.0), "right"
            txt_color = "#FFFFFF" if prob_pct >= 45.0 else "#334155"
        elif 80.0 <= prob_pct <= 86.0:
            x_txt, ha, txt_color = prob_pct + 2.0, "left", "#334155"
        else:
            x_txt, ha, txt_color = prob_pct + 1.5, "left", "#334155"
        ax2.text(
            x_txt,
            idx,
            f"排名[{q_lo}–{q_hi}]",
            va="center",
            ha=ha,
            fontsize=7.3,
            color=txt_color,
            bbox={"boxstyle": "square,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.85} if txt_color != "#FFFFFF" else None,
        )
    ax2.set_yticks(y2, [f"#{int(r.unified_rank)} {r.product_id}({r.model_code})" for r in top20.itertuples(index=False)])
    ax2.set_xlim(0, 124)
    ax2.set_xlabel("2000次随机权重前15入选概率（%）及90%名次区间")
    corr_vals = model_corr.to_numpy()[~np.eye(len(model_corr), dtype=bool)]
    ax2.set_title(f"(b) 短名单权重扰动稳定性（模型间秩相关 {corr_vals.min():.3f}—{corr_vals.max():.3f}）")
    ax2.legend(loc="lower right")
    ax2.grid(axis="x", alpha=0.22)

    sizes = save_figure(fig, "图3_多模型评价前15与权重扰动稳定性")
    return {"id": "图3", "stem": "图3_多模型评价前15与权重扰动稳定性", "title": "全局前15名评价得分与随机权重稳定性", "files": sizes}


def build_table3() -> dict:
    wdf = pd.read_csv(RESULTS / "基准权重方案.csv")
    dir_map = {"benefit": "正向(+)", "cost": "负向(-)"}
    csv_rows = []
    tex_rows = []
    for r in wdf.itertuples(index=False):
        direction = dir_map.get(str(r.direction), str(r.direction))
        unit = str(r.unit).replace("—", "-").replace("%", "\\%")
        csv_rows.append({
            "指标维度": r.cluster,
            "指标中文名": r.indicator_cn,
            "方向": direction,
            "单位": r.unit,
            "数据来源": r.source,
            "透明规则权重(%)": round(float(r.transparent) * 100, 2),
            "熵权(%)": round(float(r.entropy) * 100, 2),
            "CRITIC权重(%)": round(float(r.CRITIC) * 100, 2),
            "组合权重(%)": round(float(r.combination) * 100, 2),
        })
        tex_rows.append([
            str(r.cluster),
            str(r.indicator_cn).replace("%", r"\%"),
            direction,
            unit,
            str(r.source),
            f"{float(r.transparent)*100:.2f}\\%",
            f"{float(r.entropy)*100:.2f}\\%",
            f"{float(r.CRITIC)*100:.2f}\\%",
            f"{float(r.combination)*100:.2f}\\%",
        ])

    cluster_sum = wdf.groupby("cluster", sort=False)["combination"].sum()
    cluster_note = "、".join(f"{k}{v*100:.1f}\\%" for k, v in cluster_sum.items())
    tex_rows.append(["\\midrule"])
    tex_rows.append([
        "全部21项合计", "---", "---", "---", "主客观组合",
        f"{wdf['transparent'].sum()*100:.2f}\\%",
        f"{wdf['entropy'].sum()*100:.2f}\\%",
        f"{wdf['CRITIC'].sum()*100:.2f}\\%",
        f"{wdf['combination'].sum()*100:.2f}\\%",
    ])
    csv_path = PAPER / "表3_候选产品评价指标体系与组合权重.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False, encoding="utf-8-sig")

    tex_info = write_booktabs_tex(
        PAPER / "表3_候选产品评价指标体系与组合权重.tex",
        "llllrrrrr",
        ["维度", "评价指标", "方向", "单位", "来源", "透明权重", "熵权", "CRITIC", "组合权重"],
        tex_rows,
        note=f"注：组合权重=0.50$\\times$透明规则+0.25$\\times$熵权+0.25$\\times$CRITIC；六维权重占比为{cluster_note}。-1组合不计0分。",
    )
    return {"id": "表3", "stem": "表3_候选产品评价指标体系与组合权重", "csv_bytes": csv_path.stat().st_size, **tex_info}


def build_table4() -> dict:
    baseline = pd.read_csv(RESULTS / "基准48款统一排序.csv")
    robust = pd.read_csv(RESULTS / "稳健核心条件推荐与模型敏感清单.csv")
    rand = pd.read_csv(RESULTS / "随机权重排名区间与前15概率.csv")
    blocked = pd.read_csv(RESULTS / "技术前15中当前不可部署.csv")
    merged = (
        baseline.merge(robust[["product_id", "recommendation_class", "cross_config_top15_share"]], on="product_id", how="left")
        .merge(rand[["product_id", "top15_probability", "random_rank_q05", "random_rank_median", "random_rank_q95"]], on="product_id", how="left")
    )
    merged = merged.loc[merged["deployable_site_count"] > 0].sort_values("unified_rank")

    csv_rows = []
    tex_rows = []
    for r in merged.itertuples(index=False):
        q_lo = int(math.floor(float(r.random_rank_q05)))
        q_hi = int(math.ceil(float(r.random_rank_q95)))
        interval = f"[{q_lo},{q_hi}]"
        csv_rows.append({
            "技术名次": int(r.unified_rank),
            "产品编号": r.product_id,
            "型号": r.model_code,
            "机型类别": r.robot_type,
            "可部署站数": int(r.deployable_site_count),
            "相对集成指数": round(float(r.unified_score), 2),
            "TOPSIS": int(r.rank_TOPSIS),
            "VIKOR": int(r.rank_VIKOR),
            "GRA": int(r.rank_GRA),
            "线性效用": int(r.rank_LinearUtility),
            "随机前15概率(%)": round(float(r.top15_probability) * 100, 1),
            "90%名次区间": interval,
            "跨口径入选率(%)": round(float(r.cross_config_top15_share) * 100, 1),
            "稳健分层": r.recommendation_class,
        })
        tex_rows.append([
            str(int(r.unified_rank)),
            str(r.product_id),
            str(r.robot_type),
            str(int(r.deployable_site_count)),
            f"{float(r.unified_score):.2f}",
            f"{int(r.rank_TOPSIS)}/{int(r.rank_VIKOR)}/{int(r.rank_GRA)}/{int(r.rank_LinearUtility)}",
            f"{float(r.top15_probability)*100:.1f}\\%",
            interval,
            f"{float(r.cross_config_top15_share)*100:.1f}\\%",
            str(r.recommendation_class),
        ])

    csv_path = PAPER / "表4_全局前15名短名单与权重扰动稳定性.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False, encoding="utf-8-sig")

    core_cnt = int((robust["recommendation_class"] == "稳健核心").sum())
    cond_cnt = int((robust["recommendation_class"] == "条件性推荐").sum())
    sens_cnt = int((robust["recommendation_class"] == "模型敏感").sum())
    cond_in_table = int((merged["recommendation_class"] == "条件性推荐").sum())
    blocked_ids = "、".join(blocked["product_id"].astype(str).tolist())
    tex_info = write_booktabs_tex(
        PAPER / "表4_全局前15名短名单与权重扰动稳定性.tex",
        "rllrrcrrrl",
        ["技术名次", "编号", "机型类别", "可部署站", "相对集成指数", "四模型名次(T/V/G/L)", "随机前15概率", "90\\%名次区间", "跨80口径入选率", "稳健类别"],
        tex_rows,
        note=(
            f"注：本表是采购短名单，只含当前硬约束下至少能部署1个站点的产品，按技术评价名次排列。"
            f"技术前15中当前不可部署的是{blocked_ids}，不进入采购推荐。"
            f"全库稳健核心{core_cnt}款、条件性推荐{cond_cnt}款、模型敏感{sens_cnt}款；其中短名单内条件性推荐{cond_in_table}款。"
            "图3图例的款数只统计该图所画产品，与全库口径不同。"
        ),
    )
    return {"id": "表4", "stem": "表4_全局前15名短名单与权重扰动稳定性", "csv_bytes": csv_path.stat().st_size, **tex_info}


def build_all() -> dict:
    setup_style()
    clean_paper_dir()
    QA_DIR.mkdir(parents=True, exist_ok=True)
    for item in QA_DIR.iterdir():
        if item.is_file():
            item.unlink()

    fig3 = build_fig3()
    tab3 = build_table3()
    tab4 = build_table4()
    manifest = {
        "problem": "问题二",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_results_dir": str(RESULTS.relative_to(Q2_DIR.parent)),
        "figures": [fig3],
        "tables": [tab3, tab4],
    }
    (PAPER / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 写入最新版图件与三线表质检报告（替代旧时间戳残留）
    audit_payload = {
        "generated_at": manifest["generated_at"],
        "all_passed": all(v > 1000 for v in fig3["files"].values()) and tab3["bytes"] > 200 and tab4["bytes"] > 200,
        "cjk_font_priority": CJK_FONTS,
        "figure_checks": fig3,
        "table_checks": [tab3, tab4],
    }
    (QA_DIR / "paper_assets_audit.json").write_text(json.dumps(audit_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    out = build_all()
    print(json.dumps(out, ensure_ascii=False, indent=2))
