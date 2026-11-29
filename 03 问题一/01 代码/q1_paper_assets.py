#!/usr/bin/env python3
"""问题一论文专用中文制图与制表脚本（纯读 02 结果/，秒级复现）。

输出至 03 问题一/03 论文使用的图和表/：
- 图1_产品聚类与价格性能分层.(png|pdf|svg)
- 图2_场景需求结构与供需缺口.(png|pdf|svg)
- 表1_候选产品描述统计与聚类分层.(tex|csv)
- 表2_七类场景需求结构与量化缺口清单.(tex|csv)
- manifest.json
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

CODE_DIR = Path(__file__).resolve().parent
Q1_DIR = CODE_DIR.parent
RESULTS = Q1_DIR / "02 结果"
PAPER = Q1_DIR / "03 论文使用的图和表"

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


def build_fig1(root_data_path: Path) -> dict:
    meta = json.loads((RESULTS / "q1_cluster_price_run_metadata.json").read_text(encoding="utf-8"))
    prim_id = meta["primary_cluster"]["config_id"]
    assign = pd.read_csv(RESULTS / "q1_cluster_assignments.csv")
    assign_prim = assign[assign["config_id"] == prim_id].sort_values("产品编号").reset_index(drop=True)
    price_df = pd.read_csv(RESULTS / "q1_price_baseline_48.csv").sort_values("产品编号").reset_index(drop=True)
    products = pd.read_excel(root_data_path, sheet_name="01-附件1产品库", header=1)
    products.columns = [str(c).replace("\n", "") for c in products.columns]
    products = products.sort_values("产品编号").reset_index(drop=True)

    # 用与 primary_cluster 一致的 reduced 六维变量构建二维 PCA 坐标（累计方差 83.28%）
    x_mat = np.column_stack([
        products["额定负载(kg)"].to_numpy(float),
        products["续航(h)"].to_numpy(float),
        -products["重复定位精度(mm)"].to_numpy(float),  # 定位精度为成本型指标，取负保持高分同向
        products["智能泛化评分(0-100)"].to_numpy(float),
        products["TRL成熟度"].to_numpy(float),
        0.92 * products["单台日均产能(单/日)"].to_numpy(float),
    ])
    x_scaled = StandardScaler().fit_transform(x_mat)
    pca = PCA(n_components=2, random_state=20261127)
    coords = pca.fit_transform(x_scaled)

    cluster_names = {
        0: "簇0: 高阶精密轮式",
        1: "簇1: 入门/中低足式",
        2: "簇2: 高负载攻坚型",
        3: "簇3: 经济实用轮式",
    }
    cluster_colors = {0: "#1F4E79", 1: "#7F8C8D", 2: "#C0392B", 3: "#2E7D32"}
    type_markers = {"双足人形": "o", "轮式双臂": "s", "四足": "^", "轮式单臂": "D", "履带特种": "P"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))

    for cid in sorted(assign_prim["cluster"].unique()):
        sub = assign_prim["cluster"] == cid
        for rtype, marker in type_markers.items():
            mask = sub & (products["机型类别"] == rtype)
            if mask.any():
                ax1.scatter(
                    coords[mask, 0],
                    coords[mask, 1],
                    c=cluster_colors.get(int(cid), "#333333"),
                    marker=marker,
                    s=64,
                    alpha=0.88,
                    edgecolor="white",
                    linewidth=0.5,
                )
    # 聚类图例与关键点标注（微调偏移减少遮挡）
    for cid, label in cluster_names.items():
        ax1.scatter([], [], c=cluster_colors[cid], s=60, label=f"{label}（{(assign_prim['cluster']==cid).sum()}款）")
    for rtype, marker in type_markers.items():
        ax1.scatter([], [], c="#444444", marker=marker, s=50, label=f"机型：{rtype}")
    pca_offsets = {
        "R013": (-30, 10), "R014": (-34, -14), "R025": (-10, -18), "R039": (8, -10),
        "R044": (10, -4), "R045": (-36, 6), "R001": (-8, 15), "R006": (4, -18), "R031": (10, -12),
    }
    for idx in range(len(products)):
        pid = products.loc[idx, "产品编号"]
        if pid in pca_offsets:
            ax1.annotate(pid, (coords[idx, 0], coords[idx, 1]), xytext=pca_offsets[pid], textcoords="offset points", fontsize=8.0)
    ax1.set_xlim(-3.55, 3.85)
    ax1.set_ylim(-2.45, 2.72)
    ax1.set_xlabel(f"主成分 1（方差解释率 {pca.explained_variance_ratio_[0]*100:.1f}%）")
    ax1.set_ylabel(f"主成分 2（方差解释率 {pca.explained_variance_ratio_[1]*100:.1f}%）")
    ax1.set_title("(a) 候选产品聚类结构与机型分布（六维四簇 KMeans）")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.5)
    ax1.grid(alpha=0.22)

    role_colors = {
        "旗舰型": "#1F4E79",
        "性价比主力": "#2E7D32",
        "特种专用": "#C0392B",
        "常规均衡": "#8D99AE",
    }
    for role in ["旗舰型", "性价比主力", "特种专用", "常规均衡"]:
        grp = price_df[price_df["role"] == role]
        ax2.scatter(
            grp["price"],
            grp["performance_index"],
            c=role_colors[role],
            s=72,
            alpha=0.88,
            edgecolor="white",
            linewidth=0.6,
            label=f"{role}（{len(grp)}款）",
        )
    frontier = price_df[price_df["purchase_pareto"]].sort_values("price")
    ax2.plot(frontier["price"], frontier["performance_index"], "k--o", ms=5, mfc="none", lw=1.2, label="购置帕累托前沿")
    key_labels = set(frontier["产品编号"]).union(set(price_df.nsmallest(3, "performance_rank")["产品编号"])).union({"R014", "R044", "R045", "R046"})
    b_offsets = {
        "R032": (10, -10), "R043": (-34, 2), "R042": (-36, -6), "R041": (-36, 8),
        "R035": (12, -4), "R039": (-36, 4), "R034": (-36, 12), "R033": (12, -12), "R027": (12, 8),
        "R014": (10, -14), "R020": (-34, 8), "R013": (-34, 10), "R019": (6, 14), "R025": (10, -10),
        "R046": (8, 6), "R045": (-34, -10), "R044": (-32, 10),
    }
    for row in price_df.itertuples(index=False):
        if row.产品编号 in key_labels:
            dx, dy = b_offsets.get(row.产品编号, (6, 4))
            arrow = dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0, shrinkB=2) if (abs(dx) > 15 or abs(dy) > 11) else None
            ax2.annotate(
                row.产品编号,
                (row.price, row.performance_index),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.0,
                arrowprops=arrow,
            )
    ax2.set_xlim(8.0, float(price_df["price"].max()) + 14.0)
    ax2.set_ylim(0.06, 0.88)
    ax2.set_xlabel("产品单价（万元/台）")
    ax2.set_ylabel("综合性能指数（0—1，任务均衡权重）")
    ax2.set_title("(b) 价格—性能分层与帕累托前沿")
    ax2.legend(loc="lower right", fontsize=8)
    ax2.grid(alpha=0.22)

    sizes = save_figure(fig, "图1_产品聚类与价格性能分层")
    return {"id": "图1", "stem": "图1_产品聚类与价格性能分层", "title": "候选产品聚类结构与价格—性能分层", "files": sizes}


def build_fig2() -> dict:
    gap_scene = pd.read_csv(RESULTS / "q1_gap_scenario_summary.csv").sort_values("日均任务量(单/日)", ascending=True).reset_index(drop=True)
    bottleneck = pd.read_csv(RESULTS / "q1_bottleneck_constraint_stats.csv")
    cf_sum = pd.read_csv(RESULTS / "q1_counterfactual_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2))

    y = np.arange(len(gap_scene))
    ax1.barh(y, gap_scene["满配可覆盖任务量(单/日)"], color="#2E7D32", alpha=0.88, label="满配可覆盖任务量（单/日）")
    ax1.barh(
        y,
        gap_scene["任务缺口合计(单/日)"],
        left=gap_scene["满配可覆盖任务量(单/日)"],
        color="#C62828",
        alpha=0.88,
        label="基准供给缺口（单/日）",
    )
    for idx, r in gap_scene.iterrows():
        suffix = f"（缺{r['任务缺口合计(单/日)']:.0f}）" if r["任务缺口合计(单/日)"] > 0 else "（100%）"
        ax1.text(
            r["日均任务量(单/日)"] + 14,
            idx,
            f"{r['满配可覆盖任务量(单/日)']:.0f}/{r['日均任务量(单/日)']:.0f}{suffix}",
            va="center",
            fontsize=8,
        )
    ax1.set_yticks(y, gap_scene["场景类别"])
    ax1.set_xlim(0, gap_scene["日均任务量(单/日)"].max() * 1.32)
    ax1.set_xlabel("日均任务量（单/日）")
    ax1.set_title("(a) 七类场景需求结构与满配覆盖缺口（总覆盖率 97.97%）")
    ax1.legend(loc="lower right")
    ax1.grid(axis="x", alpha=0.22)

    # 右图：瓶颈约束失败组合与唯一单项失败对比
    top_b = bottleneck[~bottleneck["约束"].isin(["R2运行限速", "小面积站点履带限制"])].sort_values("失败组合数", ascending=True)
    yb = np.arange(len(top_b))
    ax2.barh(yb - 0.18, top_b["失败组合数"], height=0.36, color="#6C8EAD", label="累计失败组合数（含联合失败）")
    ax2.barh(yb + 0.18, top_b["唯一失败组合数"] if "唯一失败组合数" in top_b.columns else top_b["单项失败组合数"], height=0.36, color="#D95F02", label="唯一单项失败组合数（单改即解锁）")
    single_col = top_b["单项失败组合数"].to_numpy()
    for idx, (tot_v, s_v) in enumerate(zip(top_b["失败组合数"], single_col)):
        if s_v > 0:
            ax2.text(max(tot_v, s_v) + 18, idx + 0.12, f"单项{int(s_v)}", va="center", fontsize=7.8, color="#B34700")
    ax2.set_yticks(yb, top_b["约束"])
    ax2.set_xlim(0, top_b["失败组合数"].max() * 1.18)
    ax2.set_xlabel("不合格站点—产品组合数（共 1728 组）")
    ax2.set_title("(b) 供给受限约束分布与唯一瓶颈识别")
    ax2.legend(loc="lower right")
    ax2.grid(axis="x", alpha=0.22)

    # 在右下角小字说明解锁结果
    cf2 = cf_sum[cf_sum["反事实情景"].str.startswith("CF2")].iloc[0]
    cf7 = cf_sum[cf_sum["反事实情景"].str.startswith("CF7")].iloc[0]
    ax2.text(
        0.98,
        0.20,
        f"反事实解锁路径：\n• 仅提定位精度(CF2)：解锁S008，恢复 {cf2['恢复任务量(单/日)']:.0f} 单/日\n• 性能组合提升(CF7)：解锁S008+S030，缺口清零(50→0)",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F9FA", "edgecolor": "#CED4DA"},
    )

    sizes = save_figure(fig, "图2_场景需求结构与供需缺口")
    return {"id": "图2", "stem": "图2_场景需求结构与供需缺口", "title": "七类场景需求结构、供给缺口与瓶颈归因", "files": sizes}


def build_fig2b(root_data_path: Path) -> dict:
    """绘制 H 市 36 站点空间需求、危险等级与供给缺口分布图。"""
    sites_raw = pd.read_excel(root_data_path, sheet_name="02-附件2站点需求", header=1)
    sites_raw.columns = [str(c).replace("\n", "") for c in sites_raw.columns]
    gap_station = pd.read_csv(RESULTS / "q1_gap_station_detail.csv")
    df = sites_raw[
        ["站点编号", "场景类别", "所在区域", "经度(°E)", "纬度(°N)", "日均任务量(单/日)", "危险等级", "服务时段"]
    ].merge(
        gap_station[["站点编号", "可行产品数|F_i|", "任务缺口G_i(单/日)"]],
        on="站点编号",
        how="left",
    )

    lon0, lat0 = 114.3055, 30.5934
    km_per_lon = 111.32 * np.cos(np.radians(lat0))
    km_per_lat = 110.57
    df["dx_km"] = (df["经度(°E)"].astype(float) - lon0) * km_per_lon
    df["dy_km"] = (df["纬度(°N)"].astype(float) - lat0) * km_per_lat

    scene_colors = {
        "工业巡检": "#1F4E79",
        "酒店商超服务": "#D95F02",
        "养老陪护": "#2E7D32",
        "医疗辅助": "#7B2CBF",
        "政务接待": "#00838F",
        "应急救援": "#C62828",
        "科普教育": "#A6761D",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6))

    # 同心服务半径参考圈 (5km / 10km / 15km)
    theta = np.linspace(0, 2 * np.pi, 240)
    for r_km in (5.0, 10.0, 15.0):
        ax1.plot(
            r_km * np.cos(theta),
            r_km * np.sin(theta),
            ls=":",
            lw=0.9,
            color="#94A3B8",
            zorder=1,
        )
        ax1.text(
            r_km * np.cos(np.radians(40)),
            r_km * np.sin(np.radians(40)),
            f"{int(r_km)} km",
            fontsize=7.3,
            color="#64748B",
        )
    ax1.scatter([0.0], [0.0], marker="+", s=80, c="#334155", lw=1.4, zorder=2, label="H市参考中心")

    # 按场景散点（点大小映射日均任务量）
    for scene, grp in df.groupby("场景类别", sort=False):
        sizes_pt = 36 + grp["日均任务量(单/日)"].astype(float) * 1.15
        ax1.scatter(
            grp["dx_km"],
            grp["dy_km"],
            s=sizes_pt,
            c=scene_colors.get(scene, "#475569"),
            alpha=0.84,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
            label=f"{scene}（{len(grp)}站）",
        )

    # 高危站 R4/R5 菱形边框
    hr = df[df["危险等级"].isin(["R4", "R5"])]
    ax1.scatter(
        hr["dx_km"],
        hr["dy_km"],
        s=155,
        facecolors="none",
        edgecolors="#B91C1C",
        marker="D",
        linewidths=1.2,
        zorder=4,
        label=f"R4/R5 高危站（{len(hr)}站）",
    )

    # 无解缺口站 S008 / S030 空心红圈与标注
    gap_sites = df[df["可行产品数|F_i|"] == 0]
    ax1.scatter(
        gap_sites["dx_km"],
        gap_sites["dy_km"],
        s=240,
        facecolors="none",
        edgecolors="#DC2626",
        linewidths=1.8,
        zorder=5,
        label=f"无解缺口站（{len(gap_sites)}站）",
    )
    for _, row in gap_sites.iterrows():
        offset = (-56, 12) if row["站点编号"] == "S008" else (10, -16)
        ax1.annotate(
            f"{row['站点编号']}({row['场景类别']}, 缺{int(row['任务缺口G_i(单/日)'])}单)",
            (row["dx_km"], row["dy_km"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold",
            color="#B91C1C",
            arrowprops={"arrowstyle": "->", "color": "#B91C1C", "lw": 0.9},
            zorder=6,
        )

    # 标注任务量前3高需求核心站
    for _, row in df.nlargest(3, "日均任务量(单/日)").iterrows():
        ax1.annotate(
            f"{row['站点编号']}({int(row['日均任务量(单/日)'])}单)",
            (row["dx_km"], row["dy_km"]),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=7.3,
            color="#1E293B",
        )

    ax1.axhline(0, color="#CBD5E1", lw=0.6, zorder=0)
    ax1.axvline(0, color="#CBD5E1", lw=0.6, zorder=0)
    ax1.set_xlabel("相对市中心东西向偏移 Δx（km）")
    ax1.set_ylabel("相对市中心南北向偏移 Δy（km）")
    ax1.set_title("(a) H市36站点空间布局、服务半径与高危/缺口点位")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=7.2)
    ax1.grid(alpha=0.22)

    # 右图：按行政区域汇总日均任务量（正常覆盖 vs 无解缺口 + 高危站注记）
    df["可覆盖任务量"] = df["日均任务量(单/日)"] - df["任务缺口G_i(单/日)"].fillna(0.0)
    df["R4R5高危任务量"] = np.where(df["危险等级"].isin(["R4", "R5"]), df["日均任务量(单/日)"], 0.0)
    df["常规可覆盖"] = np.maximum(0.0, df["可覆盖任务量"] - df["R4R5高危任务量"])
    reg = (
        df.groupby("所在区域", as_index=False)
        .agg(
            站点数=("站点编号", "count"),
            总任务量=("日均任务量(单/日)", "sum"),
            常规可覆盖=("常规可覆盖", "sum"),
            高危可覆盖=("R4R5高危任务量", "sum"),
            缺口任务=("任务缺口G_i(单/日)", "sum"),
            高危站数=("危险等级", lambda s: int(s.isin(["R4", "R5"]).sum())),
            缺口站数=("可行产品数|F_i|", lambda s: int((s == 0).sum())),
        )
        .sort_values("总任务量", ascending=True)
        .reset_index(drop=True)
    )
    # 修正高危可覆盖避免把无解高危站 S008 重复计入
    reg["高危可覆盖"] = np.maximum(0.0, reg["总任务量"] - reg["常规可覆盖"] - reg["缺口任务"])

    yr = np.arange(len(reg))
    ax2.barh(yr, reg["常规可覆盖"], color="#2E7D32", alpha=0.86, label="R1–R3 可覆盖任务量")
    ax2.barh(yr, reg["高危可覆盖"], left=reg["常规可覆盖"], color="#F59E0B", alpha=0.90, label="R4/R5 高危可覆盖任务量")
    ax2.barh(
        yr,
        reg["缺口任务"],
        left=reg["常规可覆盖"] + reg["高危可覆盖"],
        color="#C62828",
        alpha=0.90,
        label="无可行产品缺口任务量",
    )
    for idx, r in reg.iterrows():
        notes = [f"{int(r['站点数'])}站/{int(r['总任务量'])}单"]
        if r["高危站数"] > 0:
            notes.append(f"高危{int(r['高危站数'])}站")
        if r["缺口站数"] > 0:
            notes.append(f"缺{int(r['缺口任务'])}单")
        ax2.text(r["总任务量"] + 12, idx, " · ".join(notes), va="center", fontsize=7.6, color="#1E293B")

    ax2.set_yticks(yr, reg["所在区域"])
    ax2.set_xlim(0, reg["总任务量"].max() * 1.38)
    ax2.set_xlabel("日均任务量（单/日）")
    ax2.set_title("(b) H市各行政区任务规模、高危分布与缺口结构")
    ax2.legend(loc="lower right", fontsize=7.8)
    ax2.grid(axis="x", alpha=0.22)

    sizes = save_figure(fig, "图2b_H市站点空间需求与缺口分布")
    return {"id": "图2b", "stem": "图2b_H市站点空间需求与缺口分布", "title": "H市36站点空间需求、危险等级与供给缺口分布", "files": sizes}


def build_table1() -> dict:
    meta = json.loads((RESULTS / "q1_cluster_price_run_metadata.json").read_text(encoding="utf-8"))
    prim_id = meta["primary_cluster"]["config_id"]
    prof = pd.read_csv(RESULTS / "q1_cluster_representative_profiles.csv")
    prof = prof[prof["config_id"] == prim_id].sort_values("cluster").reset_index(drop=True)
    price_df = pd.read_csv(RESULTS / "q1_price_baseline_48.csv")

    cname = {
        0: "高阶精密轮式群",
        1: "入门/中低足式群",
        2: "高负载攻坚群",
        3: "经济实用轮式群",
    }
    csv_rows = []
    tex_rows = []
    for r in prof.itertuples(index=False):
        c = int(r.cluster)
        sub_roles = price_df.loc[price_df["primary_cluster"] == c, "role"].value_counts().to_dict()
        role_str = "、".join(f"{k}{v}" for k, v in sub_roles.items())
        csv_rows.append({
            "簇编号": f"簇{c}（{cname.get(c, str(c))}）",
            "产品数": int(r.n_products),
            "机型构成": r.dominant_types,
            "单价均值(万元)": round(float(r.price_mean), 2),
            "年运维均值(万元)": round(float(r.maintenance_mean), 2),
            "负载均值(kg)": round(float(r.payload_mean), 1),
            "续航均值(h)": round(float(r.endurance_mean), 2),
            "精度均值(mm)": round(float(r.precision_mm_mean), 2),
            "泛化均值": round(float(r.generalization_mean), 1),
            "有效产能均值(单/日)": round(float(r.capacity_effective_mean), 1),
            "价格分层分布": role_str,
        })
        tex_rows.append([
            f"簇{c}（{cname.get(c, str(c))}）",
            str(int(r.n_products)),
            str(r.dominant_types).replace(";", "，"),
            f"{r.price_mean:.2f}",
            f"{r.payload_mean:.1f}",
            f"{r.endurance_mean:.2f}",
            f"{r.precision_mm_mean:.2f}",
            f"{r.capacity_effective_mean:.1f}",
            role_str,
        ])

    df_out = pd.DataFrame(csv_rows)
    csv_path = PAPER / "表1_候选产品描述统计与聚类分层.csv"
    df_out.to_csv(csv_path, index=False, encoding="utf-8-sig")

    role_counts = price_df["role"].value_counts().to_dict()
    role_summary = "、".join(
        f"{role}{int(role_counts.get(role, 0))}款"
        for role in ["旗舰型", "性价比主力", "特种专用", "常规均衡"]
    )
    note = (
        f"注：代表聚类 {prim_id}（轮廓系数={meta['primary_cluster']['silhouette']:.3f}，"
        f"30次重抽样ARI={meta['primary_cluster']['bootstrap_ari_mean']:.3f}）；"
        f"全样本48款中{role_summary}。"
    ).replace("_", r"\_")
    tex_info = write_booktabs_tex(
        PAPER / "表1_候选产品描述统计与聚类分层.tex",
        "lrlrrrrrl",
        ["聚类阵营", "数量", "主力机型构成", "均价(万)", "负载(kg)", "续航(h)", "精度(mm)", "有效产能", "价格—性能分层"],
        tex_rows,
        note=note,
    )
    return {"id": "表1", "stem": "表1_候选产品描述统计与聚类分层", "csv_bytes": csv_path.stat().st_size, **tex_info}


def build_table2() -> dict:
    gap_scene = pd.read_csv(RESULTS / "q1_gap_scenario_summary.csv")
    gap_station = pd.read_csv(RESULTS / "q1_gap_station_detail.csv")
    scene_labor = gap_station.groupby("场景类别", as_index=False).agg(
        可替代人力=("可替代人力(人)", "sum"),
        人工成本=("现有人工成本(万元/年)", "sum"),
    )
    merged = gap_scene.merge(scene_labor, on="场景类别", how="left").sort_values("日均任务量(单/日)", ascending=False)

    csv_rows = []
    tex_rows = []
    for _, r in merged.iterrows():
        sc = str(r["场景类别"])
        empty_list = gap_station.loc[(gap_station["场景类别"] == sc) & (gap_station["可行产品数|F_i|"] == 0), "站点编号"].tolist()
        empty_note = f"无解:{','.join(empty_list)}" if empty_list else "全部可配"
        dem_v = int(round(float(r["日均任务量(单/日)"])))
        cov_v = int(round(float(r["满配可覆盖任务量(单/日)"])))
        gap_v = int(round(float(r["任务缺口合计(单/日)"])))
        csv_rows.append({
            "场景类别": sc,
            "站点数": int(r["站点数"]),
            "日均任务量(单/日)": dem_v,
            "需求占比(%)": round(float(r["需求占比"]) * 100, 2),
            "可替代人力(人)": int(r["可替代人力"]),
            "现有人工成本(万元/年)": int(r["人工成本"]),
            "均值可行数": round(float(r["可行产品数均值"]), 2),
            "满配可覆盖(单/日)": cov_v,
            "任务缺口(单/日)": gap_v,
            "满配覆盖率(%)": round(float(r["满配任务覆盖率"]) * 100, 2),
            "缺口站说明": empty_note,
        })
        tex_rows.append([
            sc,
            str(int(r["站点数"])),
            str(dem_v),
            f"{float(r['需求占比'])*100:.2f}\\%",
            str(int(r["可替代人力"])),
            str(int(r["人工成本"])),
            f"{float(r['可行产品数均值']):.2f}",
            str(cov_v),
            str(gap_v),
            f"{float(r['满配任务覆盖率'])*100:.2f}\\%",
            empty_note,
        ])

    tot_demand = int(round(float(merged["日均任务量(单/日)"].sum())))
    tot_cov = int(round(float(merged["满配可覆盖任务量(单/日)"].sum())))
    tot_gap = int(round(float(merged["任务缺口合计(单/日)"].sum())))
    tex_rows.append(["\\midrule"])
    tex_rows.append([
        "全网合计",
        str(int(merged["站点数"].sum())),
        str(tot_demand),
        "100.00\\%",
        str(int(merged["可替代人力"].sum())),
        str(int(merged["人工成本"].sum())),
        f"{gap_station['可行产品数|F_i|'].mean():.2f}",
        str(tot_cov),
        str(tot_gap),
        f"{tot_cov / tot_demand * 100:.2f}\\%",
        "2站无可行产品",
    ])

    df_out = pd.DataFrame(csv_rows)
    csv_path = PAPER / "表2_七类场景需求结构与量化缺口清单.csv"
    df_out.to_csv(csv_path, index=False, encoding="utf-8-sig")

    tex_info = write_booktabs_tex(
        PAPER / "表2_七类场景需求结构与量化缺口清单.tex",
        "lrrrrrrrrrl",
        ["场景类别", "站数", "任务量", "需求占比", "人力", "人工成本(万)", "均值可行数", "满配覆盖", "任务缺口", "覆盖率", "缺口站状态"],
        tex_rows,
        note="注：表头归位清洗后 34/36 站有可行产品，无一处因台数上限产能不足；S008（工业巡检，22单/日）与 S030（政务接待，28单/日）合计贡献全部 50 单/日结构性缺口。",
    )
    return {"id": "表2", "stem": "表2_七类场景需求结构与量化缺口清单", "csv_bytes": csv_path.stat().st_size, **tex_info}


def build_question_role_table() -> dict:
    """题目点名的三类与全部产品的直接对照，不另把常规均衡当成第四个题目类别。"""
    price = pd.read_csv(RESULTS / "q1_price_baseline_48.csv")
    gap = pd.read_csv(RESULTS / "q1_gap_station_detail.csv")

    def question_role(role: str) -> str:
        if role == "特种专用":
            return "特种专用"
        if role == "旗舰型":
            return "旗舰型"
        return "性价比主力"

    price = price.copy()
    price["题目三类"] = price["role"].map(question_role)
    price["主力细分"] = np.where(
        price["role"].eq("性价比主力"),
        "高性价比子集",
        np.where(price["role"].eq("常规均衡"), "基本盘", "—"),
    )
    order = ["旗舰型", "性价比主力", "特种专用"]
    rows = []
    tex_rows = []
    for role in order:
        part = price.loc[price["题目三类"] == role].sort_values("产品编号")
        ids = "、".join(part["产品编号"].tolist())
        detail = ""
        if role == "性价比主力":
            core = part.loc[part["主力细分"] == "高性价比子集", "产品编号"].tolist()
            base = part.loc[part["主力细分"] == "基本盘", "产品编号"].tolist()
            detail = f"高性价比子集{'、'.join(core)}；基本盘{'、'.join(base)}"
        rows.append({
            "题目类别": role,
            "款数": int(len(part)),
            "产品编号": ids,
            "判定": {
                "旗舰型": "非特种，且性能指数达到全样本上三分位",
                "性价比主力": "非特种且未达旗舰；其中高性价比子集为原性价比主力，其余为基本盘",
                "特种专用": "履带特种或防爆认证",
            }[role],
            "细分": detail,
        })
        tex_rows.append([role, str(len(part)), ids, detail if detail else "—"])

    high = gap.loc[gap["是否高需求站点"] == 1]
    high_gap = high.loc[high["任务缺口G_i(单/日)"] > 0, "站点编号"].tolist()
    gap_note = "无" if not high_gap else "、".join(map(str, high_gap))
    out = pd.DataFrame(rows)
    csv_path = PAPER / "表1b_题目三类与产品对照.csv"
    out.to_csv(csv_path, index=False, encoding="utf-8-sig")
    tex_body = []
    for row, tex in zip(rows, tex_rows):
        body = tex[2] if not row["细分"] else f"{tex[2]}。{row['细分']}"
        tex_body.append([tex[0], tex[1], body])
    tex_info = write_booktabs_tex(
        PAPER / "表1b_题目三类与产品对照.tex",
        "llp{11.2cm}",
        ["题目类别", "款数", "产品编号"],
        tex_body,
        note=(
            "注：三类覆盖全部48款。聚类四簇描述技术形态，不代替本表。"
            f"高需求站点（原标记9站）的结构性缺口为{gap_note}；"
            "全网缺口只在低任务量的S008与S030。"
        ),
    )
    return {"id": "表1b", "stem": "表1b_题目三类与产品对照", "csv_bytes": csv_path.stat().st_size, **tex_info}


def build_all() -> dict:
    setup_style()
    clean_paper_dir()
    audit_meta = json.loads((RESULTS / "q1_audit_run_metadata.json").read_text(encoding="utf-8"))
    data_path = Q1_DIR.parent / audit_meta["input"]
    manifest = {
        "problem": "问题一",
        "source_results_dir": str(RESULTS.relative_to(Q1_DIR.parent)),
        "figures": [build_fig1(data_path), build_fig2()],
        "tables": [build_table1(), build_question_role_table(), build_table2()],
    }
    (PAPER / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    out = build_all()
    print(json.dumps(out, ensure_ascii=False, indent=2))
