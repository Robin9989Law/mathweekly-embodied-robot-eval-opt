from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
Q2_DIR = CODE_DIR.parent
ROOT_DIR = Q2_DIR.parent
sys.path.insert(0, str(ROOT_DIR / "05 问题三" / "01 代码"))
from solve_q3 import Instance
RESULT_DIR = Q2_DIR / "02 结果"
PAPER_DIR = Q2_DIR / "03 论文使用的图和表"
DATA_PATH = ROOT_DIR / "01 数据" / "cleaned" / "附件1-4数据_清洗版.xlsx"
MODELS = ["TOPSIS", "VIKOR", "GRA", "LinearUtility"]


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULT_DIR / name)


def stable_ranks(scores: pd.Series) -> np.ndarray:
    order = np.argsort(-scores.to_numpy(dtype=float), kind="stable")
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def main() -> None:
    checks: dict[str, bool] = {}
    metrics: dict[str, float | int] = {}
    baseline = read("基准48款统一排序.csv").sort_values("product_id").reset_index(drop=True)
    top15 = read("全局前15.csv")
    products = pd.read_excel(DATA_PATH, sheet_name="01-附件1产品库", header=1)
    sites = pd.read_excel(DATA_PATH, sheet_name="02-附件2站点需求", header=1)
    sites.columns = [str(column).replace("\n", "") for column in sites.columns]
    matrix = pd.read_excel(DATA_PATH, sheet_name="03-附件3适配矩阵", header=1)
    matrix.columns = [str(column).replace("\n", "") for column in matrix.columns]
    product_ids = products["产品编号"].tolist()

    checks["48_unique_products_match_input"] = baseline["product_id"].tolist() == product_ids and baseline["product_id"].nunique() == 48
    checks["unified_rank_complete"] = set(baseline["unified_rank"]) == set(range(1, 49))
    checks["unified_score_is_four_model_mean"] = np.allclose(
        baseline["unified_score"], baseline[[f"score_{model}" for model in MODELS]].mean(axis=1), atol=1e-10
    )
    checks["unified_rank_recomputed"] = np.array_equal(stable_ranks(baseline["unified_score"]), baseline["unified_rank"].to_numpy())
    for model in MODELS:
        checks[f"{model}_rank_complete"] = set(baseline[f"rank_{model}"]) == set(range(1, 49))
        checks[f"{model}_rank_recomputed"] = np.array_equal(stable_ranks(baseline[f"score_{model}"]), baseline[f"rank_{model}"].to_numpy())
    checks["top15_exact_and_ordered"] = len(top15) == 15 and top15["product_id"].tolist() == baseline.nsmallest(15, "unified_rank")["product_id"].tolist()
    shortlist = read("可部署采购短名单.csv")
    blocked = read("技术前15中当前不可部署.csv")
    ins = Instance.from_excel()
    ordered = baseline.sort_values("product_id")
    counted = np.array([
        int(ins.feasible_matrix[:, ins.pids.index(pid)].sum())
        for pid in ordered["product_id"]
    ])
    checks["deployable_site_count_matches_q3_arcs"] = np.array_equal(ordered["deployable_site_count"].to_numpy(), counted)
    deployable_ids = baseline.loc[baseline["deployable_site_count"] > 0].sort_values(["unified_rank", "product_id"])["product_id"].tolist()
    checks["procurement_shortlist_is_all_deployable"] = shortlist["product_id"].tolist() == deployable_ids and bool((shortlist["deployable_site_count"] > 0).all())
    tech_blocked = baseline.loc[(baseline["unified_rank"] <= 15) & (baseline["deployable_site_count"] == 0)].sort_values("unified_rank")["product_id"].tolist()
    checks["technical_top15_blocked_listed"] = blocked["product_id"].tolist() == tech_blocked and len(blocked) > 0

    random_rankings = read("随机权重完整排名.csv.gz")
    random_summary = read("随机权重排名区间与前15概率.csv").set_index("product_id").sort_index()
    random_weights = read("随机权重抽样留痕.csv.gz")
    checks["random_2000_by_48"] = len(random_rankings) == 96000 and random_rankings["draw"].nunique() == 2000
    checks["random_every_draw_complete"] = random_rankings.groupby("draw")["unified_rank"].apply(lambda values: set(values) == set(range(1, 49))).all()
    probability = random_rankings.assign(top15=random_rankings["unified_rank"] <= 15).groupby("product_id")["top15"].mean().sort_index()
    top5_probability = random_rankings.assign(top5=random_rankings["unified_rank"] <= 5).groupby("product_id")["top5"].mean().sort_index()
    metrics["top15_probability_max_error"] = float((probability - random_summary["top15_probability"]).abs().max())
    metrics["top5_probability_max_error"] = float((top5_probability - random_summary["top5_probability"]).abs().max())
    checks["top15_probability_independent_recompute"] = np.allclose(probability, random_summary["top15_probability"], atol=1e-12)
    checks["top5_probability_independent_recompute"] = np.allclose(top5_probability, random_summary["top5_probability"], atol=1e-12)
    checks["probability_total_15_and_5"] = np.isclose(probability.sum(), 15.0) and np.isclose(top5_probability.sum(), 5.0)
    for model in MODELS:
        model_probability = random_rankings.assign(top15=random_rankings[f"rank_{model}"] <= 15).groupby("product_id")["top15"].mean().sort_index()
        checks[f"{model}_probability_recompute"] = np.allclose(model_probability, random_summary[f"top15_probability_{model}"], atol=1e-12)
    weight_columns = read("基准权重方案.csv")["indicator"].tolist()
    weight_array = random_weights[weight_columns].to_numpy()
    checks["random_weight_simplex"] = np.allclose(weight_array.sum(axis=1), 1.0, atol=1e-10) and (weight_array >= 0).all()
    base_weight = read("基准权重方案.csv")["combination"].to_numpy()
    rng = np.random.default_rng(20261127)
    reproduced = rng.dirichlet(50.0 * base_weight, size=2000)
    metrics["random_weight_reproduction_max_error"] = float(np.max(np.abs(reproduced - weight_array)))
    checks["all_2000_random_weights_seed_reproduced"] = np.allclose(reproduced, weight_array, atol=1e-12, rtol=0)

    model_corr_saved = pd.read_csv(RESULT_DIR / "基准模型秩相关.csv", index_col=0)
    model_corr = baseline.set_index("product_id")[[f"rank_{model}" for model in MODELS]].corr(method="spearman")
    model_corr.index = MODELS
    model_corr.columns = MODELS
    metrics["model_spearman_max_error"] = float(np.max(np.abs(model_corr.to_numpy() - model_corr_saved.to_numpy())))
    checks["model_spearman_independent_recompute"] = np.allclose(model_corr, model_corr_saved, atol=1e-12)
    model_overlap_saved = pd.read_csv(RESULT_DIR / "基准模型前15重合率.csv", index_col=0)
    model_overlap = pd.DataFrame(index=MODELS, columns=MODELS, dtype=float)
    for left in MODELS:
        for right in MODELS:
            left_top = set(baseline.loc[baseline[f"rank_{left}"] <= 15, "product_id"])
            right_top = set(baseline.loc[baseline[f"rank_{right}"] <= 15, "product_id"])
            model_overlap.loc[left, right] = len(left_top & right_top) / 15
    checks["model_top15_overlap_recompute"] = np.allclose(model_overlap, model_overlap_saved, atol=1e-12)

    configurations = read("跨口径完整得分排名.csv.gz")
    config_weights = read("跨口径配置权重.csv.gz")
    checks["80_configs_3840_rows"] = configurations["config_id"].nunique() == 80 and len(configurations) == 3840
    checks["cross_config_ranks_complete"] = configurations.groupby("config_id")["unified_rank"].apply(lambda values: set(values) == set(range(1, 49))).all()
    checks["cross_config_score_is_model_mean"] = np.allclose(
        configurations["unified_score"], configurations[[f"score_{model}" for model in MODELS]].mean(axis=1), atol=1e-10
    )
    checks["all_config_weights_simplex"] = np.allclose(config_weights.groupby("config_id")["weight"].sum(), 1.0, atol=1e-10) and (config_weights["weight"] >= 0).all()
    single_vectors = read("单权重扰动完整权重向量.csv")
    cluster_vectors = read("指标簇扰动完整权重向量.csv")
    checks["single_perturbation_weights_complete"] = len(single_vectors) == 21 * 4 * 21 and np.allclose(single_vectors.groupby(["indicator", "factor"])["weight"].sum(), 1.0, atol=1e-10)
    checks["cluster_perturbation_weights_complete"] = len(cluster_vectors) == 6 * 5 * 21 and np.allclose(cluster_vectors.groupby(["cluster", "factor"])["weight"].sum(), 1.0, atol=1e-10)
    type_stability = read("机型分类跨口径稳定性.csv").set_index("product_id").sort_index()
    type_probability = configurations.assign(type_top3=configurations["type_rank"] <= 3).groupby("product_id")["type_top3"].mean().sort_index()
    checks["type_shortlist_stability_recompute"] = np.allclose(type_probability, type_stability["cross_config_type_top3_share"], atol=1e-12)
    rank_pivot = configurations.pivot(index="product_id", columns="config_id", values="unified_rank")
    cross_corr = rank_pivot.corr(method="spearman")
    cross_corr_saved = pd.read_csv(RESULT_DIR / "跨配置统一排名秩相关矩阵.csv", index_col=0)
    cross_corr_saved = cross_corr_saved.loc[cross_corr.index, cross_corr.columns]
    checks["cross_config_spearman_recompute"] = np.allclose(cross_corr, cross_corr_saved, atol=1e-12)
    top_sets = {config: set(group.loc[group["unified_rank"] <= 15, "product_id"]) for config, group in configurations.groupby("config_id")}
    overlap = pd.DataFrame(index=top_sets, columns=top_sets, dtype=float)
    for left in top_sets:
        for right in top_sets:
            overlap.loc[left, right] = len(top_sets[left] & top_sets[right]) / 15
    overlap_saved = pd.read_csv(RESULT_DIR / "跨配置前15重合率矩阵.csv", index_col=0)
    overlap_saved = overlap_saved.loc[overlap.index, overlap.columns]
    checks["cross_config_top15_overlap_recompute"] = np.allclose(overlap, overlap_saved, atol=1e-12)

    scenario = read("七场景完整排名.csv")
    checks["seven_scenarios_336_rows"] = scenario["scenario"].nunique() == 7 and len(scenario) == 336
    checks["scenario_five_each"] = (scenario.groupby("scenario")["scenario_top5"].sum() == 5).all()
    checks["scenario_ineligible_unranked"] = scenario.loc[~scenario["eligible_nonnegative"], "scenario_rank"].isna().all()
    checks["scenario_eligible_ranks_contiguous"] = scenario[scenario["eligible_nonnegative"]].groupby("scenario")["scenario_rank"].apply(lambda values: set(values) == set(range(1, len(values) + 1))).all()
    replacements = read("核心与边界产品前三替代.csv")
    checks["replacement_no_self"] = not (replacements["product_id"] == replacements["substitute_id"]).any()
    checks["replacement_shared_feasible_site"] = (replacements["shared_valid_site_count"] > 0).all()
    checks["replacement_at_most_three"] = (replacements.groupby("product_id").size() <= 3).all()

    adaptation = read("适配聚合对照.csv").set_index("product_id")
    raw_scores = matrix[product_ids].to_numpy(dtype=float)
    thresholds = sites["适配分阈值"].to_numpy(dtype=float)[:, None]
    mean_errors = []
    median_errors = []
    q20_errors = []
    coverage_errors = []
    threshold_coverage_errors = []
    for j, product_id in enumerate(product_ids):
        values = raw_scores[raw_scores[:, j] >= 0, j]
        if len(values):
            mean_errors.append(abs(values.mean() / 100 - adaptation.loc[product_id, "adapt_mean"]))
            median_errors.append(abs(np.median(values) / 100 - adaptation.loc[product_id, "adapt_median"]))
            q20_errors.append(abs(np.quantile(values, 0.2) / 100 - adaptation.loc[product_id, "adapt_q20"]))
        else:
            checks[f"{product_id}_conditional_stats_missing"] = adaptation.loc[product_id, ["adapt_mean", "adapt_median", "adapt_q20"]].isna().all()
        coverage_errors.append(abs(adaptation.loc[product_id, "adapt_coverage"] - (raw_scores[:, j] >= 0).mean()))
        threshold_coverage_errors.append(abs(adaptation.loc[product_id, "adapt_threshold_coverage"] - ((raw_scores[:, j] >= 0) & (raw_scores[:, j] >= thresholds[:, 0])).mean()))
    checks["adapt_threshold_coverage_differs_from_coverage"] = bool(
        not np.allclose(adaptation["adapt_threshold_coverage"], adaptation["adapt_coverage"])
        and int(((raw_scores >= 0) & (raw_scores >= thresholds)).sum()) == 418
    )
    metrics["adaptation_coverage_max_error"] = float(max(coverage_errors + threshold_coverage_errors))
    metrics["adaptation_mean_max_error"] = float(max(mean_errors))
    metrics["adaptation_median_max_error"] = float(max(median_errors))
    metrics["adaptation_q20_max_error"] = float(max(q20_errors))
    checks["adaptation_conditional_stats_recompute"] = max(mean_errors + median_errors + q20_errors + coverage_errors + threshold_coverage_errors) < 1e-12
    checks["minus_one_never_scored_zero"] = int((matrix[product_ids] == -1).sum().sum()) == 1121 and int((matrix[product_ids] == 0).sum().sum()) == 0

    manifest = json.loads((RESULT_DIR / "运行参数与版本.json").read_text(encoding="utf-8"))
    checks["input_hash_matches"] = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest() == manifest["input_sha256"]
    expected_paper_files = [
        "manifest.json",
        "图3_多模型评价前15与权重扰动稳定性.pdf",
        "图3_多模型评价前15与权重扰动稳定性.svg",
        "图3_多模型评价前15与权重扰动稳定性.png",
        "表3_候选产品评价指标体系与组合权重.tex",
        "表3_候选产品评价指标体系与组合权重.csv",
        "表4_全局前15名短名单与权重扰动稳定性.tex",
        "表4_全局前15名短名单与权重扰动稳定性.csv",
    ]
    checks["paper_deliverables_exist"] = all((PAPER_DIR / name).exists() and (PAPER_DIR / name).stat().st_size > 0 for name in expected_paper_files)
    qa_audit_path = RESULT_DIR / "图件质检" / "paper_assets_audit.json"
    checks["paper_assets_audit_passed"] = qa_audit_path.exists() and bool(json.loads(qa_audit_path.read_text(encoding="utf-8")).get("all_passed"))

    # 独立从清洗版 Excel 重算 21 项指标、预处理、平移熵权、CRITIC、组合权重与 4 模型统一排序（不导入主分析模块）
    products_c = products.copy()
    products_c.columns = [str(c).replace("\n", "") for c in products_c.columns]
    ind_df = pd.DataFrame(index=product_ids)
    src_map = {
        "dof": "自由度(DOF)", "payload": "额定负载(kg)", "speed": "移动速度(m/s)",
        "endurance": "续航(h)", "precision": "重复定位精度(mm)",
        "generalization": "智能泛化评分(0-100)", "price": "单价(万元/台)",
        "annual_maintenance": "年运维(万元/台·年)", "warranty": "质保(年)",
        "trl": "TRL成熟度", "capacity": "单台日均产能(单/日)",
    }
    p_idx = products_c.set_index("产品编号")
    for k, s_col in src_map.items():
        ind_df[k] = p_idx[s_col]
    ind_df["perception_level"] = p_idx["感知配置"].map(lambda t: 3 if "边缘算力" in t else (2 if "3D激光雷达" in t else 1))
    ind_df["ip_rating"] = p_idx["防护等级"].str.extract(r"(\d+)").astype(int)
    ind_df["explosion_cert"] = p_idx["防爆认证"].map({"否": 0, "是": 1})
    for k in ["adapt_availability", "adapt_coverage", "adapt_threshold_coverage", "adapt_mean", "adapt_median", "adapt_q20", "adapt_scene_balance"]:
        ind_df[k] = adaptation.loc[product_ids, k]
    ind_keys = weight_columns
    cost_keys = {"precision", "price", "annual_maintenance"}
    rate_keys = {"adapt_availability", "adapt_coverage", "adapt_threshold_coverage", "adapt_scene_balance"}
    w_mat = ind_df[ind_keys].to_numpy(float)
    for j, k in enumerate(ind_keys):
        na_m = np.isnan(w_mat[:, j])
        if na_m.any():
            w_mat[na_m, j] = np.nanmin(w_mat[:, j])
        if k != "explosion_cert" and k not in rate_keys and np.unique(w_mat[:, j]).size > 2:
            lo_p, hi_p = np.nanpercentile(w_mat[:, j], [5, 95])
            w_mat[:, j] = np.clip(w_mat[:, j], lo_p, hi_p)
        if k in cost_keys:
            w_mat[:, j] = -w_mat[:, j]
    y_ind = np.zeros_like(w_mat)
    for j in range(w_mat.shape[1]):
        col_v = w_mat[:, j]
        y_ind[:, j] = (col_v - col_v.min()) / (col_v.max() - col_v.min()) if (col_v.max() - col_v.min()) > 1e-15 else 0.5
    ys = y_ind + 0.50
    p_ent = ys / ys.sum(axis=0)
    ent_v = -(p_ent * np.log(p_ent)).sum(axis=0) / np.log(len(ys))
    div_v = np.maximum(0.0, 1.0 - ent_v)
    w_ent_ind = div_v / div_v.sum()
    c_mat = np.corrcoef(y_ind, rowvar=False)
    info_v = np.maximum(0.0, y_ind.std(axis=0, ddof=0) * (1.0 - c_mat).sum(axis=0))
    w_cr_ind = info_v / info_v.sum()
    w_tr_ind = read("基准权重方案.csv")["transparent"].to_numpy()
    w_comb_ind = 0.50 * w_tr_ind + 0.25 * w_ent_ind + 0.25 * w_cr_ind
    w_comb_ind /= w_comb_ind.sum()
    metrics["independent_weight_max_error"] = float(np.max(np.abs(w_comb_ind - base_weight)))
    checks["independent_weights_recomputed"] = metrics["independent_weight_max_error"] < 1e-10
    wt = y_ind * w_comb_ind
    db = np.sqrt(((wt - wt.max(0)) ** 2).sum(1))
    dw = np.sqrt(((wt - wt.min(0)) ** 2).sum(1))
    s_top = 100.0 * ((dw / np.maximum(db + dw, 1e-15)) - (dw / np.maximum(db + dw, 1e-15)).min()) / ((dw / np.maximum(db + dw, 1e-15)).max() - (dw / np.maximum(db + dw, 1e-15)).min())
    reg_ind = w_comb_ind * (y_ind.max(0) - y_ind) / np.maximum(y_ind.max(0) - y_ind.min(0), 1e-15)
    non_binary_ind = np.array([np.unique(y_ind[:, j]).size > 2 for j in range(y_ind.shape[1])])
    S_i = reg_ind.sum(1)
    R_i = reg_ind[:, non_binary_ind].max(1) if non_binary_ind.any() else reg_ind.max(1)
    q_vik = 0.5 * (S_i - S_i.min()) / (S_i.max() - S_i.min()) + 0.5 * (R_i - R_i.min()) / (R_i.max() - R_i.min())
    s_vik = 100.0 * ((1.0 - q_vik) - (1.0 - q_vik).min()) / ((1.0 - q_vik).max() - (1.0 - q_vik).min())
    diff_g = np.abs(y_ind - y_ind.max(0))
    gra_raw = ((diff_g.min() + 0.5 * diff_g.max()) / (diff_g + 0.5 * diff_g.max() + 1e-15)) @ w_comb_ind
    s_gra = 100.0 * (gra_raw - gra_raw.min()) / (gra_raw.max() - gra_raw.min())
    lin_raw = y_ind @ w_comb_ind
    s_lin = 100.0 * (lin_raw - lin_raw.min()) / (lin_raw.max() - lin_raw.min())
    u_ind = 0.25 * (s_top + s_vik + s_gra + s_lin)
    metrics["independent_unified_score_max_error"] = float(np.max(np.abs(u_ind - baseline["unified_score"].to_numpy())))
    checks["independent_four_models_recomputed"] = metrics["independent_unified_score_max_error"] < 1e-9
    top17_idx = baseline.nsmallest(17, "unified_rank").index.to_numpy()
    top17_R_unique = len(np.unique(np.round(R_i[top17_idx], 6)))
    metrics["vikor_top17_distinct_R"] = int(top17_R_unique)
    checks["vikor_nonexp_R_not_collapsed"] = top17_R_unique >= 5
    r47_u = int(baseline.loc[baseline["product_id"] == "R047", "unified_rank"].iloc[0])
    r48_u = int(baseline.loc[baseline["product_id"] == "R048", "unified_rank"].iloc[0])
    checks["zero_feasible_products_not_overestimated"] = (r47_u > 30) and (r48_u > 30)

    checks = {name: bool(passed) for name, passed in checks.items()}
    report = {
        "task_id": "MATHWEEKLY-SOLVE-20261127-01",
        "method": "独立读盘与原始Excel重算，不导入主分析模块",
        "all_passed": all(bool(value) for value in checks.values()),
        "check_count": len(checks),
        "checks": checks,
        "metrics": metrics,
    }
    (RESULT_DIR / "独立复核报告.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 同步刷新任务留痕与核心结果SHA-256记录，清理清洗前过期时间戳
    from datetime import datetime, timezone
    core_files = [
        "基准48款统一排序.csv",
        "全局前15.csv",
        "随机权重排名区间与前15概率.csv",
        "稳健核心条件推荐与模型敏感清单.csv",
        "七场景完整排名.csv",
        "单权重扰动摘要.csv",
        "指标簇扰动摘要.csv",
        "适配聚合对照.csv",
    ]
    repro = {
        "task_id": "MATHWEEKLY-SOLVE-20261127-01",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_sha256": manifest["input_sha256"],
        "all_passed": report["all_passed"],
        "files": [
            {"file": name, "sha256": hashlib.sha256((RESULT_DIR / name).read_bytes()).hexdigest()}
            for name in core_files
        ],
    }
    (RESULT_DIR / "复现一致性.json").write_text(json.dumps(repro, ensure_ascii=False, indent=2), encoding="utf-8")
    trace = {
        "task_id": "MATHWEEKLY-SOLVE-20261127-01",
        "verified_at": repro["generated_at"],
        "input_file": manifest["input_file"],
        "input_sha256": manifest["input_sha256"],
        "check_count": report["check_count"],
        "all_passed": report["all_passed"],
        "primary_outputs": [
            "04 问题二/02 结果/结果摘要.md",
            "04 问题二/02 结果/基准48款统一排序.csv",
            "04 问题二/03 论文使用的图和表/图3_多模型评价前15与权重扰动稳定性.pdf",
            "04 问题二/03 论文使用的图和表/表3_候选产品评价指标体系与组合权重.tex",
            "04 问题二/03 论文使用的图和表/表4_全局前15名短名单与权重扰动稳定性.tex",
        ],
    }
    (RESULT_DIR / "任务留痕.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"all_passed": report["all_passed"], "check_count": len(checks), "metrics": metrics}, ensure_ascii=False, indent=2))
    if not report["all_passed"]:
        failed = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"独立复核失败: {failed}")


if __name__ == "__main__":
    main()
