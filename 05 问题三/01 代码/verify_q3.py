#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pandas as pd

from solve_q3 import CODE_DIR, Instance, PAPER, RESULT, haversine


def close(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def verify():
    base = Instance.from_excel()
    upgraded = base.with_overrides(upgrade_all_performance=True)
    records = []
    allocation_files = sorted((RESULT / "representative_solutions").glob("*_采购分配明细.csv"))
    for file in allocation_files:
        name = file.name.replace("_采购分配明细.csv", "")
        ins = upgraded if name.startswith("structure_") else base
        allocation = pd.read_csv(file)
        sites = pd.read_csv(file.with_name(f"{name}_站点覆盖明细.csv"))
        summary = pd.read_csv(file.with_name(f"{name}_成本覆盖摘要.csv")).iloc[0]
        errors = []
        if allocation.empty:
            errors.append("空分配")
        if (allocation["采购台数"] <= 0).any() or not np.allclose(allocation["采购台数"], np.rint(allocation["采购台数"])):
            errors.append("采购台数非正整数")
        for row in allocation.itertuples():
            i = ins.sids.index(row.站点编号)
            j = ins.pids.index(row.产品编号)
            if not bool(ins.feasible_matrix[i, j]):
                errors.append(f"禁配:{row.站点编号}-{row.产品编号}")

        transfers = None
        if name == "structure_upgrade_shared_full" and (RESULT / "shared_upgrade_transfers.csv").exists():
            transfers = pd.read_csv(RESULT / "shared_upgrade_transfers.csv")

        for site_row in sites.itertuples():
            i = ins.sids.index(site_row.站点编号)
            subset = allocation[allocation["站点编号"] == site_row.站点编号]
            expected_units = int(subset["采购台数"].sum())
            capacity = sum(int(row.采购台数) * ins.q[ins.pids.index(row.产品编号)] for row in subset.itertuples())
            covered = min(ins.D[i], capacity)
            if transfers is not None:
                incoming = transfers[transfers["调入站点"] == site_row.站点编号]["任务量_单日"].sum()
                outgoing = transfers[transfers["调出站点"] == site_row.站点编号]["任务量_单日"].sum()
                covered = min(ins.D[i], capacity - outgoing + incoming)
            chargers = int(math.ceil(expected_units / 3))
            checks = [
                (site_row.采购台数, expected_units, "站台数"),
                (site_row.有效产能, capacity, "产能"),
                (site_row.覆盖任务量, covered, "覆盖"),
                (site_row.缺口, ins.D[i] - covered, "缺口"),
                (site_row.充电桩, chargers, "充电桩"),
            ]
            for actual, expected, label in checks:
                if not close(actual, expected):
                    errors.append(f"{site_row.站点编号}{label}:{actual}!={expected}")
            if expected_units > ins.U[i]:
                errors.append(f"{site_row.站点编号}超站台上限")

        net = allocation["补贴后采购支出"].sum()
        om = allocation["首年运维与电费"].sum()
        annual = net + 6 * sites["充电桩"].sum() + 8 * sites["是否启用"].sum() + om
        tco = allocation["六年TCO_不含站点充电分摊"].sum() + 6 * sites["充电桩"].sum() + 8 * sites["是否启用"].sum()
        if transfers is not None:
            transfer_annual = transfers["年转运成本_万元"].sum()
            for row in transfers.itertuples():
                i1, i2 = ins.sids.index(row.调出站点), ins.sids.index(row.调入站点)
                j_idx = ins.pids.index(row.产品编号)
                if ins.sites.loc[row.调出站点, "场景类别"] != ins.sites.loc[row.调入站点, "场景类别"]:
                    errors.append(f"跨场景转运:{row.调出站点}-{row.调入站点}")
                if not bool(ins.feasible_matrix[i2, j_idx]):
                    errors.append(f"调入站禁配:{row.调入站点}-{row.产品编号}")
                dist = haversine(
                    ins.sites.loc[row.调出站点, "经度(°E)"], ins.sites.loc[row.调出站点, "纬度(°N)"],
                    ins.sites.loc[row.调入站点, "经度(°E)"], ins.sites.loc[row.调入站点, "纬度(°N)"],
                )
                if not close(row.距离_km, dist):
                    errors.append(f"距离错误:{row.调出站点}-{row.调入站点}")
                if not close(row.年转运成本_万元, row.任务量_单日 * dist * 0.0365):
                    errors.append(f"转运成本错误:{row.调出站点}-{row.调入站点}")
                donor_rows = allocation[(allocation["站点编号"] == row.调出站点) & (allocation["产品编号"] == row.产品编号)]
                donor_capacity = sum(int(a.采购台数) * ins.q[ins.pids.index(a.产品编号)] for a in donor_rows.itertuples())
                product_out = transfers[
                    (transfers["调出站点"] == row.调出站点) & (transfers["产品编号"] == row.产品编号)
                ]["任务量_单日"].sum()
                if product_out > donor_capacity + 1e-6:
                    errors.append(f"逐产品转运容量违反:{row.调出站点}-{row.产品编号}")
                if row.任务量_单日 > ins.D[i2] + 1e-6:
                    errors.append(f"单笔转运超调入站需求:{row.调出站点}-{row.调入站点}")
            annual += transfer_annual
            tco += transfer_annual * sum((1.03 ** t) / (1.05 ** t) for t in range(6))

        aggregate_checks = [
            (summary["net_purchase"], net, "净采购"),
            (summary["first_om"], om, "首年运维"),
            (summary["annual_cost"], annual, "首年总成本"),
            (summary["tco6"], tco, "六年TCO"),
            (summary["covered_tasks"], sites["覆盖任务量"].sum(), "覆盖合计"),
            (summary["total_units"], sites["采购台数"].sum(), "总台数"),
            (summary["active_sites"], sites["是否启用"].sum(), "启用站数"),
        ]
        for actual, expected, label in aggregate_checks:
            if not close(actual, expected):
                errors.append(f"{label}:{actual}!={expected}")
        if annual > 4000 + 1e-6 or net > 3400 + 1e-6 or om > 900 + 1e-6:
            errors.append("预算约束违反")
        if not bool(summary["feasible"]) or float(summary["max_violation"]) > 1e-6:
            errors.append("摘要自身可行性标记异常")
        records.append({"方案ID": name, "分配行数": len(allocation), "检查通过": not errors, "错误": ";".join(errors)})

    # Single-objective two-stage lexicographic optimality check
    singles = pd.read_csv(RESULT / "single_objective_boundaries.csv")
    max_cov = float(singles.loc[singles["目标"] == "coverage", "covered_tasks"].iloc[0])
    opt_cost = float(singles.loc[singles["目标"] == "cost_at_max_coverage", "annual_cost"].iloc[0])
    for r in singles.itertuples():
        if close(r.covered_tasks, max_cov) and not close(r.annual_cost, opt_cost):
            records.append({"方案ID": f"单目标_{r.目标}", "分配行数": 0, "检查通过": False, "错误": f"未达最低成本:{r.annual_cost}!={opt_cost}"})

    budget_scan = pd.read_csv(RESULT / "budget_coverage_scan.csv")
    row_4000 = budget_scan[budget_scan["预算"] == 4000].iloc[0]
    if not close(row_4000["covered_tasks"], max_cov) or not close(row_4000["annual_cost"], opt_cost):
        records.append({"方案ID": "预算扫描_4000", "分配行数": 0, "检查通过": False, "错误": f"4000点未达最大覆盖最低成本:{row_4000['covered_tasks']}/{row_4000['annual_cost']}"})

    # GA convergence trajectory checks (pure GA vs local search separated)
    ga_runs = pd.read_csv(RESULT / "ga_multiseed_runs.csv")
    history = pd.read_csv(RESULT / "ga_convergence_by_generation.csv")
    for run in ga_runs.itertuples():
        seed_hist = history[history["seed"] == run.seed]
        ga_last = seed_hist[seed_hist["stage"] == "ga"].sort_values("generation").iloc[-1]
        ls_last = seed_hist[seed_hist["stage"] == "local_search"].iloc[-1]
        if not close(ga_last.best_objective, run.pure_ga_objective):
            records.append({"方案ID": f"GA_pure_{run.seed}", "分配行数": 0, "检查通过": False, "错误": "纯GA最终代与运行表不一致"})
        if not close(ls_last.best_objective, run.weighted_objective):
            records.append({"方案ID": f"GA_ls_{run.seed}", "分配行数": 0, "检查通过": False, "错误": "局部搜索后最终最优与运行表不一致"})
        if run.max_violation > 1e-6 or not bool(run.feasible):
            records.append({"方案ID": f"GA_seed_{run.seed}", "分配行数": 0, "检查通过": False, "错误": "GA最终解不可行"})

    small = pd.read_csv(RESULT / "small_instance_algorithm_comparison.csv")
    if small["与穷举绝对间隙"].abs().max() > 1e-8:
        records.append({"方案ID": "小规模算法对照", "分配行数": 0, "检查通过": False, "错误": "存在与穷举不一致"})

    struct_df = pd.read_csv(RESULT / "structure_scenario_comparison.csv")
    shared_row = struct_df[struct_df["结构情景"] == "产品升级_共享调度_硬全覆盖"].iloc[0]
    if int(shared_row["solver_status"]) != 0 or float(shared_row["solver_mip_gap"]) > 1e-6 or not bool(shared_row["feasible"]):
        records.append({"方案ID": "Q3-17共享情景", "分配行数": 0, "检查通过": False, "错误": "共享情景未达全局最优或不可行"})

    reg = pd.read_csv(RESULT / "experiment_registry.csv")
    expected_hash = hashlib.sha256(
        (CODE_DIR / "experiments.py").read_bytes() + (CODE_DIR / "solve_q3.py").read_bytes()
    ).hexdigest()
    if reg["代码版本SHA256"].iloc[0] != expected_hash:
        records.append({"方案ID": "代码版本哈希", "分配行数": 0, "检查通过": False, "错误": "experiment_registry哈希与当前代码不一致"})

    required = [
        "hard_coverage_infeasibility.csv", "single_objective_boundaries.csv", "pareto_front.csv",
        "budget_coverage_scan.csv", "coverage_cost_scan.csv", "constraint_relaxation.csv",
        "demand_preference_comparison.csv", "demand_preference_tight_budget.csv",
        "recommended_product_substitution.csv", "recommended_substitution_reoptimized.csv",
        "structure_scenario_comparison.csv", "nsga2_pareto_front.csv", "nsga2_quality_metrics.csv",
        "governance_and_shift_sensitivity.csv", "summary.md", "model_specification.md",
    ]
    for filename in required:
        if not (RESULT / filename).exists():
            records.append({"方案ID": filename, "分配行数": 0, "检查通过": False, "错误": "缺少必需结果"})

    # 新增：NSGA-II、GA+LS 优于贪心基线、mid_risk_compromise 严格中段性与治理敏感性检查
    nsga_pf = pd.read_csv(RESULT / "nsga2_pareto_front.csv")
    nsga_qm = pd.read_csv(RESULT / "nsga2_quality_metrics.csv").iloc[0]
    if (nsga_pf["max_violation"] > 1e-6).any() or not bool(nsga_pf["feasible"].all()) or float(nsga_qm["可行解率"]) < 1.0 - 1e-9:
        records.append({"方案ID": "NSGA2可行性", "分配行数": len(nsga_pf), "检查通过": False, "错误": "NSGA-II存在不可行解"})

    heur_obj = float(pd.read_csv(RESULT / "heuristic_comparison.csv").iloc[0]["weighted_objective"])
    if float(ga_runs["weighted_objective"].mean()) > heur_obj + 1e-9:
        records.append({"方案ID": "GA优于贪心", "分配行数": len(ga_runs), "检查通过": False, "错误": "混合GA+LS均值未优于简单贪心基线"})

    reps_df = pd.read_csv(RESULT / "representative_objectives.csv").set_index("实验")
    low_r = reps_df.loc["low_cost_85pct_attainable"]
    mid_r = reps_df.loc["mid_risk_compromise"]
    rec_r = reps_df.loc["recommended"]
    if not (
        float(low_r["annual_cost"]) < float(mid_r["annual_cost"]) < float(rec_r["annual_cost"])
        and float(low_r["covered_tasks"]) < float(mid_r["covered_tasks"]) < float(rec_r["covered_tasks"])
    ):
        records.append({"方案ID": "中段折中方案梯度", "分配行数": 0, "检查通过": False, "错误": "mid_risk_compromise未严格位于low_cost与recommended之间"})

    gov_df = pd.read_csv(RESULT / "governance_and_shift_sensitivity.csv")
    if (gov_df["solver_status"] != 0).any() or not bool(gov_df["feasible"].all()):
        records.append({"方案ID": "治理与双班敏感性", "分配行数": len(gov_df), "检查通过": False, "错误": "存在未求解成功或不可行记录"})

    for stem in ["图4_多目标帕累托与智能算法收敛检验"]:
        for ext in [".png", ".pdf", ".svg"]:
            fname = f"{stem}{ext}"
            if not (PAPER / fname).exists() or (PAPER / fname).stat().st_size < 1000:
                records.append({"方案ID": fname, "分配行数": 0, "检查通过": False, "错误": "中文论文图缺失或异常小"})
    for fname in [
        "表5_代表性折中方案与算法性能对照.tex",
        "表5_代表性折中方案与算法性能对照.csv",
        "表6_推荐采购分配方案汇总与抗断供检验.tex",
        "表6_推荐采购分配方案汇总与抗断供检验.csv",
        "manifest.json",
    ]:
        if not (PAPER / fname).exists() or (PAPER / fname).stat().st_size < 100:
            records.append({"方案ID": fname, "分配行数": 0, "检查通过": False, "错误": "中文论文表或清单缺失"})

    report = pd.DataFrame(records).drop_duplicates()
    report.to_csv(RESULT / "independent_validation.csv", index=False, encoding="utf-8-sig")
    failed = report[~report["检查通过"]]
    payload = {
        "representative_allocation_files": len(allocation_files),
        "validation_rows": len(report),
        "failed_rows": len(failed),
        "ga_runs": len(ga_runs),
        "pure_ga_hit_exact_rate": float(ga_runs["纯GA达到精确最优"].mean()),
        "ga_hit_exact_rate": float(ga_runs["达到精确最优"].mean()),
        "all_passed": failed.empty,
    }
    (RESULT / "validation_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if not failed.empty:
        print(failed.to_string(index=False))
        raise SystemExit(1)


if __name__ == "__main__":
    verify()
