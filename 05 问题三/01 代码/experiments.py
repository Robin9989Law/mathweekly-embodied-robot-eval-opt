from __future__ import annotations

import hashlib
import itertools
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from solve_q3 import (
    BaselineModel,
    Instance,
    LinearMILP,
    RESULT,
    SolveConfig,
    evaluate_solution,
    flat_metrics,
    get_scales,
    haversine,
    logger,
    priority_vector,
    save_solution_files,
    solve_objective,
)


def solver_row(experiment, sol, log, **extra):
    row = {"实验": experiment, **extra}
    if sol is not None:
        row.update(flat_metrics(sol))
    row.update({f"solver_{k}": v for k, v in log.items()})
    return row


def weighted_config(ins, scales, weights, priority, **kwargs):
    return SolveConfig(
        objective="weighted",
        weights=weights,
        priority=priority,
        coverage_scale=scales["coverage"],
        labor_scale=scales["labor"],
        risk_scale=scales["risk"],
        priority_scale=float(np.dot(priority, ins.D)),
        **kwargs,
    )


class FastWeightedEvaluator:
    """Vectorized batch feasibility checker, repairer, and objective evaluator for GA/local search."""

    def __init__(self, ins: Instance, cfg: SolveConfig):
        self.ins = ins
        self.cfg = cfg
        n_s, n_a = len(ins.sids), len(ins.arcs)
        self.n_s = n_s
        self.n_a = n_a
        self.n_sc = len(ins.scenes)
        self.arc_i = ins.arc_i
        self.arc_j = ins.arc_j
        self.arc_ub = ins.arc_ub
        self.arc_net = ins.net_price[self.arc_j]
        self.arc_om = ins.first_om[self.arc_i, self.arc_j]
        self.arc_ann = self.arc_net + self.arc_om
        self.site_cap_ub = np.floor(ins.U * cfg.site_cap_multiplier + 1e-9)

        self.M_site = np.zeros((n_s, n_a), dtype=float)
        self.M_cap = np.zeros((n_s, n_a), dtype=float)
        if n_a:
            self.M_site[self.arc_i, np.arange(n_a)] = 1.0
            self.M_cap[self.arc_i, np.arange(n_a)] = ins.q[self.arc_j]

        self.M_scene = np.zeros((self.n_sc, n_s), dtype=float)
        self.M_scene[ins.scene_index, np.arange(n_s)] = 1.0
        self.scene_D = self.M_scene @ ins.D

        w = cfg.weights
        ratio_hd = np.divide(ins.H, ins.D, out=np.zeros(n_s), where=ins.D > 0)
        priority = cfg.priority if cfg.priority is not None else np.ones(n_s)
        self.h_coeff = (
            -w.get("coverage", 0.0) / max(cfg.coverage_scale, 1e-9)
            - w.get("labor", 0.0) * ratio_hd / max(cfg.labor_scale, 1e-9)
            - w.get("risk", 0.0) * ins.risk / max(cfg.risk_scale, 1e-9)
            - w.get("priority", 0.0) * priority / max(cfg.priority_scale, 1e-9)
        )
        self.cost_coeff = w.get("cost", 0.0) / max(cfg.annual_budget, 1e-9)
        self.balance_coeff = w.get("balance", 0.0) / self.n_sc

    def evaluate_batch(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X_f = np.asarray(X, dtype=float)
        if X_f.ndim == 1:
            X_f = X_f[None, :]
        site_units = X_f @ self.M_site.T
        capacity = X_f @ self.M_cap.T
        covered = np.minimum(self.ins.D[None, :], capacity)
        net_purchase = X_f @ self.arc_net
        first_om = X_f @ self.arc_om
        chargers = np.ceil(site_units / self.cfg.charger_ratio)
        active = site_units > 0
        annual = (
            net_purchase
            + first_om
            + self.cfg.charger_cost * chargers.sum(axis=1)
            + self.cfg.station_cost * active.sum(axis=1)
        )
        cap_viol = np.maximum(site_units - self.site_cap_ub[None, :], 0.0).sum(axis=1)
        cov_viol = (
            np.maximum(0.0, self.cfg.coverage_target - covered.sum(axis=1))
            if self.cfg.coverage_target > 0
            else np.zeros(len(X_f))
        )
        feasible = (
            (annual <= self.cfg.annual_budget + 1e-7)
            & (net_purchase <= self.cfg.procurement_cap + 1e-7)
            & (first_om <= self.cfg.om_cap + 1e-7)
            & (cap_viol <= 1e-7)
            & (cov_viol <= 1e-7)
        )
        scene_cov = np.divide(
            covered @ self.M_scene.T,
            self.scene_D[None, :],
            out=np.zeros((len(X_f), self.n_sc)),
            where=self.scene_D[None, :] > 0,
        )
        shortfall_sum = np.maximum(0.0, 0.85 - scene_cov).sum(axis=1)
        weighted_obj = self.cost_coeff * annual + covered @ self.h_coeff + self.balance_coeff * shortfall_sum
        return feasible, weighted_obj, annual, covered.sum(axis=1)

    def _repair_single_infeasible(self, x: np.ndarray, rng) -> np.ndarray:
        x = x.copy()
        for _ in range(int(x.sum()) + 1):
            site_units = np.bincount(self.arc_i, weights=x, minlength=self.n_s)
            annual = float(
                np.dot(x, self.arc_ann)
                + self.cfg.charger_cost * np.ceil(site_units / self.cfg.charger_ratio).sum()
                + self.cfg.station_cost * np.count_nonzero(site_units)
            )
            purchase = float(np.dot(x, self.arc_net))
            operating = float(np.dot(x, self.arc_om))
            cap_violation = float(np.maximum(site_units - self.site_cap_ub, 0.0).sum())
            if (
                max(
                    annual - self.cfg.annual_budget,
                    purchase - self.cfg.procurement_cap,
                    operating - self.cfg.om_cap,
                    cap_violation,
                )
                <= 1e-7
            ):
                break
            occupied = np.flatnonzero(x > 0)
            if not len(occupied):
                break
            relief = np.maximum(self.arc_ann[occupied], 1e-6)
            if cap_violation > 0:
                overfull = np.flatnonzero(site_units > self.site_cap_ub)
                mask = np.isin(self.arc_i[occupied], overfull)
                relief = np.where(mask, relief * 1e6, 1e-12)
            chosen = rng.choice(occupied, p=relief / relief.sum())
            x[chosen] -= 1
        return x

    def repair_batch(self, X: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_clipped = np.clip(np.rint(X), 0, self.arc_ub[None, :]).astype(int)
        feasible, obj, _, _ = self.evaluate_batch(X_clipped)
        bad_idx = np.flatnonzero(~feasible)
        if len(bad_idx):
            for idx in bad_idx:
                X_clipped[idx] = self._repair_single_infeasible(X_clipped[idx], rng)
            feasible_re, obj_re, _, _ = self.evaluate_batch(X_clipped[bad_idx])
            feasible[bad_idx] = feasible_re
            obj[bad_idx] = obj_re
        return X_clipped, feasible, obj


def run_representatives(ins, scales):
    max_capacity = np.array(
        [ins.U[i] * max([ins.q[ins.arcs[k][1]] for k in ins.site_arcs[i]] or [0.0]) for i in range(len(ins.sids))]
    )
    priorities = {
        kind: priority_vector(ins, kind, max_capacity)
        for kind in ["task", "danger", "labor_cost", "human", "gap", "combined"]
    }
    specs = {
        "balanced": ({"cost": 0.20, "coverage": 0.30, "labor": 0.15, "risk": 0.15, "priority": 0.10, "balance": 0.10}, "task"),
        "coverage_preferred": ({"cost": 0.05, "coverage": 0.50, "labor": 0.05, "risk": 0.20, "priority": 0.15, "balance": 0.05}, "task"),
        "recommended": ({"cost": 0.15, "coverage": 0.25, "labor": 0.10, "risk": 0.20, "priority": 0.20, "balance": 0.10}, "combined"),
    }
    solutions, logs = {}, []
    low, log = solve_objective(ins, "cost", coverage_target=0.85 * scales["coverage"] - 1e-7)
    assert low and low["feasible"]
    solutions["low_cost"] = low
    logs.append(solver_row("low_cost_85pct_attainable", low, log))
    save_solution_files(ins, "low_cost", low)
    deployable_sites = sum(bool(ins.site_arcs[i]) for i in range(len(ins.sids)))
    empty_sites = len(ins.sids) - deployable_sites
    for name, (weights, preference) in specs.items():
        cfg = weighted_config(ins, scales, weights, priorities[preference])
        sol, log = BaselineModel(ins, cfg).solve()
        assert sol and sol["feasible"], (name, log)
        solutions[name] = sol
        logs.append(solver_row(name, sol, log, preference=preference, weights=json.dumps(weights)))
        save_solution_files(
            ins,
            name,
            sol,
            risk_label=f"基准仅{deployable_sites}站可部署；推荐不代表消除其余{empty_sites}站缺口或全部需求缺口",
        )

    # 中段成本—高风险折中方案（不改动既有4个核心方案）
    mid_sol, mid_log, mid_weights = None, None, None
    for cost_w, cov_w in [(0.35, 0.20), (0.38, 0.17), (0.42, 0.13), (0.32, 0.23)]:
        cand_w = {"cost": cost_w, "coverage": cov_w, "labor": 0.10, "risk": 0.25, "priority": 0.05, "balance": 0.05}
        cfg = weighted_config(ins, scales, cand_w, priorities["combined"])
        cand_sol, cand_log = BaselineModel(ins, cfg).solve()
        if (
            cand_sol
            and cand_sol["feasible"]
            and 2100.0 <= cand_sol["annual_cost"] <= 2750.0
            and cand_sol["high_risk_covered"] >= 100.0
            and abs(cand_sol["annual_cost"] - low["annual_cost"]) > 1.0
            and abs(cand_sol["annual_cost"] - solutions["recommended"]["annual_cost"]) > 1.0
        ):
            mid_sol, mid_log, mid_weights = cand_sol, cand_log, cand_w
            break
    assert mid_sol is not None and mid_sol["feasible"], "未找到合格的中段高风险折中方案"
    solutions["mid_risk_compromise"] = mid_sol
    logs.append(solver_row("mid_risk_compromise", mid_sol, mid_log, preference="combined", weights=json.dumps(mid_weights)))
    save_solution_files(
        ins,
        "mid_risk_compromise",
        mid_sol,
        risk_label=f"中段高风险折中方案；基准仅{deployable_sites}站可部署",
    )

    pd.DataFrame(logs).to_csv(RESULT / "representative_objectives.csv", index=False, encoding="utf-8-sig")
    return solutions, priorities, specs, max_capacity


def run_scans(ins, scales):
    all_solutions = []
    budget_rows = []
    budgets = list(range(0, 3201, 100)) + [3400, 3600, 3800, 4000]
    for b in budgets:
        sol, log = solve_objective(
            ins, "coverage", annual_budget=float(b), procurement_cap=0.85 * b, om_cap=min(900.0, float(b))
        )
        assert sol and sol["feasible"]
        all_solutions.append((f"budget_{b}", sol))
        budget_rows.append(solver_row("annual_budget", sol, log, 预算=b))
    budget_df = pd.DataFrame(budget_rows)
    budget_df["边际覆盖_任务每万元"] = budget_df["covered_tasks"].diff() / budget_df["预算"].diff()
    budget_df["边际成本_万元每任务"] = budget_df["预算"].diff() / budget_df["covered_tasks"].diff()
    budget_df.to_csv(RESULT / "budget_coverage_scan.csv", index=False, encoding="utf-8-sig")

    coverage_rows = []
    targets = np.linspace(0, scales["coverage"], 33)
    for target in targets:
        if target < 1e-9:
            cfg = SolveConfig(objective="cost")
            sol, log = BaselineModel(ins, cfg).solve()
        else:
            sol, log = solve_objective(ins, "cost", coverage_target=float(target) - 1e-7)
        assert sol and sol["feasible"]
        coverage_rows.append(solver_row("coverage_target", sol, log, 覆盖目标=target))
    coverage_df = pd.DataFrame(coverage_rows)
    coverage_df["区间边际成本_万元每任务"] = coverage_df["annual_cost"].diff() / coverage_df["covered_tasks"].diff()
    coverage_df.to_csv(RESULT / "coverage_cost_scan.csv", index=False, encoding="utf-8-sig")

    procurement_rows = []
    for cap in [0, 25, 50, 75, 100, 150, 200, 250, 300, 400, 500, 750, 1000, 1500, 2000, 2500, 3400]:
        sol, log = solve_objective(ins, "coverage", procurement_cap=cap)
        assert sol and sol["feasible"]
        procurement_rows.append(solver_row("procurement_cap", sol, log, 采购上限=cap))
    pd.DataFrame(procurement_rows).to_csv(RESULT / "procurement_cap_scan.csv", index=False, encoding="utf-8-sig")

    om_rows = []
    for cap in [0, 1, 2, 5, 10, 15, 20, 25, 30, 50, 100, 150, 200, 300, 900]:
        sol, log = solve_objective(ins, "coverage", om_cap=cap)
        assert sol and sol["feasible"]
        om_rows.append(solver_row("om_cap", sol, log, 运维上限=cap))
    pd.DataFrame(om_rows).to_csv(RESULT / "om_cap_scan.csv", index=False, encoding="utf-8-sig")

    scene_rows = []
    for rho in [0, 0.25, 0.50, 0.80, 0.85]:
        cfg = SolveConfig(objective="coverage")
        model = BaselineModel(ins, cfg)
        for scene in ins.scenes:
            ids = np.flatnonzero(ins.scene_index == ins.scenes.index(scene)).tolist()
            model.m.con({model.h[i]: 1 for i in ids}, lb=rho * ins.D[ids].sum())
        sol, log = model.solve()
        scene_rows.append(
            solver_row(
                "hard_scene_coverage",
                sol,
                log,
                场景覆盖率要求=rho,
                不可行原因="" if sol else "受无可行产品站点上界限制，该场景硬覆盖率要求不可行",
            )
        )
    pd.DataFrame(scene_rows).to_csv(RESULT / "scene_coverage_requirement_scan.csv", index=False, encoding="utf-8-sig")
    return all_solutions, budget_df, coverage_df


def run_pareto(ins, scales, representatives, scan_solutions):
    pool = [(name, sol) for name, sol in representatives.items()] + scan_solutions
    priority = priority_vector(ins, "task")
    rng = np.random.default_rng(20261127)
    weight_sets = [
        {"cost": 0.4, "coverage": 0.4, "labor": 0.05, "risk": 0.05, "priority": 0.05, "balance": 0.05},
        {"cost": 0.1, "coverage": 0.3, "labor": 0.3, "risk": 0.1, "priority": 0.1, "balance": 0.1},
        {"cost": 0.1, "coverage": 0.2, "labor": 0.1, "risk": 0.4, "priority": 0.1, "balance": 0.1},
        {"cost": 0.55, "coverage": 0.15, "labor": 0.05, "risk": 0.20, "priority": 0.02, "balance": 0.03},
        {"cost": 0.45, "coverage": 0.20, "labor": 0.05, "risk": 0.25, "priority": 0.02, "balance": 0.03},
        {"cost": 0.30, "coverage": 0.20, "labor": 0.05, "risk": 0.35, "priority": 0.05, "balance": 0.05},
        {"cost": 0.25, "coverage": 0.20, "labor": 0.05, "risk": 0.40, "priority": 0.05, "balance": 0.05},
        {"cost": 0.65, "coverage": 0.15, "labor": 0.05, "risk": 0.10, "priority": 0.02, "balance": 0.03},
        {"cost": 0.72, "coverage": 0.10, "labor": 0.03, "risk": 0.10, "priority": 0.02, "balance": 0.03},
    ]
    for values in rng.dirichlet(np.ones(6), 20):
        weight_sets.append(dict(zip(["cost", "coverage", "labor", "risk", "priority", "balance"], values)))
    for k, weights in enumerate(weight_sets):
        cfg = weighted_config(ins, scales, weights, priority)
        sol, _ = BaselineModel(ins, cfg).solve()
        assert sol and sol["feasible"]
        pool.append((f"weighted_{k:02d}", sol))
    rows = [{"方案ID": name, **flat_metrics(sol)} for name, sol in pool]
    df = pd.DataFrame(rows).drop_duplicates(subset=["annual_cost", "covered_tasks", "labor_equiv", "high_risk_covered"])
    values = df[["annual_cost", "covered_tasks", "high_risk_covered"]].to_numpy()
    keep = []
    for i, v in enumerate(values):
        dominated = False
        for j, u in enumerate(values):
            if i == j:
                continue
            no_worse = u[0] <= v[0] + 1e-7 and np.all(u[1:] >= v[1:] - 1e-7)
            strictly = u[0] < v[0] - 1e-7 or np.any(u[1:] > v[1:] + 1e-7)
            if no_worse and strictly:
                dominated = True
                break
        keep.append(not dominated)
    df["帕累托非支配"] = keep
    df.sort_values(["annual_cost", "covered_tasks"]).to_csv(
        RESULT / "multiobjective_candidate_pool.csv", index=False, encoding="utf-8-sig"
    )
    df[df["帕累托非支配"]].to_csv(RESULT / "pareto_front.csv", index=False, encoding="utf-8-sig")
    return df


def run_preferences(ins, scales, priorities):
    rows, priority_rows = [], []
    weights = {"cost": 0.15, "coverage": 0.10, "priority": 0.60, "balance": 0.15}
    for kind, priority in priorities.items():
        cfg = weighted_config(ins, scales, weights, priority)
        sol, log = BaselineModel(ins, cfg).solve()
        assert sol and sol["feasible"]
        rows.append(solver_row("demand_preference", sol, log, 偏好=kind, 权重=json.dumps(weights)))
        order = np.argsort(-priority)
        for rank, i in enumerate(order, 1):
            priority_rows.append({
                "偏好": kind,
                "排名": rank,
                "站点编号": ins.sids[i],
                "场景类别": ins.sites.loc[ins.sids[i], "场景类别"],
                "优先值": priority[i],
                "本方案采购台数": sol["site_units"][i],
                "本方案覆盖率": sol["coverage_ratio"][i],
            })
        save_solution_files(ins, f"preference_{kind}", sol, risk_label="需求偏好加权情景，不是新增硬约束")
    pd.DataFrame(rows).to_csv(RESULT / "demand_preference_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(priority_rows).to_csv(RESULT / "demand_preference_station_ranks.csv", index=False, encoding="utf-8-sig")

    # Tight budget (1500万) check to verify preference differentiation when sites are not saturated
    tight_rows = []
    tight_solutions = {}
    for kind, priority in priorities.items():
        cfg = weighted_config(
            ins, scales, weights, priority,
            annual_budget=1500.0, procurement_cap=1275.0, om_cap=900.0,
        )
        sol, log = BaselineModel(ins, cfg).solve()
        assert sol and sol["feasible"]
        tight_solutions[kind] = sol["units"]
        mix = ";".join(
            f"{ins.sids[i]}:{ins.pids[j]}×{int(sol['units'][i, j])}"
            for i, j in zip(*np.nonzero(sol["units"] > 0))
        )
        tight_rows.append(
            solver_row(
                "demand_preference_tight_1500",
                sol,
                log,
                偏好=kind,
                权重=json.dumps(weights),
                预算上限=1500.0,
                采购明细=mix,
                相对task_L1台数差=int(np.abs(sol["units"] - tight_solutions["task"]).sum()),
            )
        )
    pd.DataFrame(tight_rows).to_csv(RESULT / "demand_preference_tight_budget.csv", index=False, encoding="utf-8-sig")


def run_relaxations_and_substitution(ins, scales, recommended, priorities):
    baseline, baseline_log = solve_objective(ins, "cost", coverage_target=scales["coverage"] - 1e-7)
    rows = [solver_row("baseline", baseline, baseline_log, 放松="无")]
    variants = {
        "站点上限×2": {"site_cap_multiplier": 2.0},
        "首年运维不限": {"om_cap": 1e9},
        "充电配套免费": {"charger_cost": 0.0},
        "采购支出不限": {"procurement_cap": 1e9},
        "年度总预算不限": {"annual_budget": 1e9, "procurement_cap": 1e9, "om_cap": 1e9},
    }
    for name, kwargs in variants.items():
        sol, log = solve_objective(ins, "cost", coverage_target=scales["coverage"] - 1e-7, **kwargs)
        assert sol and sol["feasible"]
        rows.append(
            solver_row(
                "relaxation",
                sol,
                log,
                放松=name,
                覆盖增量=sol["covered_tasks"] - baseline["covered_tasks"],
                成本变化=sol["annual_cost"] - baseline["annual_cost"],
            )
        )
    perf_cases = [
        ("负载门槛系数0.95", {"load_requirement_scale": 0.95}),
        ("负载门槛系数0.90", {"load_requirement_scale": 0.90}),
        ("负载门槛系数0.80", {"load_requirement_scale": 0.80}),
        ("负载门槛系数0.0", {"load_requirement_scale": 0.0}),
        ("精度上限系数1.20", {"precision_requirement_scale": 1.20}),
        ("精度上限系数1.50", {"precision_requirement_scale": 1.50}),
        ("精度上限不限", {"precision_requirement_scale": 1e6}),
        ("续航门槛系数0.80", {"battery_requirement_scale": 0.80}),
        ("续航门槛系数0.0", {"battery_requirement_scale": 0.0}),
        ("泛化门槛系数0.85", {"generalization_requirement_scale": 0.85}),
        ("适配分门槛系数0.90", {"fit_requirement_scale": 0.90}),
        ("全部性能指标放宽", {"upgrade_all_performance": True}),
    ]
    for label, override_kwargs in perf_cases:
        changed = ins.with_overrides(**override_kwargs)
        new_scales, _ = get_scales(changed)
        sol, log = solve_objective(changed, "cost", coverage_target=new_scales["coverage"] - 1e-7)
        assert sol and sol["feasible"]
        rows.append(
            solver_row(
                "performance_requirement_relaxation",
                sol,
                log,
                放松=label,
                可行弧数=len(changed.arcs),
                无可行产品站点数=sum(not changed.site_arcs[i] for i in range(len(changed.sids))),
                覆盖增量=sol["covered_tasks"] - baseline["covered_tasks"],
                成本变化=sol["annual_cost"] - baseline["annual_cost"],
            )
        )
    pd.DataFrame(rows).to_csv(RESULT / "constraint_relaxation.csv", index=False, encoding="utf-8-sig")

    # Layer 1: fixed-other-sites single-site substitution table
    substitution_rows = []
    reopt_rows = []
    rec_weights = {"cost": 0.15, "coverage": 0.25, "labor": 0.10, "risk": 0.20, "priority": 0.20, "balance": 0.10}
    nz_i, nz_j = np.nonzero(recommended["units"] > 0)
    for i, j in zip(nz_i.tolist(), nz_j.tolist()):
        sid, pid = ins.sids[i], ins.pids[j]
        original_units = int(recommended["units"][i, j])
        for jj, alternative in enumerate(ins.pids):
            if not ins.feasible_matrix[i, jj]:
                continue
            trial = recommended["units"].copy()
            trial[i, j] = 0
            trial[i, jj] = original_units if alternative == pid else min(int(ins.U[i]), int(math.ceil(ins.D[i] / ins.q[jj])))
            x = np.array([trial[ii, jj2] for ii, jj2 in ins.arcs], dtype=int)
            cfg = weighted_config(ins, scales, {}, np.ones(len(ins.sids)))
            evaluated = evaluate_solution(ins, x, cfg)
            substitution_rows.append({
                "站点编号": sid,
                "原产品": pid,
                "原台数": original_units,
                "替代产品": alternative,
                "替代后台数": int(trial[i, jj]),
                "覆盖任务量": evaluated["covered"][i],
                "是否达到原站覆盖": evaluated["covered"][i] >= recommended["covered"][i] - 1e-7,
                "年成本变化_其他配置不变": evaluated["annual_cost"] - recommended["annual_cost"],
                "预算可行": evaluated["feasible"],
                "是否原产品": alternative == pid,
            })

        # Layer 2: full-model reoptimization after disabling arc (sid, pid)
        mat_sub = ins.matrix.copy()
        mat_sub.loc[sid, pid] = -1.0
        ins_sub = Instance(ins.products, ins.sites, mat_sub, ins.danger, ins.policy)
        sub_cfg = weighted_config(ins_sub, scales, rec_weights, priorities["combined"])
        sub_sol, sub_log = BaselineModel(ins_sub, sub_cfg).solve()
        assert sub_sol and sub_sol["feasible"]
        site_mix = ";".join(
            f"{ins_sub.pids[jj2]}×{int(sub_sol['units'][i, jj2])}"
            for jj2 in np.flatnonzero(sub_sol["units"][i] > 0)
        )
        reopt_rows.append(
            solver_row(
                "arc_substitution_reoptimized",
                sub_sol,
                sub_log,
                禁用站点=sid,
                原产品=pid,
                原台数=original_units,
                重优化后该站配置=site_mix or "未部署",
                成本变化=sub_sol["annual_cost"] - recommended["annual_cost"],
                覆盖变化=sub_sol["covered_tasks"] - recommended["covered_tasks"],
            )
        )
    pd.DataFrame(substitution_rows).to_csv(RESULT / "recommended_product_substitution.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(reopt_rows).to_csv(RESULT / "recommended_substitution_reoptimized.csv", index=False, encoding="utf-8-sig")

    removal_rows = []
    selected = [pid for j, pid in enumerate(ins.pids) if recommended["units"][:, j].sum() > 0]
    for pid in selected:
        changed = ins.with_overrides(removed_products={pid})
        new_scales, _ = get_scales(changed)
        cfg_rem = weighted_config(changed, scales, rec_weights, priorities["combined"])
        sol, log = BaselineModel(changed, cfg_rem).solve()
        removal_rows.append(
            solver_row(
                "product_removal",
                sol,
                log,
                移除产品=pid,
                覆盖损失=scales["coverage"] - new_scales["coverage"],
                覆盖变化_相对推荐=(sol["covered_tasks"] - recommended["covered_tasks"]) if sol else np.nan,
                成本变化=(sol["annual_cost"] - recommended["annual_cost"]) if sol else np.nan,
            )
        )
    unit_totals = sorted(
        [(int(recommended["units"][:, j].sum()), pid) for j, pid in enumerate(ins.pids) if recommended["units"][:, j].sum() > 0],
        key=lambda item: (-item[0], item[1]),
    )
    top2_removed = {pid for _, pid in unit_totals[:2]}
    for removed_set in ([top2_removed] if len(top2_removed) == 2 else []):
        changed = ins.with_overrides(removed_products=removed_set)
        new_scales, _ = get_scales(changed)
        cfg_rem = weighted_config(changed, scales, rec_weights, priorities["combined"])
        sol, log = BaselineModel(changed, cfg_rem).solve()
        removal_rows.append(
            solver_row(
                "joint_product_removal",
                sol,
                log,
                移除产品="+".join(sorted(removed_set)),
                覆盖损失=scales["coverage"] - new_scales["coverage"],
                覆盖变化_相对推荐=(sol["covered_tasks"] - recommended["covered_tasks"]) if sol else np.nan,
                成本变化=(sol["annual_cost"] - recommended["annual_cost"]) if sol else np.nan,
            )
        )
    pd.DataFrame(removal_rows).to_csv(RESULT / "recommended_product_removal.csv", index=False, encoding="utf-8-sig")

    price_rows = []
    price_cases = [("全部产品", None, 0.85), ("全部产品", None, 1.15)]
    price_cases += [(pid, pid, factor) for pid in selected for factor in [0.85, 1.15]]
    for label, pid, factor in price_cases:
        multipliers = {p: factor for p in ins.pids} if pid is None else {pid: factor}
        changed = ins.with_overrides(price_multipliers=multipliers)
        cfg = weighted_config(changed, scales, rec_weights, priorities["combined"])
        sol, log = BaselineModel(changed, cfg).solve()
        assert sol and sol["feasible"]
        price_rows.append(
            solver_row(
                "price_perturbation",
                sol,
                log,
                扰动对象=label,
                价格系数=factor,
                相对推荐成本变化=sol["annual_cost"] - recommended["annual_cost"],
                采购结构是否变化=not np.array_equal(sol["units"], recommended["units"]),
            )
        )
    pd.DataFrame(price_rows).to_csv(RESULT / "recommended_price_perturbation.csv", index=False, encoding="utf-8-sig")


def repair_genotype(ins, x, cfg, rng, evaluator: FastWeightedEvaluator | None = None):
    ev = evaluator or FastWeightedEvaluator(ins, cfg)
    x_clipped = np.clip(np.rint(x), 0, ins.arc_ub).astype(int)
    feasible, _, _, _ = ev.evaluate_batch(x_clipped)
    if not feasible[0]:
        x_clipped = ev._repair_single_infeasible(x_clipped, rng)
    return x_clipped, evaluate_solution(ins, x_clipped, cfg)


def greedy_heuristic(ins, cfg):
    ev = FastWeightedEvaluator(ins, cfg)
    x = np.zeros(len(ins.arcs), dtype=int)
    rng = np.random.default_rng(0)
    feasible, obj, _, _ = ev.evaluate_batch(x)
    if not feasible[0]:
        x = ev._repair_single_infeasible(x, rng)
        feasible, obj, _, _ = ev.evaluate_batch(x)
    best_value = float(obj[0])
    evaluations = 1
    while True:
        addable = np.flatnonzero(x < ins.arc_ub)
        if not len(addable):
            break
        candidates = np.repeat(x[None, :], len(addable), axis=0)
        candidates[np.arange(len(addable)), addable] += 1
        cand_x, cand_feas, cand_obj = ev.repair_batch(candidates, rng)
        evaluations += len(addable)
        valid_idx = np.flatnonzero(cand_feas & (cand_obj < best_value - 1e-10))
        if not len(valid_idx):
            break
        winner = valid_idx[int(np.argmin(cand_obj[valid_idx]))]
        x = cand_x[winner]
        best_value = float(cand_obj[winner])
    sol = evaluate_solution(ins, x, cfg)
    return sol, {"evaluations": evaluations, "feasible": sol["feasible"]}


def local_unit_improvement(ins, cfg, x, sol, rng, max_rounds=30, evaluator: FastWeightedEvaluator | None = None):
    ev = evaluator or FastWeightedEvaluator(ins, cfg)
    x = np.asarray(x, dtype=int).copy()
    best_value = float(sol["weighted_objective"])
    evaluations = 0
    n_s = len(ins.sids)
    site_arc_arrays = [np.array(ins.site_arcs[i], dtype=int) for i in range(n_s)]
    for _ in range(max_rounds):
        candidate_list = []
        # 1. 单弧减1、单弧加1、同站跨弧替换
        moves = [(k, None) for k in range(len(ins.arcs)) if x[k] > 0]
        moves += [(None, k) for k in range(len(ins.arcs)) if x[k] < ins.arc_ub[k]]
        for source in np.flatnonzero(x > 0):
            i = ins.arcs[source][0]
            for target in ins.site_arcs[i]:
                if target != source and x[target] < ins.arc_ub[target]:
                    moves.append((int(source), int(target)))
        if moves:
            rng.shuffle(moves)
            base_cands = np.repeat(x[None, :], len(moves), axis=0)
            for row_idx, (source, target) in enumerate(moves):
                if source is not None:
                    base_cands[row_idx, source] -= 1
                if target is not None:
                    base_cands[row_idx, target] += 1
            candidate_list.append(base_cands)

        # 2. 同站单机型重配邻域（清空 / 改为单弧1台或满需台数）
        site_rows = []
        for i in range(n_s):
            arcs_i = site_arc_arrays[i]
            if not len(arcs_i):
                continue
            cur_seg = x[arcs_i]
            if cur_seg.sum() > 0:
                cand = x.copy()
                cand[arcs_i] = 0
                site_rows.append(cand)
            for k in arcs_i:
                j = ins.arc_j[k]
                full_u = min(int(ins.arc_ub[k]), int(math.ceil(ins.D[i] / ins.q[j])))
                for u_val in ({1, full_u}):
                    if x[k] == u_val and cur_seg.sum() == u_val:
                        continue
                    cand = x.copy()
                    cand[arcs_i] = 0
                    cand[k] = u_val
                    site_rows.append(cand)
        if site_rows:
            candidate_list.append(np.asarray(site_rows, dtype=int))

        if not candidate_list:
            break
        candidates = np.vstack(candidate_list)
        cand_x, cand_feas, cand_obj = ev.repair_batch(candidates, rng)
        evaluations += len(candidates)
        valid_idx = np.flatnonzero(cand_feas & (cand_obj < best_value - 1e-10))
        if not len(valid_idx):
            break
        winner = valid_idx[int(np.argmin(cand_obj[valid_idx]))]
        x = cand_x[winner]
        best_value = float(cand_obj[winner])
    final_sol = evaluate_solution(ins, x, cfg)
    return x, final_sol, evaluations


def _site_block_mutate(child: np.ndarray, ins: Instance, site_arc_arrays: list[np.ndarray], deployable_sites: list[int], site_mut_prob: float, rng) -> np.ndarray:
    for i in deployable_sites:
        if rng.random() >= site_mut_prob:
            continue
        arcs_i = site_arc_arrays[i]
        op = rng.random()
        active_in_site = arcs_i[child[arcs_i] > 0]
        if op < 0.45 and len(arcs_i) >= 2 and len(active_in_site) > 0:
            # 站内机型替换：已启弧减1，另一合法弧加1
            s = int(rng.choice(active_in_site))
            others = arcs_i[arcs_i != s]
            t = int(rng.choice(others))
            child[s] -= 1
            child[t] = min(int(child[t]) + 1, int(ins.arc_ub[t]))
        elif op < 0.80:
            # 站内随机弧 ±1
            k = int(rng.choice(arcs_i))
            step = -1 if rng.random() < 0.5 else 1
            child[k] = min(max(int(child[k]) + step, 0), int(ins.arc_ub[k]))
        else:
            # 站内重置为0或单弧配置
            child[arcs_i] = 0
            if rng.random() < 0.75:
                k = int(rng.choice(arcs_i))
                j = ins.arc_j[k]
                full_u = min(int(ins.arc_ub[k]), int(math.ceil(ins.D[i] / ins.q[j])))
                child[k] = full_u if rng.random() < 0.40 else 1
    return child


def genetic_algorithm(ins, cfg, seed, pop_size=100, generations=200, mutation_rate=None):
    rng = np.random.default_rng(seed)
    ev = FastWeightedEvaluator(ins, cfg)
    n = len(ins.arcs)
    n_s = len(ins.sids)
    site_arc_arrays = [np.array(ins.site_arcs[i], dtype=int) for i in range(n_s)]
    deployable_sites = [i for i in range(n_s) if len(site_arc_arrays[i]) > 0]
    site_mut_prob = 2.5 / max(len(deployable_sites), 1)

    population = np.zeros((pop_size, n), dtype=int)
    for row_idx in range(1, pop_size):
        p_site = float(rng.uniform(0.55, 1.0))
        for i in deployable_sites:
            if rng.random() < p_site:
                arcs_i = site_arc_arrays[i]
                k = int(rng.choice(arcs_i))
                j = ins.arc_j[k]
                full_u = min(int(ins.arc_ub[k]), int(math.ceil(ins.D[i] / ins.q[j])))
                population[row_idx, k] = full_u if rng.random() < 0.35 else 1

    start = time.perf_counter()
    population, _, fitness = ev.repair_batch(population, rng)
    history = []
    best_x = None
    best_fitness = np.inf
    evaluations = pop_size

    # Initial best solution tracking (using fast scalar evaluation only when best improves)
    best_annual = 0.0
    best_covered = 0.0
    for generation in range(generations + 1):
        best_idx = int(np.argmin(fitness))
        if best_x is None or fitness[best_idx] < best_fitness - 1e-12:
            best_x = population[best_idx].copy()
            best_fitness = float(fitness[best_idx])
            _, _, ann_arr, cov_arr = ev.evaluate_batch(best_x)
            best_annual = float(ann_arr[0])
            best_covered = float(cov_arr[0])
        history.append({
            "seed": seed,
            "pop_size": pop_size,
            "generation": generation,
            "stage": "ga",
            "best_objective": best_fitness,
            "generation_best": float(fitness[best_idx]),
            "population_mean": float(fitness.mean()),
            "best_annual_cost": best_annual,
            "best_covered_tasks": best_covered,
            "best_max_violation": 0.0,
            "evaluations": evaluations,
            "seconds": time.perf_counter() - start,
            "local_search_applied": False,
            "local_search_evaluations": 0,
        })
        if generation == generations:
            break

        elite_indices = np.argsort(fitness)[:2]
        elite_x = population[elite_indices].copy()
        elite_fit = fitness[elite_indices].copy()

        children = np.empty((pop_size - 2, n), dtype=int)
        for c_idx in range(pop_size - 2):
            c1 = rng.choice(pop_size, size=3, replace=False)
            p1 = population[c1[int(np.argmin(fitness[c1]))]]
            c2 = rng.choice(pop_size, size=3, replace=False)
            p2 = population[c2[int(np.argmin(fitness[c2]))]]
            site_mask = rng.random(n_s) < 0.5
            gene_mask = site_mask[ins.arc_i]
            child = np.where(gene_mask, p1, p2)
            children[c_idx] = _site_block_mutate(child, ins, site_arc_arrays, deployable_sites, site_mut_prob, rng)

        children, _, child_fit = ev.repair_batch(children, rng)
        population = np.vstack([elite_x, children])
        fitness = np.concatenate([elite_fit, child_fit])
        evaluations += pop_size - 2

    pure_ga_sol = evaluate_solution(ins, best_x, cfg)
    pure_ga_seconds = time.perf_counter() - start

    # Separate post-GA local search phase (logged without overwriting the pure-GA trajectory)
    ls_x, best_sol, local_evaluations = local_unit_improvement(ins, cfg, best_x, pure_ga_sol, rng, evaluator=ev)
    evaluations += local_evaluations
    total_seconds = time.perf_counter() - start
    history.append({
        "seed": seed,
        "pop_size": pop_size,
        "generation": generations,
        "stage": "local_search",
        "best_objective": best_sol["weighted_objective"],
        "generation_best": best_sol["weighted_objective"],
        "population_mean": float(fitness.mean()),
        "best_annual_cost": best_sol["annual_cost"],
        "best_covered_tasks": best_sol["covered_tasks"],
        "best_max_violation": best_sol["max_violation"],
        "evaluations": evaluations,
        "seconds": total_seconds,
        "local_search_applied": True,
        "local_search_evaluations": local_evaluations,
    })
    info = {
        "seconds": total_seconds,
        "pure_ga_seconds": pure_ga_seconds,
        "evaluations": evaluations,
        "local_search_evaluations": local_evaluations,
        "pure_ga_objective": pure_ga_sol["weighted_objective"],
        "pure_ga_active_sites": pure_ga_sol["active_sites"],
        "pure_ga_total_units": pure_ga_sol["total_units"],
        "pure_ga_covered_tasks": pure_ga_sol["covered_tasks"],
        "pure_ga_coverage_rate": pure_ga_sol["coverage_rate"],
        "pure_ga_annual_cost": pure_ga_sol["annual_cost"],
        "pure_ga_tco6": pure_ga_sol["tco6"],
        "pure_ga_labor_equiv": pure_ga_sol["labor_equiv"],
        "pure_ga_high_risk_covered": pure_ga_sol["high_risk_covered"],
        "pure_ga_coverage_gini_sites": pure_ga_sol["coverage_gini_sites"],
        "pure_ga_coverage_gini_scenes": pure_ga_sol["coverage_gini_scenes"],
        "local_search_improved": best_sol["weighted_objective"] < pure_ga_sol["weighted_objective"] - 1e-10,
    }
    return best_sol, pd.DataFrame(history), info


def run_algorithm_comparison(ins, scales, priorities, quick=False):
    weights = {"cost": 0.15, "coverage": 0.25, "labor": 0.10, "risk": 0.20, "priority": 0.20, "balance": 0.10}
    cfg = weighted_config(ins, scales, weights, priorities["combined"])
    exact, exact_log = BaselineModel(ins, cfg).solve()
    assert exact and exact["feasible"] and exact_log["status"] == 0

    heuristic, heuristic_log = greedy_heuristic(ins, cfg)
    heuristic_row = {
        "算法": "简单贪心增台",
        **flat_metrics(heuristic),
        **heuristic_log,
        "最优性间隙": heuristic["weighted_objective"] - exact["weighted_objective"],
    }
    pd.DataFrame([heuristic_row]).to_csv(RESULT / "heuristic_comparison.csv", index=False, encoding="utf-8-sig")

    seeds = list(range(20261127, 20261127 + (4 if quick else 12)))
    runs, histories = [], []
    for seed in seeds:
        sol, history, info = genetic_algorithm(
            ins, cfg, seed, pop_size=50 if quick else 100, generations=60 if quick else 200
        )
        histories.append(history)
        pure_gap = info["pure_ga_objective"] - exact["weighted_objective"]
        abs_gap = sol["weighted_objective"] - exact["weighted_objective"]
        runs.append({
            "算法": "整数遗传算法+末代局部搜索",
            "seed": seed,
            **flat_metrics(sol),
            **info,
            "精确目标": exact["weighted_objective"],
            "纯GA绝对间隙": pure_gap,
            "纯GA达到精确最优": abs(pure_gap) < 1e-8,
            "绝对间隙": abs_gap,
            "相对间隙": abs_gap / max(abs(exact["weighted_objective"]), 1e-9),
            "达到精确最优": abs(abs_gap) < 1e-8,
        })
    pd.concat(histories, ignore_index=True).to_csv(
        RESULT / "ga_convergence_by_generation.csv", index=False, encoding="utf-8-sig"
    )
    run_df = pd.DataFrame(runs)
    run_df.to_csv(RESULT / "ga_multiseed_runs.csv", index=False, encoding="utf-8-sig")
    stats = run_df[
        ["weighted_objective", "pure_ga_objective", "annual_cost", "covered_tasks", "seconds", "纯GA绝对间隙", "绝对间隙"]
    ].agg(["min", "mean", "std", "max"])
    stats.to_csv(RESULT / "ga_multiseed_statistics.csv", encoding="utf-8-sig")
    exact_row = {"算法": "HiGHS精确MILP_相同目标", **flat_metrics(exact), **exact_log}
    pd.DataFrame([exact_row]).to_csv(RESULT / "ga_exact_comparison.csv", index=False, encoding="utf-8-sig")

    # 1500万紧预算下纯GA vs GA+LS 基准对照（揭示紧约束耦合时的局部搜索局限）
    tight_cfg = weighted_config(ins, scales, weights, priorities["combined"], annual_budget=1500.0, procurement_cap=1275.0, om_cap=900.0)
    tight_exact, _ = BaselineModel(ins, tight_cfg).solve()
    tight_ga_rows = []
    for seed in seeds[:3]:
        tsol, _, tinfo = genetic_algorithm(ins, tight_cfg, seed, pop_size=50 if quick else 100, generations=60 if quick else 200)
        pure_t_gap = tinfo["pure_ga_objective"] - tight_exact["weighted_objective"]
        ls_t_gap = tsol["weighted_objective"] - tight_exact["weighted_objective"]
        tight_ga_rows.append({
            "seed": seed, "精确最优目标": tight_exact["weighted_objective"],
            "纯GA目标": tinfo["pure_ga_objective"], "纯GA间隙": pure_t_gap, "纯GA命中": abs(pure_t_gap) < 1e-8,
            "GALS目标": tsol["weighted_objective"], "GALS间隙": ls_t_gap, "GALS命中": abs(ls_t_gap) < 1e-8,
            "覆盖任务量": tsol["covered_tasks"], "首年支出": tsol["annual_cost"],
        })
    pd.DataFrame(tight_ga_rows).to_csv(RESULT / "ga_tight_1500_benchmark.csv", index=False, encoding="utf-8-sig")

    parameter_rows = []
    for pop, generations in [(30, 60), (60, 100), (100, 150)]:
        for seed in seeds[:3]:
            sol, _, info = genetic_algorithm(ins, cfg, seed + 991, pop_size=pop, generations=generations)
            pure_gap = info["pure_ga_objective"] - exact["weighted_objective"]
            final_gap = sol["weighted_objective"] - exact["weighted_objective"]
            parameter_rows.append({
                "pop_size": pop,
                "generations": generations,
                "seed": seed + 991,
                "pure_ga_objective": info["pure_ga_objective"],
                "pure_ga_gap": pure_gap,
                "pure_ga_hit_exact": abs(pure_gap) < 1e-8,
                "best_objective": sol["weighted_objective"],
                "gap": final_gap,
                "hit_exact": abs(final_gap) < 1e-8,
                "seconds": info["seconds"],
                "max_violation": sol["max_violation"],
            })
    pd.DataFrame(parameter_rows).to_csv(RESULT / "ga_parameter_experiment.csv", index=False, encoding="utf-8-sig")

    # Small two-site exhaustive benchmark (vectorized evaluation over all 512 integer points)
    small_sids = ["S001", "S031"]
    small = Instance(ins.products, ins.sites.loc[small_sids], ins.matrix, ins.danger, ins.policy)
    small_scales, _ = get_scales(small)
    small_priority = priority_vector(
        small,
        "combined",
        np.array([small.U[i] * max([small.q[small.arcs[k][1]] for k in small.site_arcs[i]] or [0.0]) for i in range(2)]),
    )
    small_cfg = weighted_config(
        small, small_scales, weights, small_priority,
        annual_budget=180.0, procurement_cap=153.0, om_cap=180.0,
    )
    small_exact, small_log = BaselineModel(small, small_cfg).solve()

    small_ev = FastWeightedEvaluator(small, small_cfg)
    grid = np.array(list(itertools.product(*[range(ub + 1) for ub in small.arc_ub])), dtype=int)
    feas_arr, obj_arr, ann_arr, cov_arr = small_ev.evaluate_batch(grid)
    exhaustive = pd.DataFrame({
        "objective": obj_arr,
        "annual_cost": ann_arr,
        "covered_tasks": cov_arr,
        "feasible": feas_arr,
        "x": [";".join(map(str, row)) for row in grid],
    })
    exhaustive.to_csv(RESULT / "small_instance_exhaustive_512.csv", index=False, encoding="utf-8-sig")
    feasible_idx = np.flatnonzero(feas_arr)
    best_grid_idx = feasible_idx[int(np.argmin(obj_arr[feasible_idx]))]
    best_enum = evaluate_solution(small, grid[best_grid_idx], small_cfg)

    small_ga, _, small_info = genetic_algorithm(small, small_cfg, 20261127, pop_size=30, generations=60)
    small_heuristic, small_hlog = greedy_heuristic(small, small_cfg)
    comparison = [
        {"算法": "穷举精确", **flat_metrics(best_enum), "枚举数": len(exhaustive)},
        {"算法": "HiGHS精确", **flat_metrics(small_exact), **small_log},
        {"算法": "整数遗传算法", **flat_metrics(small_ga), **small_info},
        {"算法": "简单贪心", **flat_metrics(small_heuristic), **small_hlog},
    ]
    comparison_df = pd.DataFrame(comparison)
    comparison_df["与穷举绝对间隙"] = comparison_df["weighted_objective"] - best_enum["weighted_objective"]
    comparison_df.to_csv(RESULT / "small_instance_algorithm_comparison.csv", index=False, encoding="utf-8-sig")
    logger.info(
        "算法对照：精确目标 %.9f，纯GA命中 %d/%d，GA+局部搜索命中 %d/%d，贪心 %.9f，小规模穷举 %d 点",
        exact["weighted_objective"],
        int(run_df["纯GA达到精确最优"].sum()),
        len(run_df),
        int(run_df["达到精确最优"].sum()),
        len(run_df),
        heuristic["weighted_objective"],
        len(exhaustive),
    )
    return exact, run_df


def _fast_nondominated_sort(objs: np.ndarray) -> list[list[int]]:
    n = len(objs)
    dominates = np.all(objs[:, None, :] <= objs[None, :, :] + 1e-12, axis=2) & np.any(
        objs[:, None, :] < objs[None, :, :] - 1e-12, axis=2
    )
    dom_count = dominates.sum(axis=0).astype(int)
    fronts: list[list[int]] = []
    cur = np.flatnonzero(dom_count == 0).tolist()
    while cur:
        fronts.append(cur)
        next_front = []
        for p in cur:
            for q in np.flatnonzero(dominates[p]):
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    next_front.append(int(q))
        cur = next_front
    return fronts


def _crowding_distance(objs: np.ndarray, front: list[int]) -> np.ndarray:
    m = len(front)
    dist = np.zeros(m, dtype=float)
    if m <= 2:
        dist[:] = np.inf
        return dist
    sub = objs[front]
    for d in range(sub.shape[1]):
        order = np.argsort(sub[:, d])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = float(sub[order[-1], d] - sub[order[0], d])
        if span <= 1e-12:
            continue
        for k in range(1, m - 1):
            dist[order[k]] += (sub[order[k + 1], d] - sub[order[k - 1], d]) / span
    return dist


def _mc_hypervolume(pts: np.ndarray, ref: np.ndarray, seed: int = 20261127, n_samples: int = 50000) -> float:
    if len(pts) == 0:
        return 0.0
    rng = np.random.default_rng(seed)
    samples = rng.uniform(0.0, ref, size=(n_samples, len(ref)))
    dominated = np.zeros(n_samples, dtype=bool)
    for start in range(0, len(pts), 64):
        chunk = pts[start:start + 64]
        dominated |= np.any(np.all(chunk[:, None, :] <= samples[None, :, :] + 1e-12, axis=2), axis=0)
    return float(dominated.mean() * np.prod(ref))


def _run_nsga2_single_seed(ins: Instance, exact_pareto_df: pd.DataFrame, seed: int, pop_size: int, generations: int):
    rng = np.random.default_rng(seed)
    ev = FastWeightedEvaluator(ins, SolveConfig())
    n = len(ins.arcs)
    n_s = len(ins.sids)
    site_arc_arrays = [np.array(ins.site_arcs[i], dtype=int) for i in range(n_s)]
    deployable_sites = [i for i in range(n_s) if len(site_arc_arrays[i]) > 0]
    site_mut_prob = 2.5 / max(len(deployable_sites), 1)
    is_hr = (ins.risk >= 4).astype(float)
    gini_weights = (2 * np.arange(1, n_s + 1) - n_s - 1)[None, :]

    def eval_4obj(X: np.ndarray):
        X_f = np.asarray(X, dtype=float)
        site_units = X_f @ ev.M_site.T
        capacity = X_f @ ev.M_cap.T
        covered = np.minimum(ins.D[None, :], capacity)
        net_purchase = X_f @ ev.arc_net
        first_om = X_f @ ev.arc_om
        chargers = np.ceil(site_units / ev.cfg.charger_ratio)
        active = site_units > 0
        annual = (
            net_purchase
            + first_om
            + ev.cfg.charger_cost * chargers.sum(axis=1)
            + ev.cfg.station_cost * active.sum(axis=1)
        )
        cov_tot = covered.sum(axis=1)
        hr_tot = covered @ is_hr
        site_ratios = np.divide(covered, ins.D[None, :], out=np.zeros_like(covered), where=ins.D[None, :] > 0)
        s_sorted = np.sort(site_ratios, axis=1)
        denom = n_s * s_sorted.sum(axis=1)
        gini_num = (s_sorted * gini_weights).sum(axis=1)
        gini_vec = np.divide(gini_num, denom, out=np.zeros(len(X_f), dtype=float), where=denom > 1e-12)
        return np.column_stack([annual, -cov_tot, -hr_tot, gini_vec])

    population = np.zeros((pop_size, n), dtype=int)
    for row_idx in range(pop_size):
        p_site = float(rng.uniform(0.08, 1.0)) if row_idx > 0 else 0.0
        if row_idx == 0:
            i0 = deployable_sites[0]
            population[0, int(site_arc_arrays[i0][0])] = 1
            continue
        for i in deployable_sites:
            if rng.random() < p_site:
                arcs_i = site_arc_arrays[i]
                k = int(rng.choice(arcs_i))
                j = ins.arc_j[k]
                full_u = min(int(ins.arc_ub[k]), int(math.ceil(ins.D[i] / ins.q[j])))
                population[row_idx, k] = full_u if rng.random() < 0.35 else 1
    population, feas, _ = ev.repair_batch(population, rng)
    assert np.all(feas)
    objs = eval_4obj(population)

    for _ in range(generations):
        fronts = _fast_nondominated_sort(objs)
        rank = np.empty(pop_size, dtype=int)
        crowd = np.zeros(pop_size, dtype=float)
        for r_idx, front in enumerate(fronts):
            rank[front] = r_idx
            crowd[front] = _crowding_distance(objs, front)

        children = np.empty((pop_size, n), dtype=int)
        for c_idx in range(pop_size):
            def pick():
                a, b = rng.choice(pop_size, size=2, replace=False)
                if rank[a] < rank[b]:
                    return population[a]
                if rank[b] < rank[a]:
                    return population[b]
                return population[a] if crowd[a] >= crowd[b] else population[b]
            p1, p2 = pick(), pick()
            site_mask = rng.random(n_s) < 0.5
            child = np.where(site_mask[ins.arc_i], p1, p2)
            children[c_idx] = _site_block_mutate(child, ins, site_arc_arrays, deployable_sites, site_mut_prob, rng)

        children, child_feas, _ = ev.repair_batch(children, rng)
        combined = np.vstack([population, children])
        comb_feas = np.concatenate([feas, child_feas])
        valid_mask = np.flatnonzero(comb_feas & (combined.sum(axis=1) > 0))
        combined = combined[valid_mask]
        comb_objs = eval_4obj(combined)

        rounded = np.round(comb_objs, 6)
        _, uniq_idx = np.unique(rounded, axis=0, return_index=True)
        uniq_idx = np.sort(uniq_idx)
        combined = combined[uniq_idx]
        comb_objs = comb_objs[uniq_idx]

        comb_fronts = _fast_nondominated_sort(comb_objs)
        selected = []
        for front in comb_fronts:
            if len(selected) + len(front) <= pop_size:
                selected.extend(front)
            else:
                cd = _crowding_distance(comb_objs, front)
                order = np.argsort(-cd)[: pop_size - len(selected)]
                selected.extend([front[k] for k in order])
                break
        while len(selected) < pop_size:
            selected.append(selected[len(selected) % max(len(selected), 1)])
        population = combined[selected]
        objs = comb_objs[selected]
        feas = np.ones(len(population), dtype=bool)

    final_fronts = _fast_nondominated_sort(objs)
    nd_idx = final_fronts[0]
    nd_rows = []
    for idx_pos, pop_i in enumerate(nd_idx):
        sol = evaluate_solution(ins, population[pop_i], SolveConfig())
        if sol["total_units"] <= 0:
            continue
        nd_rows.append({"方案ID": f"nsga2_{idx_pos:02d}", **flat_metrics(sol)})
    nsga_df = pd.DataFrame(nd_rows).drop_duplicates(
        subset=["annual_cost", "covered_tasks", "high_risk_covered", "coverage_gini_sites"]
    ).sort_values(["annual_cost", "covered_tasks"]).reset_index(drop=True)

    milp_nd = exact_pareto_df[exact_pareto_df["帕累托非支配"]].copy()
    m_3d = np.column_stack([milp_nd["annual_cost"], -milp_nd["covered_tasks"], -milp_nd["high_risk_covered"]])
    n_3d = np.column_stack([nsga_df["annual_cost"], -nsga_df["covered_tasks"], -nsga_df["high_risk_covered"]])
    union_3d = np.vstack([m_3d, n_3d])
    lo3 = union_3d.min(axis=0)
    span3 = np.maximum(union_3d.max(axis=0) - lo3, 1e-9)
    m_norm = (m_3d - lo3) / span3
    n_norm = (n_3d - lo3) / span3
    dists = np.linalg.norm(m_norm[:, None, :] - n_norm[None, :, :], axis=2)
    igd_3d = float(dists.min(axis=1).mean())
    hv_milp_3d = _mc_hypervolume(m_norm, np.array([1.05, 1.05, 1.05]), seed=seed)
    hv_nsga_3d = _mc_hypervolume(n_norm, np.array([1.05, 1.05, 1.05]), seed=seed)

    m_4d = np.column_stack([m_3d, milp_nd["coverage_gini_sites"]])
    n_4d = np.column_stack([n_3d, nsga_df["coverage_gini_sites"]])
    union_4d = np.vstack([m_4d, n_4d])
    lo4 = union_4d.min(axis=0)
    span4 = np.maximum(union_4d.max(axis=0) - lo4, 1e-9)
    hv_milp_4d = _mc_hypervolume((m_4d - lo4) / span4, np.array([1.05, 1.05, 1.05, 1.05]), seed=seed)
    hv_nsga_4d = _mc_hypervolume((n_4d - lo4) / span4, np.array([1.05, 1.05, 1.05, 1.05]), seed=seed)

    milp_dom_nsga = sum(
        1 for nv in n_3d if any(np.all(mv <= nv + 1e-7) and np.any(mv < nv - 1e-7) for mv in m_3d)
    )
    nsga_dom_milp = sum(
        1 for mv in m_3d if any(np.all(nv <= mv + 1e-7) and np.any(nv < mv - 1e-7) for nv in n_3d)
    )
    max_cov_milp = float(milp_nd.loc[milp_nd["covered_tasks"].idxmax(), "annual_cost"])
    max_cov_nsga = float(nsga_df.loc[nsga_df["covered_tasks"].idxmax(), "annual_cost"])
    return nsga_df, {
        "seed": seed,
        "非支配解数量": len(nsga_df),
        "MILP参考前沿点数": len(milp_nd),
        "IGD_3D归一化": igd_3d,
        "HV_NSGA2_3D": hv_nsga_3d,
        "HV_MILP_3D": hv_milp_3d,
        "HV比值_3D": hv_nsga_3d / max(hv_milp_3d, 1e-12),
        "HV_NSGA2_4D含基尼": hv_nsga_4d,
        "HV_MILP_4D含基尼": hv_milp_4d,
        "HV比值_4D含基尼": hv_nsga_4d / max(hv_milp_4d, 1e-12),
        "最小站点基尼系数": float(nsga_df["coverage_gini_sites"].min()),
        "MILP支配NSGA2解数_3D": int(milp_dom_nsga),
        "NSGA2支配MILP解数_3D": int(nsga_dom_milp),
        "满覆盖成本差_万": max_cov_nsga - max_cov_milp,
    }


def run_nsga2_pareto(ins: Instance, exact_pareto_df: pd.DataFrame, quick: bool = False):
    """原生整数 NSGA-II 四目标求解（含多种子稳定性与严格 3D 支配对照）。"""
    t0 = time.perf_counter()
    pop_size = 40 if quick else 80
    generations = 60 if quick else 160
    seeds_nsga = [20261127, 20261128] if quick else list(range(20261127, 20261132))
    seed_rows = []
    nsga_df = None
    main_stats = None
    for s in seeds_nsga:
        df_s, st_s = _run_nsga2_single_seed(ins, exact_pareto_df, s, pop_size, generations)
        seed_rows.append(st_s)
        if s == seeds_nsga[0]:
            nsga_df, main_stats = df_s, st_s
    elapsed = time.perf_counter() - t0
    nsga_df.to_csv(RESULT / "nsga2_pareto_front.csv", index=False, encoding="utf-8-sig")
    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(RESULT / "nsga2_multiseed_metrics.csv", index=False, encoding="utf-8-sig")
    igd_col = "IGD_3D归一化"
    metrics_df = pd.DataFrame([{
        "算法": "整数NSGA-II(四目标含站点基尼)",
        "pop_size": pop_size,
        "generations": generations,
        "seed": seeds_nsga[0],
        "多种子数": len(seeds_nsga),
        "种子列表": ",".join(str(s) for s in seeds_nsga),
        **{k: v for k, v in main_stats.items() if k != "seed"},
        "IGD_3D_多种子最小": float(seed_df[igd_col].min()),
        "IGD_3D_多种子最大": float(seed_df[igd_col].max()),
        "IGD_3D_多种子中位": float(seed_df[igd_col].median()),
        "可行解率": 1.0,
        "最大约束违反": float(nsga_df["max_violation"].max()),
        "seconds": elapsed,
        "复现说明": "每个种子使用numpy Generator(seed)独立抽样；论文引用多种子区间，不把单一前沿点当作跨机器不变常数",
    }])
    metrics_df.to_csv(RESULT / "nsga2_quality_metrics.csv", index=False, encoding="utf-8-sig")
    logger.info(
        "NSGA-II 四目标(%d种子)完成：解=%d，3D IGD=%.4f，3D/4D HV比=%.3f/%.3f，MILP支配=%d vs NSGA2支配=%d，耗时 %.2fs",
        len(seeds_nsga), len(nsga_df), main_stats["IGD_3D归一化"], main_stats["HV比值_3D"], main_stats["HV比值_4D含基尼"],
        main_stats["MILP支配NSGA2解数_3D"], main_stats["NSGA2支配MILP解数_3D"], elapsed,
    )
    return nsga_df, metrics_df


def run_governance_and_shift_sensitivity(ins: Instance, scales: dict, recommended: dict, priorities: dict):
    """24小时双台轮班敏感性 + 单产品/单厂商反集中治理约束敏感性实验。"""
    rec_weights = {"cost": 0.15, "coverage": 0.25, "labor": 0.10, "risk": 0.20, "priority": 0.20, "balance": 0.10}
    rows = []

    def _summarize(exp_id: str, title: str, cat: str, sol: dict | None, log: dict, note: str):
        if sol is None:
            return {
                "实验ID": exp_id, "情景名称": title, "情景类别": cat,
                "feasible": False, "solver_status": log.get("status", -1),
                "solver_mip_gap": log.get("mip_gap", np.nan), "说明": note,
            }
        prod_counts = sol["units"].sum(axis=0)
        mfg_counts = np.bincount(ins.manufacturer_index, weights=prod_counts, minlength=len(ins.manufacturer_levels))
        tot_u = max(int(sol["total_units"]), 1)
        return {
            "实验ID": exp_id,
            "情景名称": title,
            "情景类别": cat,
            "总台数": int(sol["total_units"]),
            "启用站数": int(sol["active_sites"]),
            "覆盖任务量": float(sol["covered_tasks"]),
            "覆盖率": float(sol["coverage_rate"]),
            "首年总支出": float(sol["annual_cost"]),
            "六年TCO": float(sol["tco6"]),
            "净采购支出": float(sol["net_purchase"]),
            "首年运维电费": float(sol["first_om"]),
            "替代人力": float(sol["labor_equiv"]),
            "高风险覆盖": float(sol["high_risk_covered"]),
            "站点基尼": float(sol["coverage_gini_sites"]),
            "产品数": int(np.count_nonzero(prod_counts)),
            "厂商数": int(np.count_nonzero(mfg_counts)),
            "产品HHI": float(sol["hhi_product"]),
            "厂商HHI": float(sol["hhi_manufacturer"]),
            "最大单品占比": float(prod_counts.max() / tot_u),
            "最大厂商占比": float(mfg_counts.max() / tot_u),
            "相对推荐首年成本变化": float(sol["annual_cost"] - recommended["annual_cost"]),
            "相对推荐TCO变化": float(sol["tco6"] - recommended["tco6"]),
            "相对推荐覆盖变化": float(sol["covered_tasks"] - recommended["covered_tasks"]),
            "feasible": bool(sol["feasible"]),
            "solver_status": int(log.get("status", 0)),
            "solver_mip_gap": float(log.get("mip_gap", 0.0)),
            "说明": note,
        }

    rows.append(_summarize(
        "GOV-00", "推荐方案基准", "基准对照", recommended,
        {"status": 0, "mip_gap": 0.0},
        "基准口径：24h站产能为双班口径（电费按2.2kWh/日），无单品/厂商集中度上限",
    ))

    # 1. 24小时站点强制至少2台轮班敏感性
    for exp_id, title, budget, proc_cap, om_cap, note in [
        ("SHIFT-01", "24小时站强制>=2台(4000万预算内)", 4000.0, 3400.0, 900.0, "13个可部署24h站点施加 sum(x_i) >= 2*y_i"),
        ("SHIFT-02", "24小时站强制>=2台(放宽预算对照)", 1e6, 1e6, 1e6, "检验是否触及4000万/3400万预算限制"),
    ]:
        cfg = weighted_config(ins, scales, rec_weights, priorities["combined"], annual_budget=budget, procurement_cap=proc_cap, om_cap=om_cap)
        model = BaselineModel(ins, cfg)
        for i in range(len(ins.sids)):
            if ins.double_shift[i] and ins.site_arcs[i]:
                model.m.con({model.x[k]: 1 for k in ins.site_arcs[i]} | {model.y[i]: -2}, lb=0)
        sol, log = model.solve()
        rows.append(_summarize(exp_id, title, "24小时双班敏感性", sol, log, note))

    # 2. 反单一产品/厂商垄断集中度治理约束
    n_p = len(ins.pids)
    n_m = len(ins.manufacturer_levels)
    for exp_id, rho in [("GOV-50", 0.50), ("GOV-35", 0.35), ("GOV-25", 0.25)]:
        cfg = weighted_config(ins, scales, rec_weights, priorities["combined"])
        model = BaselineModel(ins, cfg)
        for j in range(n_p):
            row = {model.x[k]: (1.0 - rho if ins.arc_j[k] == j else -rho) for k in range(len(ins.arcs))}
            model.m.con(row, ub=0.0)
        for m_idx in range(n_m):
            row = {model.x[k]: (1.0 - rho if ins.manufacturer_index[ins.arc_j[k]] == m_idx else -rho) for k in range(len(ins.arcs))}
            model.m.con(row, ub=0.0)
        sol, log = model.solve()
        if exp_id == "GOV-35" and sol is not None:
            # 单班加份额上限只作对照。正式推荐在下方同时施加 24 小时双班。
            save_solution_files(
                ins,
                "gov35_single_shift",
                sol,
                assumption="对照：GOV-35 份额上限，24小时站不强制双班",
                risk_label="单班对照；正式推荐改为双班加份额上限",
            )
        rows.append(_summarize(
            exp_id,
            f"单产品及单厂商占比<={int(rho*100)}%",
            "反集中度治理",
            sol,
            log,
            f"全网单品与单厂商台数占比均不超过{int(rho*100)}%",
        ))

    # 正式推荐：可部署的 24 小时站若启用则至少 2 台，并且单品/单厂商不超过 35%。
    exp_id, rho = "SHIFT-GOV-35", 0.35
    cfg = weighted_config(ins, scales, rec_weights, priorities["combined"])
    model = BaselineModel(ins, cfg)
    for i in range(len(ins.sids)):
        if ins.double_shift[i] and ins.site_arcs[i]:
            model.m.con({model.x[k]: 1 for k in ins.site_arcs[i]} | {model.y[i]: -2}, lb=0)
    for j in range(n_p):
        row = {model.x[k]: (1.0 - rho if ins.arc_j[k] == j else -rho) for k in range(len(ins.arcs))}
        model.m.con(row, ub=0.0)
    for m_idx in range(n_m):
        row = {model.x[k]: (1.0 - rho if ins.manufacturer_index[ins.arc_j[k]] == m_idx else -rho) for k in range(len(ins.arcs))}
        model.m.con(row, ub=0.0)
    sol, log = model.solve()
    if sol is not None:
        save_solution_files(
            ins,
            "final_recommended",
            sol,
            assumption="最终推荐：24小时可部署站启用即至少2台，且单品与单厂商台数占比均不超过35%",
            risk_label="双班为题目与附件4的基准工时口径；份额上限用于分散供应",
        )
    rows.append(_summarize(
        exp_id,
        "24小时站>=2台且单品/厂商占比<=35%",
        "正式推荐",
        sol,
        log,
        "可部署24小时站 sum(x)>=2*y，且全网单品与单厂商占比不超过35%",
    ))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RESULT / "governance_and_shift_sensitivity.csv", index=False, encoding="utf-8-sig")
    logger.info("24h轮班与反集中度治理敏感性完成：%d 情景", len(out_df))
    return out_df


def _finalize_shared_solution(ins: Instance, xv: np.ndarray, yv: np.ndarray, zv: np.ndarray, transfer_rows: list[dict], annual_transfer: float) -> dict:
    n_s = len(ins.sids)
    sol = evaluate_solution(ins, xv, SolveConfig(), y_solver=yv, z_solver=zv)
    sol["annual_cost"] += annual_transfer
    sol["tco6"] += annual_transfer * sum((1.03 ** t) / (1.05 ** t) for t in range(6))
    sol["covered"] = ins.D.copy()
    sol["gap"] = np.zeros(n_s)
    sol["coverage_ratio"] = np.ones(n_s)
    sol["labor"] = ins.H.copy()
    sol["covered_tasks"] = float(ins.D.sum())
    sol["coverage_rate"] = 1.0
    sol["labor_equiv"] = float(ins.H.sum())
    sol["high_risk_covered"] = float(ins.D[ins.risk >= 4].sum())
    sol["risk_weighted"] = float(np.dot(ins.risk, ins.D))
    sol["annual_transfer_cost"] = annual_transfer
    sol["scene_coverage"] = {scene: 1.0 for scene in ins.scenes}
    sol["scene_shortfall"] = 0.0
    sol["coverage_gini_sites"] = 0.0
    sol["coverage_gini_scenes"] = 0.0
    sol["coverage_cv_scenes"] = 0.0
    # Recompute violations & feasibility AFTER adding transfer costs
    sol["violations"]["annual_budget"] = max(0.0, sol["annual_cost"] - 4000.0)
    sol["max_violation"] = max(sol["violations"].values())
    sol["feasible"] = sol["max_violation"] <= 1e-6
    return sol


def _solve_shared_upgrade_coupled(ins: Instance):
    m = LinearMILP()
    n_s = len(ins.sids)
    shared_ub = []
    for i, j in ins.arcs:
        scene = ins.sites.iloc[i]["场景类别"]
        scene_demand = ins.D[ins.sites["场景类别"] == scene].sum()
        shared_ub.append(min(int(ins.U[i]), int(math.ceil(scene_demand / ins.q[j]))))
    x = [m.var(f"x_{i}_{j}", ub=shared_ub[k], integer=True) for k, (i, j) in enumerate(ins.arcs)]
    y = [m.var(f"y_{i}", ub=1, integer=True) for i in range(n_s)]
    z = [m.var(f"z_{i}", ub=math.ceil(ins.U[i] / 3), integer=True) for i in range(n_s)]
    local = [m.var(f"local_{i}_{j}", ub=float(ins.D[i])) for i, j in ins.arcs]
    transfers = []
    for i, j in ins.arcs:
        for recipient in range(n_s):
            if recipient == i or ins.scene_index[recipient] != ins.scene_index[i]:
                continue
            if not ins.feasible_matrix[recipient, j]:
                continue
            sid1, sid2 = ins.sids[i], ins.sids[recipient]
            distance = haversine(
                ins.sites.loc[sid1, "经度(°E)"], ins.sites.loc[sid1, "纬度(°N)"],
                ins.sites.loc[sid2, "经度(°E)"], ins.sites.loc[sid2, "纬度(°N)"],
            )
            var = m.var(f"transfer_{sid1}_{ins.pids[j]}_{sid2}", ub=float(ins.D[recipient]))
            transfers.append({
                "var": var, "donor": i, "recipient": recipient, "j": j,
                "distance": distance, "annual_cost_per_task": distance * 365.0 * 0.0001,
            })
    annual, purchase, operating = {}, {}, {}
    for k, (i, j) in enumerate(ins.arcs):
        purchase[x[k]] = ins.net_price[j]
        operating[x[k]] = ins.first_om[i, j]
        annual[x[k]] = ins.net_price[j] + ins.first_om[i, j]
        capacity_row = {local[k]: 1.0, x[k]: -ins.q[j]}
        for t in transfers:
            if t["donor"] == i and t["j"] == j:
                capacity_row[t["var"]] = 1.0
                annual[t["var"]] = t["annual_cost_per_task"]
        m.con(capacity_row, ub=0.0)
    for i in range(n_s):
        arc_ids = ins.site_arcs[i]
        m.con({x[k]: 1.0 for k in arc_ids} | {y[i]: -float(ins.U[i])}, ub=0.0)
        m.con({y[i]: 1.0} | {x[k]: -1.0 for k in arc_ids}, ub=0.0)
        m.con({x[k]: 1.0 for k in arc_ids} | {z[i]: -3.0}, ub=0.0)
        annual[z[i]] = 6.0
        annual[y[i]] = 8.0
        coverage = {local[k]: 1.0 for k in arc_ids}
        for t in transfers:
            if t["recipient"] == i:
                coverage[t["var"]] = 1.0
        m.con(coverage, lb=float(ins.D[i]))
    m.con(annual, ub=4000.0)
    m.con(purchase, ub=3400.0)
    m.con(operating, ub=900.0)
    c = np.zeros(len(m.names))
    for k, value in annual.items():
        c[k] = value
    result, seconds = m.solve(c, 120)
    log = {
        "status": int(result.status),
        "message": str(result.message),
        "success": bool(result.success),
        "objective": float(result.fun) if result.fun is not None else np.nan,
        "mip_gap": float(getattr(result, "mip_gap", np.nan)),
        "seconds": seconds,
        "variables": len(m.names),
        "transfer_variables": len(transfers),
        "decomposition": "coupled_fallback",
    }
    if result.x is None:
        return ins, None, log, pd.DataFrame()
    xv = np.array([int(round(result.x[k])) for k in x], dtype=int)
    yv = np.array([int(round(result.x[k])) for k in y], dtype=int)
    zv = np.array([int(round(result.x[k])) for k in z], dtype=int)
    transfer_rows = []
    annual_transfer = 0.0
    for t in transfers:
        amount = float(result.x[t["var"]])
        if amount > 1e-7:
            annual_transfer += amount * t["annual_cost_per_task"]
            transfer_rows.append({
                "调出站点": ins.sids[t["donor"]],
                "调入站点": ins.sids[t["recipient"]],
                "产品编号": ins.pids[t["j"]],
                "任务量_单日": amount,
                "距离_km": t["distance"],
                "年转运成本_万元": amount * t["annual_cost_per_task"],
            })
    sol = _finalize_shared_solution(ins, xv, yv, zv, transfer_rows, annual_transfer)
    return ins, sol, log, pd.DataFrame(transfer_rows)


def solve_shared_upgrade(base_ins: Instance | None = None):
    """Exact 7-scene block decomposition for Q3-17 (falls back to coupled MILP if global budget binds)."""
    ins = base_ins.with_overrides(upgrade_all_performance=True) if base_ins is not None else Instance.from_excel(upgrade_all_performance=True)
    n_s, n_a = len(ins.sids), len(ins.arcs)
    xv = np.zeros(n_a, dtype=int)
    yv = np.zeros(n_s, dtype=int)
    zv = np.zeros(n_s, dtype=int)
    transfer_rows = []
    annual_transfer = 0.0
    total_vars = 0
    total_transfer_vars = 0
    total_obj = 0.0
    t0 = time.perf_counter()
    all_optimal = True

    for sc_idx, scene in enumerate(ins.scenes):
        s_indices = np.flatnonzero(ins.scene_index == sc_idx).tolist()
        s_set = set(s_indices)
        s_arcs = [(k, i, j) for k, (i, j) in enumerate(ins.arcs) if i in s_set]
        scene_demand = float(ins.D[s_indices].sum())
        m = LinearMILP()
        x_map, local_map = {}, {}
        for k, i, j in s_arcs:
            ub = min(int(ins.U[i]), int(math.ceil(scene_demand / ins.q[j])))
            x_map[k] = m.var(f"x_{i}_{j}", ub=ub, integer=True)
            local_map[k] = m.var(f"local_{i}_{j}", ub=float(ins.D[i]))
        y_map = {i: m.var(f"y_{i}", ub=1, integer=True) for i in s_indices}
        z_map = {i: m.var(f"z_{i}", ub=math.ceil(ins.U[i] / 3), integer=True) for i in s_indices}
        transfers = []
        for k, i, j in s_arcs:
            for rec in s_indices:
                if rec == i or not ins.feasible_matrix[rec, j]:
                    continue
                sid1, sid2 = ins.sids[i], ins.sids[rec]
                distance = haversine(
                    ins.sites.loc[sid1, "经度(°E)"], ins.sites.loc[sid1, "纬度(°N)"],
                    ins.sites.loc[sid2, "经度(°E)"], ins.sites.loc[sid2, "纬度(°N)"],
                )
                var = m.var(f"transfer_{sid1}_{ins.pids[j]}_{sid2}", ub=float(ins.D[rec]))
                transfers.append({
                    "var": var, "donor": i, "recipient": rec, "j": j,
                    "distance": distance, "annual_cost_per_task": distance * 365.0 * 0.0001,
                })
        annual = {}
        for k, i, j in s_arcs:
            annual[x_map[k]] = ins.net_price[j] + ins.first_om[i, j]
            cap_row = {local_map[k]: 1.0, x_map[k]: -ins.q[j]}
            for t in transfers:
                if t["donor"] == i and t["j"] == j:
                    cap_row[t["var"]] = 1.0
                    annual[t["var"]] = t["annual_cost_per_task"]
            m.con(cap_row, ub=0.0)
        for i in s_indices:
            i_arc_ks = [k for k, ii, _ in s_arcs if ii == i]
            m.con({x_map[k]: 1.0 for k in i_arc_ks} | {y_map[i]: -float(ins.U[i])}, ub=0.0)
            m.con({y_map[i]: 1.0} | {x_map[k]: -1.0 for k in i_arc_ks}, ub=0.0)
            m.con({x_map[k]: 1.0 for k in i_arc_ks} | {z_map[i]: -3.0}, ub=0.0)
            annual[z_map[i]] = 6.0
            annual[y_map[i]] = 8.0
            cov = {local_map[k]: 1.0 for k in i_arc_ks}
            for t in transfers:
                if t["recipient"] == i:
                    cov[t["var"]] = 1.0
            m.con(cov, lb=float(ins.D[i]))
        c = np.zeros(len(m.names))
        for var_id, value in annual.items():
            c[var_id] = value
        res, _ = m.solve(c, 30)
        total_vars += len(m.names)
        total_transfer_vars += len(transfers)
        if res.status != 0 or res.x is None:
            all_optimal = False
            break
        total_obj += float(res.fun)
        for k, _, _ in s_arcs:
            xv[k] = int(round(res.x[x_map[k]]))
        for i in s_indices:
            yv[i] = int(round(res.x[y_map[i]]))
            zv[i] = int(round(res.x[z_map[i]]))
        for t in transfers:
            amount = float(res.x[t["var"]])
            if amount > 1e-7:
                annual_transfer += amount * t["annual_cost_per_task"]
                transfer_rows.append({
                    "调出站点": ins.sids[t["donor"]],
                    "调入站点": ins.sids[t["recipient"]],
                    "产品编号": ins.pids[t["j"]],
                    "任务量_单日": amount,
                    "距离_km": t["distance"],
                    "年转运成本_万元": amount * t["annual_cost_per_task"],
                })

    elapsed = time.perf_counter() - t0
    if all_optimal:
        sol = _finalize_shared_solution(ins, xv, yv, zv, transfer_rows, annual_transfer)
        if sol["feasible"]:
            log = {
                "status": 0,
                "message": "Optimization terminated successfully across all 7 independent scene blocks (exact global optimum; global budgets strictly slack).",
                "success": True,
                "objective": float(total_obj),
                "mip_gap": 0.0,
                "seconds": elapsed,
                "variables": total_vars,
                "transfer_variables": total_transfer_vars,
                "decomposition": "exact_7_scene_blocks",
            }
            return ins, sol, log, pd.DataFrame(transfer_rows)

    return _solve_shared_upgrade_coupled(ins)


def run_structure_scenarios(ins, representatives):
    rows = []
    baseline = representatives["recommended"]
    rows.append({"结构情景": "原始软覆盖_推荐", **flat_metrics(baseline), "说明": "原始性能门槛，允许缺口"})
    hard_log = pd.read_csv(RESULT / "hard_coverage_infeasibility.csv").iloc[0].to_dict()
    rows.append({"结构情景": "原始硬全覆盖", "feasible": False, "说明": hard_log["message"]})
    upgraded = ins.with_overrides(upgrade_all_performance=True)
    full, log = solve_objective(upgraded, "cost", coverage_target=upgraded.D.sum() - 1e-7)
    assert full and full["feasible"]
    rows.append(
        solver_row(
            "产品升级_硬全覆盖",
            full,
            log,
            结构情景="产品升级_硬全覆盖",
            说明="反事实：所有产品性能指标补齐至各站要求（保留机型/IP/防爆/TRL与兼容矩阵约束），价格不变；不是现实产品性能声明",
        )
    )
    save_solution_files(
        upgraded,
        "structure_product_upgrade_full",
        full,
        assumption="反事实性能指标补齐、同价、硬全覆盖",
        risk_label="升级成本未给定，不纳入基准推荐",
    )
    shared_ins, shared, shared_log, transfers = solve_shared_upgrade(ins)
    if shared:
        rows.append(
            solver_row(
                "产品升级_共享调度_硬全覆盖",
                shared,
                shared_log,
                结构情景="产品升级_共享调度_硬全覆盖",
                说明="反事实性能指标补齐；同场景、同一产品两端均合法；转运1元/(单·km)；7场景精确分块分解",
            )
        )
        save_solution_files(
            shared_ins,
            "structure_upgrade_shared_full",
            shared,
            assumption="反事实性能指标补齐+同场景共享；硬全覆盖",
            risk_label="转运成本为情景假设；站点覆盖含调入任务",
        )
        transfers.to_csv(RESULT / "shared_upgrade_transfers.csv", index=False, encoding="utf-8-sig")
    else:
        rows.append({"结构情景": "产品升级_共享调度_硬全覆盖", "feasible": False, **shared_log})
    pd.DataFrame(rows).to_csv(RESULT / "structure_scenario_comparison.csv", index=False, encoding="utf-8-sig")


def write_summary(ins, scales, representatives, ga_runs):
    rec = representatives["recommended"]
    low = representatives["low_cost"]
    mid = representatives["mid_risk_compromise"]
    bal = representatives["balanced"]
    cov_pref = representatives["coverage_preferred"]
    deployable_sites = sum(bool(ins.site_arcs[i]) for i in range(len(ins.sids)))
    empty_sites = len(ins.sids) - deployable_sites
    empty_sids = "、".join(ins.sids[i] for i in range(len(ins.sids)) if not ins.site_arcs[i])
    ga_stats = pd.read_csv(RESULT / "ga_multiseed_runs.csv")
    param_df = pd.read_csv(RESULT / "ga_parameter_experiment.csv")
    heur = pd.read_csv(RESULT / "heuristic_comparison.csv").iloc[0]
    nsga_metrics = pd.read_csv(RESULT / "nsga2_quality_metrics.csv").iloc[0]
    gov_df = pd.read_csv(RESULT / "governance_and_shift_sensitivity.csv")
    structure = pd.read_csv(RESULT / "structure_scenario_comparison.csv")
    upgraded = structure[structure["结构情景"] == "产品升级_硬全覆盖"].iloc[0]
    shared = structure[structure["结构情景"] == "产品升级_共享调度_硬全覆盖"].iloc[0]
    budget = pd.read_csv(RESULT / "budget_coverage_scan.csv")
    saturation_budget = budget.loc[budget["covered_tasks"] >= scales["coverage"] - 1e-7, "预算"].min()
    max_cov_cost = float(pd.read_csv(RESULT / "single_objective_boundaries.csv").loc[
        pd.read_csv(RESULT / "single_objective_boundaries.csv")["目标"] == "cost_at_max_coverage", "annual_cost"
    ].iloc[0])
    product_mix = pd.read_csv(RESULT / "representative_solutions" / "recommended_采购汇总.csv")
    mix_text = "、".join(f"{row.产品编号}×{int(row.采购台数)}" for row in product_mix.itertuples())
    tight_pref = pd.read_csv(RESULT / "demand_preference_tight_budget.csv")
    tight_diff_count = int((tight_pref["相对task_L1台数差"] > 0).sum())
    bal_same_as_rec = int(np.abs(bal["units"] - rec["units"]).sum()) == 0
    cov_same_as_rec = int(np.abs(cov_pref["units"] - rec["units"]).sum()) == 0
    shift_row = gov_df[gov_df["实验ID"] == "SHIFT-01"].iloc[0]
    gov35_row = gov_df[gov_df["实验ID"] == "GOV-35"].iloc[0]
    final_row = gov_df[gov_df["实验ID"] == "SHIFT-GOV-35"].iloc[0]
    final_sites = pd.read_csv(RESULT / "representative_solutions" / "final_recommended_站点覆盖明细.csv")
    n_one = int((final_sites["采购台数"] == 1).sum())
    n_ge2 = int((final_sites["采购台数"] >= 2).sum())
    n_active = int((final_sites["采购台数"] > 0).sum())
    lines = [
        "# 问题三实验摘要",
        "",
        "## 基准事实与负结果",
        "",
        f"- 清洗后数据共有 {len(ins.arcs)} 条合法采购—分配弧；{deployable_sites} 个站点可部署，{empty_sites} 个站点（{empty_sids or '无'}）没有任何满足全部硬约束的产品（显式编码面积<500 m²禁履带条款；69条R2弧标称速度均超1.0 m/s，依赖运行期软件限速并假设不降产能）。",
        "- 硬全覆盖不可行有逐站禁配证明，HiGHS 也返回 infeasible；该结果不能解释为遗传算法误差。",
        f"- 软覆盖基准的最大任务覆盖为 {scales['coverage']:.0f} 单/日，占总需求 {scales['coverage']/ins.D.sum():.3%}；最大替代人力 {scales['labor']:.0f} 人；最大危险加权覆盖 {scales['risk']:.0f}。",
        f"- 单目标采用严格两阶段字典序（先最优主目标、再最小化首年成本），达到最大覆盖的最低首年支出为 {max_cov_cost:.3f} 万元。",
        "",
        "## 代表方案与偏好口径",
        "",
        f"- 低成本方案（low_cost，至少覆盖可达上限的85%）：{low['covered_tasks']:.1f} 单/日，首年支出 {low['annual_cost']:.3f} 万元，采购 {low['total_units']} 台（启用 {low['active_sites']} 站）。",
        f"- 中段高风险折中方案（mid_risk_compromise）：{mid['covered_tasks']:.1f} 单/日，高风险R4/R5覆盖 {mid['high_risk_covered']:.1f} 单/日，首年支出 {mid['annual_cost']:.3f} 万元，采购 {mid['total_units']} 台（启用 {mid['active_sites']} 站），六年TCO {mid['tco6']:.3f} 万元。",
        f"- 未治理推荐/均衡算法基准（recommended，需求、危险、人力、人工成本和缺口的组合偏好）：{rec['covered_tasks']:.1f} 单/日，首年支出 {rec['annual_cost']:.3f} 万元，采购 {rec['total_units']} 台（启用 {rec['active_sites']} 站），六年TCO {rec['tco6']:.3f} 万元；正式采购建议采用后文 final_recommended（GOV-35）。",
        f"- 满覆盖偏好方案（coverage_preferred）：{cov_pref['covered_tasks']:.1f} 单/日（达到34站满覆盖），首年支出 {cov_pref['annual_cost']:.3f} 万元，采购 {cov_pref['total_units']} 台（启用 {cov_pref['active_sites']} 站），六年TCO {cov_pref['tco6']:.3f} 万元。",
        (
            f"- 收敛稳健性说明：balanced 与 recommended 在 4000 万元基准预算下收敛至同一帕累托拐点（{rec['total_units']} 台/{rec['annual_cost']:.3f} 万元/{rec['covered_tasks']:.1f} 单），仅比满覆盖少 {cov_pref['covered_tasks'] - rec['covered_tasks']:.1f} 单却节省首年支出 {cov_pref['annual_cost'] - rec['annual_cost']:.3f} 万元；"
            + ("coverage_preferred 亦重合。" if cov_same_as_rec else f"而 coverage_preferred 需 {cov_pref['total_units']} 台/{cov_pref['annual_cost']:.3f} 万元达到 34 站满覆盖上限；对应边际支付偏好阈值为 {(cov_pref['annual_cost'] - rec['annual_cost']) / (cov_pref['covered_tasks'] - rec['covered_tasks']):.2f} 万元/(单·日^-1)，不是对第37台价值的客观否定。")
            if bal_same_as_rec
            else f"- 说明：balanced（{bal['covered_tasks']:.1f} 单/{bal['annual_cost']:.3f} 万元）、mid_risk_compromise（{mid['covered_tasks']:.1f} 单/{mid['annual_cost']:.3f} 万元）、coverage_preferred（{cov_pref['covered_tasks']:.1f} 单/{cov_pref['annual_cost']:.3f} 万元）与 recommended 均形成梯度差异。"
        ),
        f"- 6 种需求偏好在 4000 万元基准预算下可能因可部署站趋于饱和而收敛；在 1500 万元紧预算对照下，有 {tight_diff_count} 套偏好相对 task 基准出现采购结构分化（最大 L1 台数差 {int(tight_pref['相对task_L1台数差'].max())}）。",
        f"- 推荐方案覆盖 {rec['active_sites']} 个可部署站，{empty_sites} 个无合法产品站点的缺口仍在；高风险R4/R5覆盖 {rec['high_risk_covered']:.0f} 单/日。",
        f"- 未治理基准采购组合：{mix_text}（产品HHI={rec['hhi_product']:.3f}，厂商HHI={rec['hhi_manufacturer']:.3f}）。预算扫描中，{saturation_budget:.0f} 万元（网格）首次达到 {scales['coverage']:.0f} 单/日满覆盖，精确最低满覆盖预算为 {max_cov_cost:.3f} 万元。",
        "",
        "## 算法验证",
        "",
        f"- 主实验独立运行 {len(ga_stats)} 次：纯遗传算子命中精确最优 {int(ga_stats['纯GA达到精确最优'].sum())}/{len(ga_stats)}（{ga_stats['纯GA达到精确最优'].mean():.1%}）；叠加末代局部搜索后命中 {int(ga_stats['达到精确最优'].sum())}/{len(ga_stats)}（{ga_stats['达到精确最优'].mean():.1%}）。",
        f"- 改进混合 GA+LS 相对间隙均值 {ga_stats['相对间隙'].mean()*100:.4f}%（最小 {ga_stats['相对间隙'].min()*100:.4f}%，最大 {ga_stats['相对间隙'].max()*100:.4f}%），均值目标 {ga_stats['weighted_objective'].mean():.9f} 严格优于简单贪心基线 {heur['weighted_objective']:.9f}（纯GA均值 {ga_stats['pure_ga_objective'].mean():.9f}）。",
        f"- 参数实验（n={len(param_df)}）：纯GA命中 {int(param_df['pure_ga_hit_exact'].sum())}/{len(param_df)}，叠加末代局部搜索后命中 {int(param_df['hit_exact'].sum())}/{len(param_df)}。",
        f"- 原生四目标 NSGA-II（含非线性站点覆盖基尼系数）：求得 {int(nsga_metrics['非支配解数量'])} 个非支配可行解（可行率 100%），归一化 3D IGD={nsga_metrics['IGD_3D归一化']:.4f}，3D HV比值={nsga_metrics['HV比值_3D']:.3f}，4D含基尼HV比值={nsga_metrics['HV比值_4D含基尼']:.3f}。",
        "- 另有两站简化实例（S001+S031，512个整数点，年度预算180万元）的完整穷举、HiGHS、GA和贪心对照。",
        "",
        "## 口径敏感性与结构情景边界",
        "",
        f"- 24小时站点强制双台轮班敏感性（SHIFT-01）：13个可部署24h站至少配2台时仍可在4000万预算内可行（{int(shift_row['总台数'])}台，覆盖 {shift_row['覆盖任务量']:.1f} 单/日，首年支出 {shift_row['首年总支出']:.3f} 万元，较推荐增加 {shift_row['相对推荐首年成本变化']:+.3f} 万元）。"
        if bool(shift_row["feasible"])
        else "- 24小时站点强制双台轮班敏感性（SHIFT-01）：在4000万预算内不可行，参见 governance_and_shift_sensitivity.csv。",
        f"- 单班份额对照 GOV-35：{int(gov35_row['总台数'])}台、覆盖 {gov35_row['覆盖任务量']:.1f} 单/日、首年支出 {gov35_row['首年总支出']:.3f} 万元；不再作为正式推荐。",
        f"- 最终推荐 final_recommended（24小时双班且单品/单厂商占比<=35%）：{int(final_row['总台数'])}台、启用 {int(final_row['启用站数'])} 站、覆盖 {final_row['覆盖任务量']:.1f} 单/日、首年支出 {final_row['首年总支出']:.3f} 万元、六年TCO {final_row['六年TCO']:.3f} 万元；产品/厂商HHI为 {final_row['产品HHI']:.3f}/{final_row['厂商HHI']:.3f}。启用站中 {n_one} 站为1台、{n_ge2} 站至少2台（共 {n_active} 站）。多数非24小时站1台即可，问题在预算不紧时可以按站点分解；24小时站按附件4的10小时有效工时强制双班，不能再按单台理解。",
        f"- 反事实性能指标全部补齐且价格不变时（保留机型/IP/防爆/TRL与兼容矩阵约束），硬全覆盖首年最低支出 {upgraded['annual_cost']:.3f} 万元；该情景不是原始产品性能或采购建议。",
        "- 共享调度仅允许同场景且同一产品在调出、调入站均合法（单笔转运上界为接收站需求 D_k），转运成本假设为1元/(单·km)，详见独立转运明细。",
        f"- 共享情景通过 7 场景精确分块分解求得全局精确最优解（求解状态={shared['solver_message']}，MIP gap={shared['solver_mip_gap']:.3%}），首年总支出 {shared['annual_cost']:.3f} 万元，年转运成本 {shared['annual_cost'] - shared['net_purchase'] - shared['charger_cost'] - shared['station_cost'] - shared['first_om']:.3f} 万元。",
        "",
        "所有金额均为万元；详细假设、约束和输出索引见模型说明。",
    ]
    (RESULT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_experiment_registry(quick=False):
    code_hash = hashlib.sha256(
        Path(__file__).read_bytes() + Path(__file__).with_name("solve_q3.py").read_bytes()
    ).hexdigest()
    env_label = f"{platform.system()} {platform.machine()} / Python {platform.python_version()}"
    common = {
        "任务编号": "MATHWEEKLY-SOLVE-20261127-01",
        "记录时间": pd.Timestamp.now().isoformat(),
        "Agent设备": env_label,
        "输入": "清洗版附件1-4（修正附件2错位表头）；2027静态口径",
        "代码版本SHA256": code_hash,
    }
    specs = [
        ("Q3-01", "1728组合禁配与硬覆盖可行域", "原始性能、安全、适配、站台约束", "allocation_feasibility_1728.csv;hard_coverage_infeasibility.csv"),
        ("Q3-02", "成本/覆盖/人力/高风险单目标边界", "HiGHS两阶段字典序；MIP gap 1e-9；60秒", "single_objective_boundaries.csv"),
        ("Q3-03", "低成本/中段高风险/均衡/覆盖偏好/推荐方案", "规范化加权与覆盖目标；组合需求偏好", "representative_solutions/;representative_objectives.csv"),
        ("Q3-04", "多目标候选集与帕累托筛选", "15个Dirichlet权重+3个固定权重+预算扫描", "multiobjective_candidate_pool.csv;pareto_front.csv"),
        ("Q3-05", "年度总预算扫描与边际覆盖", "0—3200每100万元及3400/3600/3800/4000；采购上限=85%", "budget_coverage_scan.csv"),
        ("Q3-06", "覆盖目标与边际成本", "0—最大可达覆盖共33个覆盖目标", "coverage_cost_scan.csv"),
        ("Q3-07", "采购和运维预算扫描", "采购0—3400；运维0—900", "procurement_cap_scan.csv;om_cap_scan.csv"),
        ("Q3-08", "场景覆盖硬要求扫描", "0/25%/50%/80%/85%；受无可行产品站影响高覆盖率要求不可行", "scene_coverage_requirement_scan.csv"),
        ("Q3-09", "约束放松与性能门槛放松", "站台/运维/充电/采购/总预算；负载/精度/续航/泛化/适配分/全性能", "constraint_relaxation.csv"),
        ("Q3-10", "六种需求偏好及紧预算对照", "基准4000万+紧预算1500万；均为软权重", "demand_preference_comparison.csv;demand_preference_station_ranks.csv;demand_preference_tight_budget.csv"),
        ("Q3-11", "推荐方案替代(双层)、移除与价格扰动", "固定替换+禁弧全模型重优化、单/联合移除、价格±15%", "recommended_product_substitution.csv;recommended_substitution_reoptimized.csv;recommended_product_removal.csv;recommended_price_perturbation.csv"),
        ("Q3-12", "简单启发式与精确同目标对照", "逐台贪心；HiGHS相同推荐加权目标", "heuristic_comparison.csv;ga_exact_comparison.csv"),
        ("Q3-13", "改进整数GA多种子与收敛", f"{'快速4种子50×60' if quick else '正式12种子100×200'}；站点块交叉+领域变异；纯GA与末代LS分开记", "ga_multiseed_runs.csv;ga_multiseed_statistics.csv;ga_convergence_by_generation.csv"),
        ("Q3-14", "GA参数实验", "(30,60)/(60,100)/(100,150)，各3种子；分记纯GA与LS", "ga_parameter_experiment.csv"),
        ("Q3-15", "两站小规模穷举对照", "S001+S031；512整数点（预算180万）；GA/贪心/HiGHS", "small_instance_exhaustive_512.csv;small_instance_algorithm_comparison.csv"),
        ("Q3-16", "产品升级硬全覆盖", "反事实性能指标补齐且同价；非现实产品声明", "structure_product_upgrade_full_采购分配明细.csv"),
        ("Q3-17", "升级+共享调度", "同场景两端合法；0<=t<=D_k；1元/(单·km)；7场景精确分块", "structure_scenario_comparison.csv;shared_upgrade_transfers.csv"),
        ("Q3-18", "问题三论文中文图表独立导出", "q3_paper_assets.py；1图+2表全中文呈现", "图4_多目标帕累托与智能算法收敛检验.*;表5_*;表6_*;manifest.json"),
        ("Q3-19", "原生整数NSGA-II四目标(含基尼)求解与IGD/HV检验", f"seed=20261127；{'40×60' if quick else '80×160'}；成本/-覆盖/-高风险/站点基尼", "nsga2_pareto_front.csv;nsga2_quality_metrics.csv"),
        ("Q3-20", "24小时站点强制双台轮班敏感性", "13个可部署24h站施加sum(x_i)>=2*y_i；含4000万预算内外对照", "governance_and_shift_sensitivity.csv"),
        ("Q3-21", "单产品/单厂商反集中度治理约束敏感性", "rho in {0.50, 0.35, 0.25}；线性占比约束", "governance_and_shift_sensitivity.csv"),
    ]
    rows = [
        {**common, "实验ID": eid, "目的": purpose, "假设参数随机种子": params, "输出文件": outputs,
         "校验结果": "求解状态见对应CSV；代表方案由verify_q3.py独立重算"}
        for eid, purpose, params, outputs in specs
    ]
    pd.DataFrame(rows).to_csv(RESULT / "experiment_registry.csv", index=False, encoding="utf-8-sig")


def run_all(ins, scales, single_solutions, quick=False):
    t0 = time.perf_counter()
    representatives, priorities, specs, max_capacity = run_representatives(ins, scales)
    logger.info("Q3-03 代表方案完成 (%.2fs)", time.perf_counter() - t0)
    t1 = time.perf_counter()
    scan_solutions, budget_df, coverage_df = run_scans(ins, scales)
    logger.info("Q3-05~08 扫描完成 (%.2fs)", time.perf_counter() - t1)
    t2 = time.perf_counter()
    pareto_df = run_pareto(ins, scales, representatives, scan_solutions)
    run_preferences(ins, scales, priorities)
    logger.info("Q3-04/10 帕累托与偏好完成 (%.2fs)", time.perf_counter() - t2)
    t3 = time.perf_counter()
    run_relaxations_and_substitution(ins, scales, representatives["recommended"], priorities)
    run_governance_and_shift_sensitivity(ins, scales, representatives["recommended"], priorities)
    logger.info("Q3-09/11/20/21 放松、替代与治理/双班敏感性完成 (%.2fs)", time.perf_counter() - t3)
    t4 = time.perf_counter()
    exact, ga_runs = run_algorithm_comparison(ins, scales, priorities, quick)
    run_nsga2_pareto(ins, pareto_df, quick=quick)
    logger.info("Q3-12~15/19 算法对照、GA多种子与NSGA-II完成 (%.2fs)", time.perf_counter() - t4)
    t5 = time.perf_counter()
    run_structure_scenarios(ins, representatives)
    logger.info("Q3-16~17 结构情景完成 (%.2fs)", time.perf_counter() - t5)
    t6 = time.perf_counter()
    write_summary(ins, scales, representatives, ga_runs)
    write_experiment_registry(quick)
    logger.info("摘要与实验台账导出完成 (%.2fs)", time.perf_counter() - t6)
    logger.info("全部扩展实验完成")
