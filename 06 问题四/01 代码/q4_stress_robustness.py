#!/usr/bin/env python3
"""问题四 Q4-1 / Q4-2 / Q4-3：单因素灵敏度、联合压力情景与代表方案稳健性。

统一读取清洗版数据（186 条合法弧、34 可部署站、可达上限 2417 单/日），
并基于问题三代表方案库（low_cost / recommended / coverage_preferred）执行：
1. Q4-1：12 类单因素扫描（价格 ±15%、任务量 ±20%、降价、补贴退坡、产能、门槛、预算等）+ 二分突变点 + 弧裕度
2. Q4-2：36 格确定性联合立方体 + N=1000 相关性蒙特卡洛（economic_only 与 with_threshold_shock 两变体）
3. Q4-3：三套代表方案（low_cost / recommended / coverage_preferred）在 19 确定性 + 145 细网格 + 300 随机情景下的
         “固定原方案事后表现 vs 重新优化最优响应”对照与失效边界识别。

输出写入 ``06 问题四/02 结果/stress_robustness/``。
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import logging
import math
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from q4_core import (  # noqa: E402
    CAPACITY_FACTOR,
    CLEAN_DATA,
    DEFAULT_WORKERS,
    MAX_REACHABLE_COVERAGE,
    RESULT_ROOT,
    SUBSIDY_CAP,
    TOTAL_DEMAND,
    StaticInstance,
    StaticScenario,
    build_q3_recommended_config,
    evaluate_static_units,
    get_base_instance,
    load_q3_representative_plans,
    run_parallel,
    solve_static_lexicographic,
    solve_static_min_cost_at,
    solve_static_weighted,
)

RESULT = RESULT_ROOT / "stress_robustness"
FIGURES = RESULT / "figures"
LOGS = RESULT / "logs"

BASE_RATE = MAX_REACHABLE_COVERAGE / TOTAL_DEMAND  # 2417 / 2467 ≈ 0.97973247
TARGET_COV_NOMINAL = MAX_REACHABLE_COVERAGE       # 2417.0
LOW_COST_FLOOR_RATE = 0.85 * BASE_RATE            # 2054.45 / 2467
SEED = 20261127
GOV35_SHARE_LIMIT = 0.35

_W_BASE = None
_W_PLANS = None
_W_Q3CFG = None


def _get_worker_ctx():
    global _W_BASE, _W_PLANS, _W_Q3CFG
    if _W_BASE is None:
        _W_BASE = get_base_instance()
        _W_PLANS = load_q3_representative_plans(_W_BASE)
        _W_Q3CFG = build_q3_recommended_config(_W_BASE)
    return _W_BASE, _W_PLANS, _W_Q3CFG


def _structure_str(ins: StaticInstance, units: np.ndarray) -> str:
    parts = []
    ii, jj = np.nonzero(units > 0)
    for i, j in zip(ii.tolist(), jj.tolist()):
        parts.append(f"{ins.sids[i]}:{ins.pids[j]}x{int(units[i, j])}")
    return ";".join(parts)


def _max_procurement_shares(ins: StaticInstance, units: np.ndarray) -> tuple[float, float]:
    """返回全网最大单品、单厂商采购台数占比，供 GOV-35 事后审计。"""
    total = float(units.sum())
    if total <= 0:
        return 0.0, 0.0
    by_product = units.sum(axis=0) / total
    by_manufacturer = np.bincount(
        ins.manufacturer_index, weights=units.sum(axis=0),
        minlength=len(ins.manufacturer_levels),
    ) / total
    return float(by_product.max()), float(by_manufacturer.max())


def _solve_point(task: tuple[str, str, str, float, str, StaticScenario]) -> dict[str, Any]:
    """并行单元：对单个 StaticScenario 计算固定推荐/低成本/满覆盖方案与重优化最优响应。"""
    _t0 = time.perf_counter()
    exp_id, factor, parameter, value, grid_name, sc = task
    base, plans, _ = _get_worker_ctx()
    ins = StaticInstance(base, sc)
    fx_rec = evaluate_static_units(ins, plans["recommended"]["units"], sc)
    fx_low = evaluate_static_units(ins, plans["low_cost"]["units"], sc)
    fx_cov = evaluate_static_units(ins, plans["coverage_preferred"]["units"], sc)

    sol, logs = solve_static_lexicographic(ins, use_dominance_pruning=True)
    d_mean = float(np.mean(np.atleast_1d(sc.demand_multiplier)))
    svc_target = MAX_REACHABLE_COVERAGE * d_mean

    # 仅在有希望且不等同于 sol 时求解保覆盖最低支出，避免冗余 MILP
    if svc_target > ins.max_attainable_coverage + 1e-6:
        svc, svc_log = None, {"status": 1, "mip_gap": np.nan, "seconds": 0.0}
    elif sol is not None and abs(sol["covered_tasks"] - svc_target) <= 1e-5:
        svc, svc_log = sol, logs["cost"] or logs["coverage"]
    else:
        svc, svc_log = solve_static_min_cost_at(ins, svc_target, relax_envelope=False, use_dominance_pruning=True)

    if svc is not None:
        svc_free, svc_free_log = svc, svc_log
    elif svc_target > ins.max_attainable_coverage + 1e-6:
        svc_free, svc_free_log = None, {"status": 1, "mip_gap": np.nan, "seconds": 0.0}
    else:
        svc_free, svc_free_log = solve_static_min_cost_at(ins, svc_target, relax_envelope=True, use_dominance_pruning=True)

    rate_target = BASE_RATE * ins.total_demand
    rec_base_units = plans["recommended"]["units"]
    rec_base_str = _structure_str(ins, rec_base_units)
    reopt_str = _structure_str(ins, sol["units"]) if sol else ""

    _row = {
        "experiment_id": exp_id,
        "factor": factor,
        "parameter": parameter,
        "value": float(value) if isinstance(value, (int, float, np.number)) else str(value),
        "grid": grid_name,
        "scenario_key": sc.key(),
        "total_demand": ins.total_demand,
        "rate_target": rate_target,
        "n_arcs": len(ins.arcs),
        "max_attainable_cov": ins.max_attainable_coverage,
        "fixed_recommended_units": fx_rec["total_units"],
        "fixed_recommended_covered": fx_rec["covered_tasks"],
        "fixed_recommended_rate": fx_rec["coverage_rate"],
        "fixed_recommended_annual": fx_rec["annual_cost"],
        "fixed_recommended_tco6": fx_rec["tco6"],
        "fixed_recommended_budget_slack": fx_rec["budget_slack"],
        "fixed_recommended_invalid_units": fx_rec["invalid_units"],
        "fixed_recommended_invalid_detail": fx_rec["invalid_detail"],
        "fixed_recommended_feasible": fx_rec["feasible"],
        "fixed_recommended_max_violation": fx_rec["max_violation"],
        "fixed_lowcost_units": fx_low["total_units"],
        "fixed_lowcost_covered": fx_low["covered_tasks"],
        "fixed_lowcost_annual": fx_low["annual_cost"],
        "fixed_lowcost_tco6": fx_low["tco6"],
        "fixed_lowcost_budget_slack": fx_low["budget_slack"],
        "fixed_lowcost_invalid_units": fx_low["invalid_units"],
        "fixed_lowcost_feasible": fx_low["feasible"],
        "fixed_covpref_units": fx_cov["total_units"],
        "fixed_covpref_covered": fx_cov["covered_tasks"],
        "fixed_covpref_annual": fx_cov["annual_cost"],
        "fixed_covpref_feasible": fx_cov["feasible"],
        "reopt_units": sol["total_units"] if sol else 0,
        "reopt_active_sites": sol["active_sites"] if sol else 0,
        "reopt_covered": sol["covered_tasks"] if sol else 0.0,
        "reopt_rate": sol["coverage_rate"] if sol else 0.0,
        "reopt_annual": sol["annual_cost"] if sol else np.nan,
        "reopt_tco6": sol["tco6"] if sol else np.nan,
        "reopt_budget_slack": sol["budget_slack"] if sol else np.nan,
        "reopt_hhi_product": sol["hhi_product"] if sol else np.nan,
        "reopt_structure": reopt_str,
        "reopt_structure_changed": (reopt_str != rec_base_str) if sol else True,
        "reopt_l1_vs_rec": int(np.abs(sol["units"] - rec_base_units).sum()) if sol else -1,
        "reopt_feasible": sol["feasible"] if sol else False,
        "reopt_max_violation": sol["max_violation"] if sol else np.nan,
        "reopt_gap_vs_rate_target": (rate_target - sol["covered_tasks"]) if sol else np.nan,
        "service_target": svc_target,
        "service_feasible": bool(svc is not None and svc["feasible"]),
        "service_annual": svc["annual_cost"] if svc else np.nan,
        "service_cost_unconstrained": svc_free["annual_cost"] if svc_free else np.nan,
        "service_budget_gap": max(0.0, float(svc_free["annual_cost"] - sc.annual_budget)) if svc_free else np.nan,
        "cov_status": logs["coverage"]["status"],
        "cov_mip_gap": logs["coverage"]["mip_gap"],
        "cov_seconds": logs["coverage"]["seconds"],
        "cost_status": logs["cost"]["status"] if logs["cost"] else -1,
        "cost_seconds": logs["cost"]["seconds"] if logs["cost"] else np.nan,
    }
    _dt = time.perf_counter() - _t0
    if _dt > 1.0:
        print(f"SLOW {_dt:.1f}s {factor} {parameter}={value}", flush=True)
    return _row


def _bisect_thresholds(base: StaticInstance, plans: dict, exp_id: str, factor: str, param: str, values: list[float], make_sc) -> list[dict]:
    """在相邻网格突变区间内用二分查找精确定位结构/弧数/成本突变阈值。"""
    pts = [_solve_point((exp_id, factor, param, v, "bisect_probe", make_sc(v))) for v in values]
    out = []
    for k in range(1, len(pts)):
        r0, r1 = pts[k - 1], pts[k]
        sig0 = (r0["n_arcs"], r0["reopt_units"], r0["reopt_structure"], r0["fixed_recommended_invalid_units"])
        sig1 = (r1["n_arcs"], r1["reopt_units"], r1["reopt_structure"], r1["fixed_recommended_invalid_units"])
        if sig0 != sig1:
            lo, hi = float(values[k - 1]), float(values[k])
            for _ in range(28):
                if hi - lo <= 1e-6:
                    break
                mid = 0.5 * (lo + hi)
                rm = _solve_point((exp_id, factor, param, mid, "bisection", make_sc(mid)))
                sigm = (rm["n_arcs"], rm["reopt_units"], rm["reopt_structure"], rm["fixed_recommended_invalid_units"])
                if sigm == sig0:
                    lo = mid
                else:
                    hi = mid
            out.append({
                "experiment_id": exp_id, "factor": factor, "parameter": param,
                "lo_val": lo, "hi_val": hi,
                "before_arcs": r0["n_arcs"], "after_arcs": r1["n_arcs"],
                "before_units": r0["reopt_units"], "after_units": r1["reopt_units"],
                "before_cov": r0["reopt_covered"], "after_cov": r1["reopt_covered"],
                "before_cost": r0["reopt_annual"], "after_cost": r1["reopt_annual"],
                "before_invalid": r0["fixed_recommended_invalid_units"], "after_invalid": r1["fixed_recommended_invalid_units"],
            })
    return out


def _detect_breakpoints(df: pd.DataFrame, val_col: str, metrics: list[str]) -> pd.DataFrame:
    df = df.sort_values(val_col).reset_index(drop=True)
    out = []
    for m in metrics:
        vals = df[m].to_numpy()
        for k in range(1, len(df)):
            b, a = vals[k - 1], vals[k]
            if pd.isna(b) or pd.isna(a):
                continue
            if abs(float(a) - float(b)) > 1e-7:
                out.append({
                    "experiment_id": df["experiment_id"].iloc[k],
                    "parameter": df["parameter"].iloc[k],
                    "metric": m,
                    "val_before": df[val_col].iloc[k - 1],
                    "val_after": df[val_col].iloc[k],
                    "metric_before": float(b),
                    "metric_after": float(a),
                    "delta": float(a) - float(b),
                })
    return pd.DataFrame(out)


def _build_monte_carlo(n_samples: int, seed: int) -> pd.DataFrame:
    """生成相关性联合压力样本：高需求伴随价格上涨，有效产能下行，补贴离散退坡。"""
    rng = np.random.default_rng(seed)
    base, _, _ = _get_worker_ctx()
    n_s = len(base.sids)
    # 共同宏观因子 z_common 与需求因子 z_dem
    z_common = rng.normal(size=n_samples)
    # 站间需求相关性 rho=0.5: sqrt(0.5)*z_common + sqrt(0.5)*eps_site
    eps_site = rng.normal(size=(n_samples, n_s))
    dem_log = 0.10 * (math.sqrt(0.5) * z_common[:, None] + math.sqrt(0.5) * eps_site)
    dem_mult = np.clip(np.exp(dem_log), 0.80, 1.20)
    # 价格与共同需求因子相关性 rho=0.4（高需求伴随价格上升）
    z_price = 0.4 * z_common + math.sqrt(1.0 - 0.16) * rng.normal(size=n_samples)
    price_mult = np.clip(np.exp(0.07 * z_price), 0.85, 1.15)
    cap_factor = np.clip(rng.normal(0.92, 0.03, size=n_samples), 0.80, 0.92)
    sub_rate = rng.choice([0.30, 0.25, 0.15], size=n_samples, p=[0.50, 0.25, 0.25])
    fit_mult = rng.uniform(1.00, 1.15, size=n_samples)
    load_mult = rng.uniform(1.00, 1.10, size=n_samples)
    budget = rng.uniform(2600.0, 4000.0, size=n_samples)

    df = pd.DataFrame({
        "sample_id": np.arange(n_samples),
        "demand_mean_mult": dem_mult.mean(axis=1),
        "price_mult": price_mult,
        "capacity_factor": cap_factor,
        "subsidy_rate": sub_rate,
        "fit_mult": fit_mult,
        "load_mult": load_mult,
        "annual_budget": budget,
    })
    for i, sid in enumerate(base.sids):
        df[f"d_{sid}"] = dem_mult[:, i]
    return df


def _run_mc_sample(task: tuple[str, dict[str, Any], list[str]]) -> dict[str, Any]:
    variant, sample_row, sids = task
    d_vec = np.array([sample_row[f"d_{s}"] for s in sids], dtype=float)
    fit_m = float(sample_row["fit_mult"]) if variant == "with_threshold_shock" else 1.0
    load_m = float(sample_row["load_mult"]) if variant == "with_threshold_shock" else 1.0
    b_val = float(sample_row["annual_budget"])
    sc = StaticScenario(
        label=f"MC_{variant}_{sample_row['sample_id']}",
        demand_multiplier=d_vec,
        global_price_multiplier=float(sample_row["price_mult"]),
        capacity_factor=float(sample_row["capacity_factor"]),
        subsidy_rate=float(sample_row["subsidy_rate"]),
        fit_multiplier=fit_m,
        load_scale=load_m,
        annual_budget=b_val,
        procurement_cap=0.85 * b_val,
        om_cap=min(900.0, b_val),
    )
    res = _solve_point(("Q4S-16", variant, "monte_carlo", int(sample_row["sample_id"]), variant, sc))
    res["sample_id"] = int(sample_row["sample_id"])
    res["variant"] = variant
    res["price_mult"] = float(sample_row["price_mult"])
    res["capacity_factor"] = float(sample_row["capacity_factor"])
    res["subsidy_rate"] = float(sample_row["subsidy_rate"])
    res["annual_budget"] = b_val
    res["fit_mult"] = fit_m
    res["load_mult"] = load_m
    return res


# --------------------------------------------------------------------------------------
# Q4-3 候选方案压力测试与稳健性对比（三方案 × 确定性 / 网格 / 随机联合）
# --------------------------------------------------------------------------------------
def _robust_scenarios_det() -> list[dict[str, Any]]:
    return [
        {"sid": "S00_nominal", "family": "基准", "price": 1.0, "task": 1.0, "cap": 0.92, "sub": 0.30, "budget": 4000.0, "note": "2027清洗版基准"},
        {"sid": "S01_price_up15", "family": "单价", "price": 1.15, "task": 1.0, "cap": 0.92, "sub": 0.30, "budget": 4000.0, "note": "全产品单价+15%"},
        {"sid": "S02_price_down15", "family": "单价", "price": 0.85, "task": 1.0, "cap": 0.92, "sub": 0.30, "budget": 4000.0, "note": "全产品单价-15%"},
        {"sid": "S03_task_up20", "family": "任务量", "price": 1.0, "task": 1.20, "cap": 0.92, "sub": 0.30, "budget": 4000.0, "note": "全站日均任务量+20%"},
        {"sid": "S04_task_down20", "family": "任务量", "price": 1.0, "task": 0.80, "cap": 0.92, "sub": 0.30, "budget": 4000.0, "note": "全站日均任务量-20%"},
        {"sid": "S05_tech_2028", "family": "技术降价", "price": 0.88, "task": 1.0, "cap": 0.92, "sub": 0.30, "budget": 4000.0, "note": "2028技术降价0.88"},
        {"sid": "S06_tech_2029", "family": "技术降价", "price": 0.80, "task": 1.0, "cap": 0.92, "sub": 0.30, "budget": 4000.0, "note": "2029技术降价0.80"},
        {"sid": "S07_sub_2028", "family": "补贴退坡", "price": 1.0, "task": 1.0, "cap": 0.92, "sub": 0.25, "budget": 4000.0, "note": "补贴30%->25%"},
        {"sid": "S08_sub_2029", "family": "补贴退坡", "price": 1.0, "task": 1.0, "cap": 0.92, "sub": 0.15, "budget": 4000.0, "note": "补贴30%->15%"},
        {"sid": "S09_cap_85", "family": "产能", "price": 1.0, "task": 1.0, "cap": 0.85, "sub": 0.30, "budget": 4000.0, "note": "有效产能0.92->0.85"},
        {"sid": "S10_cap_78", "family": "产能", "price": 1.0, "task": 1.0, "cap": 0.78, "sub": 0.30, "budget": 4000.0, "note": "有效产能0.92->0.78"},
        {"sid": "S11_budget_3200", "family": "预算", "price": 1.0, "task": 1.0, "cap": 0.92, "sub": 0.30, "budget": 3200.0, "note": "年度额度4000->3200"},
        {"sid": "S12_budget_2800", "family": "预算", "price": 1.0, "task": 1.0, "cap": 0.92, "sub": 0.30, "budget": 2800.0, "note": "年度额度4000->2800（低于正式推荐固定支出3831.9）"},
        {"sid": "S13_budget_2400", "family": "预算", "price": 1.0, "task": 1.0, "cap": 0.92, "sub": 0.30, "budget": 2400.0, "note": "年度额度4000->2400"},
        {"sid": "C01_mid_stress", "family": "联合", "price": 1.15, "task": 1.20, "cap": 0.85, "sub": 0.15, "budget": 3200.0, "note": "高需求+低产能+高价+补贴退坡+预算3200"},
        {"sid": "C02_severe_stress", "family": "联合", "price": 1.15, "task": 1.20, "cap": 0.78, "sub": 0.10, "budget": 2800.0, "note": "严重联合压力：高价高需低产能+紧预算2800"},
        {"sid": "C03_benign", "family": "联合", "price": 0.85, "task": 0.80, "cap": 0.98, "sub": 0.30, "budget": 4000.0, "note": "有利情景：降价15%+需求-20%"},
        {"sid": "C04_tech_sub_task", "family": "联合", "price": 0.88, "task": 1.20, "cap": 0.90, "sub": 0.15, "budget": 4000.0, "note": "2028降价+补贴退坡+高需求"},
        {"sid": "C05_task_cap", "family": "联合", "price": 1.0, "task": 1.20, "cap": 0.82, "sub": 0.30, "budget": 4000.0, "note": "需求+20%与产能降至0.82组合"},
    ]


def _robust_scenarios_grid() -> list[dict[str, Any]]:
    rows = []
    grids = {
        "单价系数": ("price", [round(0.70 + 0.025 * k, 4) for k in range(25)]),
        "任务量系数": ("task", [round(0.70 + 0.025 * k, 4) for k in range(29)]),
        "产能系数": ("cap", [round(0.50 + 0.02 * k, 4) for k in range(26)]),
        "补贴比例": ("sub", [round(0.00 + 0.015 * k, 5) for k in range(21)]),
        "年度预算": ("budget", [600, 800, 1000, 1200, 1500, 1750, 2000, 2200, 2400, 2600, 2700, 2800, 2900, 2950, 3000, 3050, 3100, 3200, 3400, 3600, 3800, 4000]),
    }
    for pname, (field, vals) in grids.items():
        for v in vals:
            d = {"sid": f"G_{field}_{v:g}", "family": f"网格-{pname}", "price": 1.0, "task": 1.0, "cap": 0.92, "sub": 0.30, "budget": 4000.0, "note": f"{pname}={v:g}", "scan_param": pname, "scan_val": float(v)}
            d[field] = float(v)
            rows.append(d)
    return rows


def _robust_scenarios_ensemble(n: int, seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed + 77)
    rows = []
    for k in range(n):
        rows.append({
            "sid": f"E{k:03d}",
            "family": "随机联合",
            "price": float(rng.uniform(0.85, 1.15)),
            "task": float(rng.uniform(0.80, 1.20)),
            "cap": float(rng.uniform(0.78, 0.96)),
            "sub": float(rng.uniform(0.15, 0.30)),
            "budget": float(rng.uniform(2400.0, 4000.0)),
            "note": "独立均匀抽样",
        })
    return rows


def _eval_robust_scenario(task: tuple[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """对单个稳健性情景评估 low_cost / recommended / coverage_preferred 固定 vs 重优化表现。"""
    group_name, sdef = task
    base, plans, q3cfg = _get_worker_ctx()
    sc = StaticScenario(
        label=sdef["sid"],
        demand_multiplier=sdef["task"],
        global_price_multiplier=sdef["price"],
        capacity_factor=sdef["cap"],
        subsidy_rate=sdef["sub"],
        annual_budget=sdef["budget"],
        procurement_cap=0.85 * sdef["budget"],
        om_cap=min(900.0, sdef["budget"]),
    )
    ins = StaticInstance(base, sc)
    task_mult = float(sdef["task"])
    low_floor = 0.85 * MAX_REACHABLE_COVERAGE * task_mult
    rec_floor_95 = 0.95 * MAX_REACHABLE_COVERAGE * task_mult
    scales = q3cfg["scales"]

    scheme_specs = [
        ("low_cost", "低成本方案(85%可达覆盖)", plans["low_cost"]["units"], low_floor),
        ("recommended", "最终推荐方案(双班+35%)", plans["recommended"]["units"], rec_floor_95),
        ("coverage_preferred", "满覆盖偏好方案", plans["coverage_preferred"]["units"], rec_floor_95),
    ]
    out_rows = []
    for scheme_id, scheme_name, nom_units, cov_floor in scheme_specs:
        # 1) 固定原方案事后表现
        fx = evaluate_static_units(ins, nom_units, sc)
        fx_cov_fail = fx["covered_tasks"] < cov_floor - 1e-6
        fx_hard_fail = not fx["feasible"]
        fx_fail = fx_cov_fail or fx_hard_fail
        fx_max_product_share, fx_max_manufacturer_share = _max_procurement_shares(ins, nom_units)
        out_rows.append({
            "group": group_name, "sid": sdef["sid"], "family": sdef["family"], "note": sdef["note"],
            "scan_param": sdef.get("scan_param", ""), "scan_val": sdef.get("scan_val", np.nan),
            "price": sdef["price"], "task": sdef["task"], "cap": sdef["cap"], "sub": sdef["sub"], "budget": sdef["budget"],
            "scheme": scheme_id, "scheme_name": scheme_name, "mode": "fixed",
            "feasible": fx["feasible"], "cov_floor": cov_floor,
            "cov_fail": fx_cov_fail, "hard_fail": fx_hard_fail, "overall_fail": fx_fail,
            "total_units": fx["total_units"], "active_sites": fx["active_sites"],
            "covered_tasks": fx["covered_tasks"], "coverage_rate": fx["coverage_rate"],
            "gap_vs_floor": max(0.0, cov_floor - fx["covered_tasks"]),
            "annual_cost": fx["annual_cost"], "tco6": fx["tco6"],
            "budget_slack": fx["budget_slack"], "procurement_slack": fx["procurement_slack"],
            "over_budget": max(0.0, -fx["budget_slack"]),
            "max_product_share": fx_max_product_share,
            "max_manufacturer_share": fx_max_manufacturer_share,
            "l1_vs_nominal": 0, "structure_same": True,
            "solver_status": 0, "solver_success": True, "solver_mip_gap": 0.0, "solver_seconds": 0.0,
        })

        # 2) 按对应决策规则重新优化。默认60秒；无 incumbent 或最终推荐
        # 未证明最优时延长至300秒，求解器证明不可行则不重试。
        def _solve_rule(time_limit: float):
            if scheme_id == "low_cost":
                return solve_static_min_cost_at(
                    ins, low_floor - 1e-7, time_limit=time_limit, use_dominance_pruning=True
                )
            if scheme_id == "recommended":
                return solve_static_weighted(
                    ins, q3cfg["weights"]["recommended"], q3cfg["priorities"]["combined"],
                    scales, q3cfg["priority_scales"]["combined"], time_limit=time_limit,
                    use_dominance_pruning=False, concentration_limit=GOV35_SHARE_LIMIT,
                    enforce_dual_shift=True,
                )
            return solve_static_weighted(
                ins, q3cfg["weights"]["coverage_preferred"], q3cfg["priorities"]["task"],
                scales, q3cfg["priority_scales"]["task"], time_limit=time_limit,
                use_dominance_pruning=True,
            )

        sol, log = _solve_rule(60.0)
        proven_infeasible = sol is None and int(log.get("status", -1)) == 2
        # 最终推荐必须证明最优；其他对照方案若无 incumbent 也延长重试。
        # 对照方案若已有可行 incumbent，则保留并如实记录非零 MIP gap，
        # 不把“未证明最优”误写成“模型不可行”或“方案失效”。
        needs_retry = sol is None or (scheme_id == "recommended" and not log.get("success", False))
        if not proven_infeasible and needs_retry:
            sol, log = _solve_rule(300.0)
        proven_infeasible = sol is None and int(log.get("status", -1)) == 2
        incomplete_without_incumbent = sol is None and not proven_infeasible
        recommended_not_optimal = scheme_id == "recommended" and not log.get("success", False)
        if incomplete_without_incumbent or recommended_not_optimal:
            raise RuntimeError(
                f"重优化未完成，不能把求解器状态当作情景失效：{sdef['sid']} / "
                f"{scheme_id} / {log.get('message', 'no incumbent')}"
            )
        if sol is None:
            out_rows.append({
                "group": group_name, "sid": sdef["sid"], "family": sdef["family"], "note": sdef["note"],
                "scan_param": sdef.get("scan_param", ""), "scan_val": sdef.get("scan_val", np.nan),
                "price": sdef["price"], "task": sdef["task"], "cap": sdef["cap"], "sub": sdef["sub"], "budget": sdef["budget"],
                "scheme": scheme_id, "scheme_name": scheme_name, "mode": "reopt",
                "feasible": False, "cov_floor": cov_floor,
                "cov_fail": True, "hard_fail": True, "overall_fail": True,
                "total_units": 0, "active_sites": 0, "covered_tasks": 0.0, "coverage_rate": 0.0,
                "gap_vs_floor": cov_floor, "annual_cost": np.nan, "tco6": np.nan,
                "budget_slack": np.nan, "procurement_slack": np.nan, "over_budget": np.nan,
                "max_product_share": np.nan, "max_manufacturer_share": np.nan,
                "l1_vs_nominal": -1, "structure_same": False,
                "solver_status": int(log.get("status", -1)),
                "solver_success": bool(log.get("success", False)),
                "solver_mip_gap": float(log.get("mip_gap", np.nan)),
                "solver_seconds": float(log.get("seconds", 0.0)),
            })
        else:
            ro_cov_fail = sol["covered_tasks"] < cov_floor - 1e-6
            ro_hard_fail = not sol["feasible"]
            ro_fail = ro_cov_fail or ro_hard_fail
            l1 = int(np.abs(sol["units"] - nom_units).sum())
            ro_max_product_share, ro_max_manufacturer_share = _max_procurement_shares(ins, sol["units"])
            out_rows.append({
                "group": group_name, "sid": sdef["sid"], "family": sdef["family"], "note": sdef["note"],
                "scan_param": sdef.get("scan_param", ""), "scan_val": sdef.get("scan_val", np.nan),
                "price": sdef["price"], "task": sdef["task"], "cap": sdef["cap"], "sub": sdef["sub"], "budget": sdef["budget"],
                "scheme": scheme_id, "scheme_name": scheme_name, "mode": "reopt",
                "feasible": sol["feasible"], "cov_floor": cov_floor,
                "cov_fail": ro_cov_fail, "hard_fail": ro_hard_fail, "overall_fail": ro_fail,
                "total_units": sol["total_units"], "active_sites": sol["active_sites"],
                "covered_tasks": sol["covered_tasks"], "coverage_rate": sol["coverage_rate"],
                "gap_vs_floor": max(0.0, cov_floor - sol["covered_tasks"]),
                "annual_cost": sol["annual_cost"], "tco6": sol["tco6"],
                "budget_slack": sol["budget_slack"], "procurement_slack": sol["procurement_slack"],
                "over_budget": max(0.0, -sol["budget_slack"]),
                "max_product_share": ro_max_product_share,
                "max_manufacturer_share": ro_max_manufacturer_share,
                "l1_vs_nominal": l1, "structure_same": l1 == 0,
                "solver_status": int(log.get("status", 0)),
                "solver_success": bool(log.get("success", False)),
                "solver_mip_gap": float(log.get("mip_gap", np.nan)),
                "solver_seconds": float(log.get("seconds", 0.0)),
            })
    return out_rows


def _make_diagnostic_figures(
    price_df: pd.DataFrame,
    dem_df: pd.DataFrame,
    cap_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    mc_df: pd.DataFrame,
    rob_grid: pd.DataFrame,
) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.sans-serif": [
            "Noto Sans CJK SC", "WenQuanYi Zen Hei", "Heiti SC",
            "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans",
        ],
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # 1) 单因素四联图
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    for ax, df, xlab, title in [
        (axes[0, 0], price_df[price_df["value"] <= 1.35], "单价系数", "单价扰动：固定 vs 重优化"),
        (axes[0, 1], dem_df, "任务量系数", "任务量扰动：覆盖与底线对比"),
        (axes[1, 0], cap_df, "有效产能折算系数", "有效产能扰动（基准 0.92）"),
        (axes[1, 1], sub_df, "购置补贴比例", "补贴退坡：首年支出响应"),
    ]:
        df = df.sort_values("value")
        if "补贴" in xlab:
            ax.plot(df["value"], df["fixed_recommended_annual"], label="固定推荐-首年支出", color="#C62828", lw=1.8)
            ax.plot(df["value"], df["reopt_annual"], label="重优化-首年支出", color="#1565C0", ls="--", lw=1.8)
            ax.set_ylabel("首年支出 (万元)")
        else:
            ax.plot(df["value"], df["fixed_recommended_covered"], label="固定推荐-覆盖", color="#C62828", lw=1.8)
            ax.plot(df["value"], df["reopt_covered"], label="重优化-覆盖", color="#1565C0", ls="--", lw=1.8)
            ax.plot(df["value"], df["rate_target"], label="基准覆盖率参考线", color="#616161", ls=":", lw=1.2)
            ax.set_ylabel("覆盖任务量 (单/日)")
        ax.set_xlabel(xlab)
        ax.set_title(title)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_q4s_single_factor.png", dpi=220)
    plt.close(fig)

    # 2) 蒙特卡洛散点与联合失效
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for var, col, lbl in [("economic_only", "#1565C0", "仅经济/运营冲击"), ("with_threshold_shock", "#D84315", "叠加门槛收紧")]:
        sub = mc_df[mc_df["variant"] == var]
        ax1.scatter(sub["fixed_recommended_covered"], sub["fixed_recommended_annual"], s=14, alpha=0.45, color=col, label=lbl)
        ax2.scatter(sub["reopt_covered"], sub["reopt_annual"], s=14, alpha=0.45, color=col, label=lbl)
    ax1.set_title("固定推荐方案蒙特卡洛分布 (N=1000)")
    ax1.set_xlabel("覆盖任务量 (单/日)")
    ax1.set_ylabel("首年支出 (万元)")
    ax1.legend()
    ax2.set_title("重新优化方案蒙特卡洛分布 (N=1000)")
    ax2.set_xlabel("覆盖任务量 (单/日)")
    ax2.set_ylabel("首年支出 (万元)")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_q4s_monte_carlo.png", dpi=220)
    plt.close(fig)

    # 3) 三方案稳健性边界（预算与任务量）
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for sch, col, lbl in [("low_cost", "#2E7D32", "低成本方案"), ("recommended", "#C62828", "推荐方案"), ("coverage_preferred", "#1565C0", "满覆盖偏好方案")]:
        sub_b = rob_grid[(rob_grid["scan_param"] == "年度预算") & (rob_grid["scheme"] == sch) & (rob_grid["mode"] == "fixed")].sort_values("scan_val")
        ax1.plot(sub_b["scan_val"], sub_b["over_budget"], color=col, lw=1.8, label=lbl)
        sub_t = rob_grid[(rob_grid["scan_param"] == "任务量系数") & (rob_grid["scheme"] == sch) & (rob_grid["mode"] == "fixed")].sort_values("scan_val")
        ax2.plot(sub_t["scan_val"], sub_t["gap_vs_floor"], color=col, lw=1.8, label=lbl)
    ax1.set_title("固定原方案在预算收紧下的超支额")
    ax1.set_xlabel("年度预算 (万元)")
    ax1.set_ylabel("超支金额 (万元)")
    ax1.legend()
    ax2.set_title("固定原方案在任务增长下的底线缺口")
    ax2.set_xlabel("任务量系数")
    ax2.set_ylabel("低于各自覆盖底线缺口 (单/日)")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_q4s_robustness_boundaries.png", dpi=220)
    plt.close(fig)


def run_stress_and_robustness(quick: bool = False, workers: int = DEFAULT_WORKERS) -> dict[str, Any]:
    t0 = time.perf_counter()
    for d in (RESULT, FIGURES, LOGS):
        d.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("q4_stress_robustness")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(logging.FileHandler(LOGS / "run.log", mode="w", encoding="utf-8"))
    logger.addHandler(logging.StreamHandler())

    base, plans, q3cfg = _get_worker_ctx()
    st_base = StaticInstance(base, StaticScenario())
    logger.info("Q4-1/2/3 启动：产品=%d, 站点=%d, 合法弧=%d, 可达上限=%.1f, workers=%d, quick=%s",
                len(base.pids), len(base.sids), len(base.arcs), st_base.max_attainable_coverage, workers, quick)

    # 1. Q4S-01 基准复现与模型等价性
    base_row = _solve_point(("Q4S-01", "base", "baseline", 1.0, "base", StaticScenario()))
    sol_full, _ = solve_static_lexicographic(st_base, use_dominance_pruning=False)
    base_row["full_vs_pruned_cost_diff"] = abs(base_row["reopt_annual"] - sol_full["annual_cost"])
    pd.DataFrame([base_row]).to_csv(RESULT / "baseline_reproduction.csv", index=False, encoding="utf-8-sig")

    # 2. Q4-1 单因素扫描任务批量构造与并行求解
    scan_specs = [
        ("Q4S-02", "uniform_price", "global_price_multiplier",
         [round(0.70 + 0.01 * k, 4) for k in range(61)] + [0.50, 0.55, 0.60, 0.65, 1.50, 2.00, 2.50, 3.00],
         lambda v: StaticScenario(label=f"gp={v:g}", global_price_multiplier=float(v)),
         "scan_uniform_price.csv"),
        ("Q4S-04", "demand", "demand_multiplier",
         [round(0.60 + 0.01 * k, 4) for k in range(101)],
         lambda v: StaticScenario(label=f"d={v:g}", demand_multiplier=float(v)),
         "scan_demand.csv"),
        ("Q4S-05", "capacity", "capacity_factor",
         [round(0.60 + 0.01 * k, 4) for k in range(41)],
         lambda v: StaticScenario(label=f"cap={v:g}", capacity_factor=float(v)),
         "scan_capacity.csv"),
        ("Q4S-06", "subsidy", "subsidy_rate",
         [round(0.00 + 0.005 * k, 4) for k in range(61)],
         lambda v: StaticScenario(label=f"sub={v:g}", subsidy_rate=float(v)),
         "scan_subsidy.csv"),
        ("Q4S-08", "fit_threshold", "fit_multiplier",
         [round(0.85 + 0.005 * k, 4) for k in range(71)],
         lambda v: StaticScenario(label=f"fit={v:g}", fit_multiplier=float(v)),
         "scan_fit_threshold.csv"),
        ("Q4S-09a", "load_threshold", "load_scale",
         [round(0.50 + 0.01 * k, 4) for k in range(81)],
         lambda v: StaticScenario(label=f"load={v:g}", load_scale=float(v)),
         "scan_load_threshold.csv"),
        ("Q4S-09b", "precision_threshold", "precision_scale",
         [round(0.50 + 0.02 * k, 4) for k in range(76)],
         lambda v: StaticScenario(label=f"prec={v:g}", precision_scale=float(v)),
         "scan_precision_threshold.csv"),
        ("Q4S-09c", "battery_threshold", "battery_scale",
         [round(0.60 + 0.02 * k, 4) for k in range(31)],
         lambda v: StaticScenario(label=f"bat={v:g}", battery_scale=float(v)),
         "scan_battery_threshold.csv"),
        ("Q4S-10", "site_cap", "site_cap_abs",
         [1, 2, 3, 4, 5, 6],
         lambda v: StaticScenario(label=f"ub={int(v)}", site_cap_abs=int(v)),
         "scan_site_cap.csv"),
        ("Q4S-11", "procurement_cap", "procurement_cap",
         list(range(500, 3600, 100)) + [2300, 2350, 2358.94, 2400],
         lambda v: StaticScenario(label=f"P={v:g}", procurement_cap=float(v)),
         "scan_procurement_cap.csv"),
        ("Q4S-12", "om_cap", "om_cap",
         list(range(50, 950, 25)) + [165.21],
         lambda v: StaticScenario(label=f"OM={v:g}", om_cap=float(v)),
         "scan_om_cap.csv"),
        ("Q4S-13", "annual_budget", "annual_budget",
         list(range(600, 4600, 100)) + [2941.77, 3000.15],
         lambda v: StaticScenario(label=f"B={v:g}", annual_budget=float(v)),
         "scan_annual_budget.csv"),
    ]

    all_tasks = []
    task_slices: dict[str, tuple[int, int, str]] = {}
    for eid, fac, par, vals, fn, fname in scan_specs:
        uniq_vals = sorted(set(vals))
        s_idx = len(all_tasks)
        for v in uniq_vals:
            all_tasks.append((eid, fac, par, v, "grid", fn(v)))
        task_slices[eid] = (s_idx, len(all_tasks), fname)

    # Q4S-03 在用单品价格扰动
    used_pids = sorted([base.pids[j] for j in range(len(base.pids)) if plans["recommended"]["units"][:, j].sum() > 0])
    pp_vals = [round(0.60 + 0.02 * k, 4) for k in range(51)]
    pp_start = len(all_tasks)
    pp_pids = []
    for pid in used_pids:
        for v in pp_vals:
            all_tasks.append(("Q4S-03", "product_price", f"price_{pid}", v, "grid",
                              StaticScenario(label=f"{pid}={v:g}", product_price_multipliers={pid: float(v)})))
            pp_pids.append(pid)

    # Q4S-07 技术降价 × 补贴退坡 2D 网格 + 命名年
    yr_start = len(all_tasks)
    yr_grid_meta = []
    for tech in [1.00, 0.94, 0.88, 0.84, 0.80, 0.72]:
        for sub in [0.30, 0.25, 0.20, 0.15, 0.10, 0.00]:
            all_tasks.append(("Q4S-07", "tech_subsidy", f"tech={tech:.2f}|sub={sub:.2f}", tech, "2d_grid",
                              StaticScenario(label=f"t={tech:.2f}_s={sub:.2f}", global_price_multiplier=tech, subsidy_rate=sub)))
            yr_grid_meta.append((tech, sub))

    named_start = len(all_tasks)
    named_specs = [
        ("2027基准", 1.00, 0.30),
        ("2028降价+退坡", 0.88, 0.25),
        ("2029降价+退坡", 0.80, 0.15),
        ("2030外推", 0.72, 0.00),
    ]
    for nm, tech, sub in named_specs:
        all_tasks.append(("Q4S-07", "named_year", nm, tech, "named",
                          StaticScenario(label=nm, global_price_multiplier=tech, subsidy_rate=sub)))

    # Q4S-15 36格确定性联合立方体 + 紧预算极端情景
    cube_start = len(all_tasks)
    cube_meta = []
    for d in [0.80, 1.00, 1.20]:
        for cap in [0.82, 0.92]:
            for gp in [0.85, 1.00, 1.15]:
                for sub in [0.15, 0.30]:
                    all_tasks.append(("Q4S-15", "joint_cube", f"d={d}|cap={cap}|gp={gp}|sub={sub}", d, "cube",
                                      StaticScenario(label=f"cube_d{d}_c{cap}_p{gp}_s{sub}",
                                                     demand_multiplier=d, capacity_factor=cap,
                                                     global_price_multiplier=gp, subsidy_rate=sub)))
                    cube_meta.append((d, cap, gp, sub))
    # 极端紧预算补充情景
    extreme_meta = [
        (1.20, 0.80, 1.15, 0.15, 2500.0, "极端压力_紧预算2500"),
        (1.20, 0.80, 1.15, 0.00, 2000.0, "极端压力_零补贴2000"),
    ]
    for d, cap, gp, sub, bud, lbl in extreme_meta:
        all_tasks.append(("Q4S-15", "joint_extreme", lbl, d, "extreme",
                          StaticScenario(label=lbl, demand_multiplier=d, capacity_factor=cap,
                                         global_price_multiplier=gp, subsidy_rate=sub,
                                         annual_budget=bud, procurement_cap=0.85 * bud, om_cap=min(900.0, bud))))
        cube_meta.append((d, cap, gp, sub))

    logger.info("并行求解 Q4-1/Q4-2 单因素与联合立方体共 %d 个情景...", len(all_tasks))
    all_results = run_parallel(_solve_point, all_tasks, max_workers=workers, chunksize=8)

    scan_dfs: dict[str, pd.DataFrame] = {}
    bp_frames = []
    for eid, (s_idx, e_idx, fname) in task_slices.items():
        df_s = pd.DataFrame(all_results[s_idx:e_idx]).sort_values("value").reset_index(drop=True)
        df_s.to_csv(RESULT / fname, index=False, encoding="utf-8-sig")
        scan_dfs[eid] = df_s
        bp = _detect_breakpoints(df_s, "value", ["n_arcs", "reopt_units", "reopt_covered", "reopt_annual", "fixed_recommended_invalid_units"])
        if not bp.empty:
            bp_frames.append(bp)

    pp_df = pd.DataFrame(all_results[pp_start:yr_start])
    pp_df["product_id"] = pp_pids
    pp_df.to_csv(RESULT / "scan_product_price.csv", index=False, encoding="utf-8-sig")

    yr_df = pd.DataFrame(all_results[yr_start:named_start])
    yr_df["tech_coef"] = [x[0] for x in yr_grid_meta]
    yr_df["subsidy_rate"] = [x[1] for x in yr_grid_meta]
    yr_df.to_csv(RESULT / "year_coefficient_grid.csv", index=False, encoding="utf-8-sig")

    nm_df = pd.DataFrame(all_results[named_start:cube_start])
    nm_df["scenario_name"] = [x[0] for x in named_specs]
    nm_df["tech_coef"] = [x[1] for x in named_specs]
    nm_df["subsidy_rate"] = [x[2] for x in named_specs]
    nm_df.to_csv(RESULT / "year_named_scenarios.csv", index=False, encoding="utf-8-sig")

    cube_df = pd.DataFrame(all_results[cube_start:])
    cube_df["demand_mult"] = [x[0] for x in cube_meta]
    cube_df["capacity_factor"] = [x[1] for x in cube_meta]
    cube_df["price_mult"] = [x[2] for x in cube_meta]
    cube_df["subsidy_rate"] = [x[3] for x in cube_meta]
    cube_df.to_csv(RESULT / "joint_cube.csv", index=False, encoding="utf-8-sig")

    pd.concat(bp_frames, ignore_index=True).to_csv(RESULT / "grid_breakpoints.csv", index=False, encoding="utf-8-sig")

    # 二分精确阈值 & 在用弧裕度
    bisect_rows = []
    for eid, fac, par, vals, fn in [
        ("Q4S-14", "demand", "demand_multiplier", [0.80, 0.90, 1.00, 1.05, 1.10, 1.15, 1.20],
         lambda v: StaticScenario(label=f"b_d={v:g}", demand_multiplier=float(v))),
        ("Q4S-14", "capacity", "capacity_factor", [0.75, 0.80, 0.85, 0.88, 0.92, 0.96],
         lambda v: StaticScenario(label=f"b_cap={v:g}", capacity_factor=float(v))),
        ("Q4S-14", "precision", "precision_scale", [0.90, 1.00, 1.20, 1.40, 1.60, 1.80, 2.00],
         lambda v: StaticScenario(label=f"b_prec={v:g}", precision_scale=float(v))),
        ("Q4S-14", "fit", "fit_multiplier", [0.95, 1.00, 1.03, 1.06, 1.10, 1.15],
         lambda v: StaticScenario(label=f"b_fit={v:g}", fit_multiplier=float(v))),
    ]:
        bisect_rows.extend(_bisect_thresholds(st_base, plans, eid, fac, par, vals, fn))
    pd.DataFrame(bisect_rows).to_csv(RESULT / "bisection_thresholds.csv", index=False, encoding="utf-8-sig")

    # 在用弧门槛裕度
    margin_rows = []
    rec_u = plans["recommended"]["units"]
    ii, jj = np.nonzero(rec_u > 0)
    for i, j in zip(ii.tolist(), jj.tolist()):
        sid, pid = base.sids[i], base.pids[j]
        fit_val = float(base.matrix.loc[sid, pid])
        fit_req = float(base.sites.loc[sid, "适配分阈值"])
        load_val = float(base.products.loc[pid, "额定负载(kg)"])
        load_req = float(base.sites.loc[sid, "最低负载(kg)"])
        prec_val = float(base.products.loc[pid, "重复定位精度(mm)"])
        prec_req = float(base.sites.loc[sid, "最高定位精度(mm)"])
        bat_val = float(base.products.loc[pid, "续航(h)"])
        bat_req = float(base.sites.loc[sid, "最低续航(h)"])
        margin_rows.append({
            "站点编号": sid, "产品编号": pid, "推荐台数": int(rec_u[i, j]),
            "适配分": fit_val, "适配分阈值": fit_req, "适配裕度比例": (fit_val - fit_req) / max(fit_req, 1e-9),
            "额定负载": load_val, "最低负载": load_req, "负载裕度比例": (load_val - load_req) / max(load_req, 1e-9),
            "重复定位精度": prec_val, "最高定位精度": prec_req, "精度裕度比例": (prec_req - prec_val) / max(prec_req, 1e-9),
            "续航": bat_val, "最低续航": bat_req, "续航裕度比例": (bat_val - bat_req) / max(bat_req, 1e-9),
        })
    pd.DataFrame(margin_rows).to_csv(RESULT / "arc_margins.csv", index=False, encoding="utf-8-sig")

    # 3. Q4S-16 蒙特卡洛联合仿真
    n_mc = 100 if quick else 1000
    mc_samples = _build_monte_carlo(n_mc, SEED)
    mc_samples.to_csv(RESULT / "monte_carlo_samples.csv", index=False, encoding="utf-8-sig")
    sample_dicts = mc_samples.to_dict("records")
    mc_tasks = []
    for variant in ["economic_only", "with_threshold_shock"]:
        for sr in sample_dicts:
            mc_tasks.append((variant, sr, base.sids))
    logger.info("并行求解 Q4S-16 蒙特卡洛仿真 %d 个情景...", len(mc_tasks))
    mc_res = run_parallel(_run_mc_sample, mc_tasks, max_workers=workers, chunksize=16)
    mc_df = pd.DataFrame(mc_res)
    mc_df["fixed_rec_fail"] = (mc_df["fixed_recommended_invalid_units"] > 0) | (~mc_df["fixed_recommended_feasible"]) | (mc_df["fixed_recommended_covered"] < 0.95 * mc_df["rate_target"] - 1e-6)
    mc_df["reopt_fail"] = (~mc_df["reopt_feasible"]) | (mc_df["reopt_covered"] < 0.95 * mc_df["rate_target"] - 1e-6)
    mc_df["fixed_overrun"] = np.maximum(0.0, -mc_df["fixed_recommended_budget_slack"])
    mc_df.to_csv(RESULT / "monte_carlo_results.csv", index=False, encoding="utf-8-sig")

    # 最坏情景与失效率汇总
    worst_rows = []
    for var, sub in mc_df.groupby("variant"):
        worst_rows.append({
            "source": f"MC_{var}", "n_scenarios": int(len(sub)),
            "fixed_rec_fail_rate": float(sub["fixed_rec_fail"].mean()),
            "reopt_fail_rate": float(sub["reopt_fail"].mean()),
            "worst_fixed_covered": float(sub["fixed_recommended_covered"].min()),
            "worst_reopt_covered": float(sub["reopt_covered"].min()),
            "worst_fixed_overrun": float(sub["fixed_overrun"].max()),
            "max_service_budget_gap": float(sub["service_budget_gap"].max()),
            "p95_fixed_annual": float(sub["fixed_recommended_annual"].quantile(0.95)),
            "p95_reopt_annual": float(sub["reopt_annual"].quantile(0.95)),
            "mean_l1_change": float(sub["reopt_l1_vs_rec"].mean()),
            "corr_demand_price": float(mc_samples["demand_mean_mult"].corr(mc_samples["price_mult"])),
        })
    worst_rows.append({
        "source": "Joint_Cube_38", "n_scenarios": int(len(cube_df)),
        "fixed_rec_fail_rate": float(((~cube_df["fixed_recommended_feasible"]) | (cube_df["fixed_recommended_covered"] < 0.95 * cube_df["rate_target"] - 1e-6)).mean()),
        "reopt_fail_rate": float(((~cube_df["reopt_feasible"]) | (cube_df["reopt_covered"] < 0.95 * cube_df["rate_target"] - 1e-6)).mean()),
        "worst_fixed_covered": float(cube_df["fixed_recommended_covered"].min()),
        "worst_reopt_covered": float(cube_df["reopt_covered"].min()),
        "worst_fixed_overrun": float(np.maximum(0.0, -cube_df["fixed_recommended_budget_slack"]).max()),
        "max_service_budget_gap": float(cube_df["service_budget_gap"].max()),
        "p95_fixed_annual": float(cube_df["fixed_recommended_annual"].quantile(0.95)),
        "p95_reopt_annual": float(cube_df["reopt_annual"].quantile(0.95)),
        "mean_l1_change": float(cube_df["reopt_l1_vs_rec"].mean()),
        "corr_demand_price": np.nan,
    })
    pd.DataFrame(worst_rows).to_csv(RESULT / "worst_case_summary.csv", index=False, encoding="utf-8-sig")

    # 4. Q4-3 候选方案压力测试与稳健性对比（三方案 × 确定性 + 细网格 + 随机联合）
    det_sc = _robust_scenarios_det()
    grid_sc = _robust_scenarios_grid()
    n_ens = 60 if quick else 300
    ens_sc = _robust_scenarios_ensemble(n_ens, SEED)
    rob_tasks = (
        [("deterministic", s) for s in det_sc]
        + [("grid", s) for s in grid_sc]
        + [("ensemble", s) for s in ens_sc]
    )
    logger.info("并行求解 Q4-3 候选方案稳健性测试（%d 情景 × 3 方案 × 2 口径 = %d 评估）...", len(rob_tasks), len(rob_tasks) * 6)
    nested = run_parallel(_eval_robust_scenario, rob_tasks, max_workers=workers, chunksize=8)
    rob_all = pd.DataFrame([r for grp in nested for r in grp])

    rob_det = rob_all[rob_all["group"] == "deterministic"].copy()
    rob_grid = rob_all[rob_all["group"] == "grid"].copy()
    rob_ens = rob_all[rob_all["group"] == "ensemble"].copy()
    rob_det.to_csv(RESULT / "robustness_deterministic.csv", index=False, encoding="utf-8-sig")
    rob_grid.to_csv(RESULT / "robustness_grid.csv", index=False, encoding="utf-8-sig")
    rob_ens.to_csv(RESULT / "robustness_ensemble.csv", index=False, encoding="utf-8-sig")

    # 稳健性汇总对比表
    rob_sum = []
    for (grp, sch, mode), sub in rob_all.groupby(["group", "scheme", "mode"]):
        rob_sum.append({
            "情景组": grp, "方案": sch, "方案名称": sub["scheme_name"].iloc[0], "口径": mode,
            "情景数": int(len(sub)),
            "总体失效率": float(sub["overall_fail"].mean()),
            "覆盖底线失效率": float(sub["cov_fail"].mean()),
            "硬约束失效率": float(sub["hard_fail"].mean()),
            "最坏覆盖": float(sub["covered_tasks"].min()),
            "最坏底线缺口": float(sub["gap_vs_floor"].max()),
            "平均首年支出": float(sub["annual_cost"].mean()),
            "最坏超支": float(sub["over_budget"].max()),
            "结构未变比例": float(sub["structure_same"].mean()),
            "平均L1台数变化": float(np.nanmean(np.where(sub["l1_vs_nominal"] >= 0, sub["l1_vs_nominal"], np.nan))),
        })
    rob_sum_df = pd.DataFrame(rob_sum)
    rob_sum_df.to_csv(RESULT / "robustness_summary.csv", index=False, encoding="utf-8-sig")

    # 失效边界：每套方案在五个网格参数上的首次失效点
    fail_bounds = []
    for sch in ["low_cost", "recommended", "coverage_preferred"]:
        for pname in ["单价系数", "任务量系数", "产能系数", "补贴比例", "年度预算"]:
            sub = rob_grid[(rob_grid["scheme"] == sch) & (rob_grid["mode"] == "fixed") & (rob_grid["scan_param"] == pname)].sort_values("scan_val")
            fails = sub[sub["overall_fail"]]
            passes = sub[~sub["overall_fail"]]
            fail_bounds.append({
                "scheme": sch, "parameter": pname,
                "n_grid": int(len(sub)), "n_fail": int(len(fails)),
                "fail_vals_min": float(fails["scan_val"].min()) if len(fails) else np.nan,
                "fail_vals_max": float(fails["scan_val"].max()) if len(fails) else np.nan,
                "pass_vals_min": float(passes["scan_val"].min()) if len(passes) else np.nan,
                "pass_vals_max": float(passes["scan_val"].max()) if len(passes) else np.nan,
            })
    pd.DataFrame(fail_bounds).to_csv(RESULT / "failure_boundary.csv", index=False, encoding="utf-8-sig")

    # 解析临界预算/采购占比边界
    analytic = []
    for sch in ["low_cost", "recommended", "coverage_preferred"]:
        u = plans[sch]["units"]
        fx = evaluate_static_units(st_base, u, StaticScenario())
        analytic.append({
            "scheme": sch,
            "total_units": fx["total_units"],
            "nominal_covered": fx["covered_tasks"],
            "nominal_annual_cost": fx["annual_cost"],
            "nominal_net_purchase": fx["net_purchase"],
            "critical_budget_total": fx["annual_cost"],
            "critical_budget_proc_share_085": fx["net_purchase"] / 0.85,
            "binding_budget_threshold": max(fx["annual_cost"], fx["net_purchase"] / 0.85),
            "om_cap_used": fx["first_om"],
        })
    pd.DataFrame(analytic).to_csv(RESULT / "analytic_boundaries.csv", index=False, encoding="utf-8-sig")

    # 单点最优 vs 跨情景稳健识别
    sp_rows = []
    for sch in ["low_cost", "recommended", "coverage_preferred"]:
        sub_fx = rob_all[(rob_all["scheme"] == sch) & (rob_all["mode"] == "fixed")]
        sub_ro = rob_all[(rob_all["scheme"] == sch) & (rob_all["mode"] == "reopt")]
        sp_rows.append({
            "scheme": sch,
            "total_scenarios": int(len(sub_fx)),
            "fixed_fail_count": int(sub_fx["overall_fail"].sum()),
            "fixed_fail_rate": float(sub_fx["overall_fail"].mean()),
            "reopt_fail_count": int(sub_ro["overall_fail"].sum()),
            "reopt_fail_rate": float(sub_ro["overall_fail"].mean()),
            "reopt_structure_unchanged_rate": float(sub_ro["structure_same"].mean()),
            "worst_fixed_gap_vs_floor": float(sub_fx["gap_vs_floor"].max()),
            "worst_fixed_over_budget": float(sub_fx["over_budget"].max()),
            "mean_reopt_cost_premium": float(np.nanmean(sub_ro["annual_cost"].to_numpy() - sub_fx["annual_cost"].to_numpy())),
        })
    pd.DataFrame(sp_rows).to_csv(RESULT / "single_point_analysis.csv", index=False, encoding="utf-8-sig")

    _make_diagnostic_figures(scan_dfs["Q4S-02"], scan_dfs["Q4S-04"], scan_dfs["Q4S-05"], scan_dfs["Q4S-06"], mc_df, rob_grid)

    elapsed = time.perf_counter() - t0
    meta = {
        "module": "q4_stress_robustness",
        "experiments": ["Q4-1", "Q4-2", "Q4-3"],
        "data_file": str(CLEAN_DATA.relative_to(CODE_DIR.parents[1])),
        "data_sha256": hashlib.sha256(CLEAN_DATA.read_bytes()).hexdigest(),
        "seed": SEED,
        "quick": quick,
        "n_monte_carlo": n_mc,
        "n_robust_ensemble": n_ens,
        "elapsed_seconds": round(elapsed, 2),
        "python": platform.python_version(),
    }
    (RESULT / "run_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 摘要报告
    d_m15 = scan_dfs["Q4S-02"]
    p_up = d_m15[np.isclose(d_m15["value"], 1.15)].iloc[0]
    p_dn = d_m15[np.isclose(d_m15["value"], 0.85)].iloc[0]
    d_dem = scan_dfs["Q4S-04"]
    t_up = d_dem[np.isclose(d_dem["value"], 1.20)].iloc[0]
    t_dn = d_dem[np.isclose(d_dem["value"], 0.80)].iloc[0]
    lines = [
        "# 问题四 Q4-1 / Q4-2 / Q4-3 灵敏度与稳健性摘要",
        "",
        f"- 清洗版基准：186 合法弧、34 可部署站、可达上限 2417.0 单/日、满覆盖最低首年支出 {base_row['reopt_annual']:.3f} 万元（TCO6 {base_row['reopt_tco6']:.3f} 万元）。",
        "- Q4-1/2 的 reopt 是未治理满覆盖字典序对照；Q4-3 的 GOV-35 最终推荐重优化才沿用正式采购规则，二者不混称。",
        f"- 单价 ±15%：+15% 时最终推荐固定首年支出升至 {p_up['fixed_recommended_annual']:.2f} 万元（未治理满覆盖重优化 {p_up['reopt_annual']:.2f} 万元，覆盖 {p_up['reopt_covered']:.1f}）；-15% 时降至 {p_dn['fixed_recommended_annual']:.2f} 万元。",
        f"- 任务量 ±20%：+20% 时固定最终推荐覆盖 {t_up['fixed_recommended_covered']:.1f} 单/日（未治理满覆盖重优化 {t_up['reopt_covered']:.1f} 单/日，首年支出 {t_up['reopt_annual']:.2f} 万元）；-20% 时覆盖 {t_dn['fixed_recommended_covered']:.1f} 单/日。",
        "- 以下未通过率均指既定压力情景集合中违反覆盖底线或硬约束的情景占比，不是现实失效概率。",
        f"- 蒙特卡洛（N={n_mc}）：economic_only 固定最终推荐情景未通过率 {worst_rows[0]['fixed_rec_fail_rate']*100:.1f}%，未治理满覆盖重优化情景未通过率 {worst_rows[0]['reopt_fail_rate']*100:.1f}%；with_threshold_shock 固定情景未通过率 {worst_rows[1]['fixed_rec_fail_rate']*100:.1f}%。",
        "- 候选方案全情景稳健性（确定性+网格+随机；最终推荐方案的重优化继续满足 GOV-35）：",
    ]
    for r in sp_rows:
        lines.append(f"  - `{r['scheme']}`: 固定情景未通过率 {r['fixed_fail_rate']*100:.1f}%（{r['fixed_fail_count']}/{r['total_scenarios']}），重优化情景未通过率 {r['reopt_fail_rate']*100:.1f}%，结构保持率 {r['reopt_structure_unchanged_rate']*100:.1f}%。")
    lines.append(f"\n耗时：{elapsed:.2f}s")
    (RESULT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Q4-1/2/3 完成，总耗时 %.2fs", elapsed)
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()
    run_stress_and_robustness(quick=args.quick, workers=args.workers)


if __name__ == "__main__":
    main()
