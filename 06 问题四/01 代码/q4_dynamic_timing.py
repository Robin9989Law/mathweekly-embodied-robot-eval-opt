#!/usr/bin/env python3
"""问题四 Q4-4 / Q4-5 / Q4-6 / Q4-7 / Q4-8：动态基准、策略对照、时机等待价值、预测偏差与预算结转。

统一基于清洗版数据（186 条合法弧、34 可部署站、可达上限 2417 单/日）与问题三锚点
（single_cost_at_max_coverage: 37 台 / 34 站 / 2417.0 覆盖 / 3000.1456 万首年支出 / 3755.6089 万 TCO6）。

输出写入 ``06 问题四/02 结果/dynamic_timing/``。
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
from dataclasses import dataclass, replace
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
    CLEAN_DATA,
    DEFAULT_WORKERS,
    MAX_REACHABLE_COVERAGE,
    Q3_SOLUTIONS,
    RESULT_ROOT,
    TOTAL_DEMAND,
    DynamicConfig,
    DynamicInstance,
    DynamicModel,
    get_base_instance,
    load_q3_representative_plans,
    run_myopic,
    run_parallel,
    simulate,
    site_table,
    solve_dynamic_milp,
    stock_table,
    summary_row,
    verify_plan,
    year_table,
)

RESULT = RESULT_ROOT / "dynamic_timing"
FIGURES = RESULT / "figures"
LOGS = RESULT / "logs"

BASE_SUBSIDY = (0.30, 0.25, 0.15)
SEED_BASE = 20261127
SIGMA_ETA = 0.03

_W_BASE = None


def _get_base():
    global _W_BASE
    if _W_BASE is None:
        _W_BASE = get_base_instance()
    return _W_BASE


def _save(name: str, df: pd.DataFrame) -> None:
    df.to_csv(RESULT / name, index=False, encoding="utf-8-sig")


# --------------------------------------------------------------------------------------
# Q4-4 动态基准与状态校验
# --------------------------------------------------------------------------------------
def _units_to_purchase(dyn: DynamicInstance, units: np.ndarray, year_index: int = 0) -> np.ndarray:
    purchase = np.zeros((dyn.T, dyn.n_a), dtype=float)
    for k, (i, j) in enumerate(dyn.arcs):
        purchase[year_index, k] = float(units[i, j])
    return purchase


def _shares_ok(dyn: DynamicInstance, stock_units: np.ndarray, rho: float = 0.35) -> bool:
    total = float(stock_units.sum())
    if total <= 0:
        return True
    by_prod = np.bincount(dyn.arc_prod, weights=stock_units, minlength=dyn.n_p)
    by_mfr = np.bincount(dyn.static.manufacturer_index, weights=by_prod, minlength=len(dyn.static.manufacturer_levels))
    return bool(by_prod.max() <= rho * total + 1e-6 and by_mfr.max() <= rho * total + 1e-6)


def _add_2029_spares(dyn: DynamicInstance, purchase: np.ndarray, max_units: int = 6, net_cap: float = 600.0) -> np.ndarray:
    """在份额、站台和2029净采购上限内，按最低净价增购备机。"""
    out = purchase.copy()
    spent = 0.0
    added = 0
    year = 2
    while added < max_units and spent < net_cap - 1e-6:
        best = None
        stock = out.sum(axis=0)
        site_units = np.bincount(dyn.arc_site, weights=stock, minlength=dyn.n_s)
        for k, (i, j) in enumerate(dyn.arcs):
            if site_units[i] + 1 > dyn.U[i]:
                continue
            trial = stock.copy()
            trial[k] += 1
            if not _shares_ok(dyn, trial):
                continue
            price = float(dyn.net[year, j])
            if spent + price > net_cap + 1e-6:
                continue
            if best is None or price < best[0] - 1e-9 or (abs(price - best[0]) <= 1e-9 and k < best[1]):
                best = (price, k)
        if best is None:
            break
        out[year, best[1]] += 1
        spent += best[0]
        added += 1
    return out


def run_q4_4(logger: logging.Logger) -> dict[str, Any]:
    logger.info("=== Q4-4 动态基准与状态校验 ===")
    ins = _get_base()
    q3_plans = load_q3_representative_plans(ins)
    q3_anchor = q3_plans["recommended"]["summary"]

    # (1) 用正式推荐的2027采购矩阵对账，不再锚定旧的满覆盖37台方案
    cfg_recon = DynamicConfig(
        objective="cost", annual_quota=4000.0, demand_growth=0.0, labor_path="flat", purchase_years=(2027,),
    )
    dyn_recon = DynamicInstance(ins, cfg_recon)
    q3_units = q3_plans["recommended"]["units"]
    x_official = _units_to_purchase(dyn_recon, q3_units, 0)
    plan_recon = simulate(dyn_recon, x_official, cfg_recon)

    dyn_units = np.zeros_like(q3_units)
    for k, (i, j) in enumerate(dyn_recon.arcs):
        dyn_units[i, j] = int(round(plan_recon["X"][0, k]))

    recon_rows = []
    for i, sid in enumerate(ins.sids):
        for j, pid in enumerate(ins.pids):
            u_q3, u_dy = int(q3_units[i, j]), int(dyn_units[i, j])
            if u_q3 or u_dy:
                recon_rows.append({
                    "站点编号": sid, "产品编号": pid,
                    "问题三台数": u_q3, "动态模型2027台数": u_dy, "一致": u_q3 == u_dy,
                })
    recon_struct = pd.DataFrame(recon_rows)
    _save("q4_4_Q3对账_采购结构.csv", recon_struct)

    q3_checks = [
        ("总台数", float(q3_anchor["total_units"]), float(plan_recon["total_units"])),
        ("启用站点数", float(q3_anchor["active_sites"]), float(plan_recon["active_sites"])),
        ("覆盖任务量", float(q3_anchor["covered_tasks"]), float(plan_recon["covered_2027"])),
        ("首年支出", float(q3_anchor["annual_cost"]), float(plan_recon["spend"][0])),
        ("六年TCO(全周期净现值)", float(q3_anchor["tco6"]), float(plan_recon["npv_lifecycle"])),
        ("净采购支出", float(q3_anchor["net_purchase"]), float(plan_recon["net_purchase"][0])),
        ("购置补贴", float(q3_anchor["subsidy"]), float(plan_recon["subsidy"][0])),
        ("原价采购额", float(q3_anchor["gross_purchase"]), float(plan_recon["gross"][0])),
        ("充电桩支出", float(q3_anchor["charger_cost"]), float(plan_recon["charger_cost"][0])),
        ("站点改造支出", float(q3_anchor["station_cost"]), float(plan_recon["retrofit"][0])),
        ("首年运维+电费", float(q3_anchor["first_om"]), float(plan_recon["om"][0] + plan_recon["energy"][0])),
    ]
    q3_cmp = pd.DataFrame([
        {"指标": k, "问题三锚点": a, "动态模型": b, "绝对偏差": abs(a - b), "一致": abs(a - b) <= 1e-4}
        for k, a, b in q3_checks
    ])
    _save("q4_4_Q3对账_指标.csv", q3_cmp)

    # (2) 正式规则滚动：2027锁定问题三推荐，其后按人工上涨、需求增长、双班和35%份额增购
    cfg_net = DynamicConfig(
        objective="net", annual_quota=4000.0, demand_growth=0.08, labor_path="attachment4",
        enforce_dual_shift=True, concentration_limit=0.35, time_limit=120.0,
    )
    dyn_net = DynamicInstance(ins, cfg_net)
    x_locked = _units_to_purchase(dyn_net, q3_units, 0)
    x_inc, log_inc = solve_dynamic_milp(dyn_net, cfg_net, t0=1, X_committed=x_locked, use_dominance_pruning=False)
    if x_inc is None:
        raise RuntimeError(f"正式规则的2028—2029增购未解出：{log_inc}")
    x_service = x_locked + x_inc
    x_final = _add_2029_spares(dyn_net, x_service)
    plan_net = simulate(dyn_net, x_final, cfg_net)
    plan_oneshot = simulate(dyn_net, x_locked, cfg_net)
    plan_myopic, _ = run_myopic(dyn_net, cfg_net)

    cfg_tight = replace(cfg_net, annual_quota=1200.0, time_limit=180.0)
    dyn_tight = DynamicInstance(ins, cfg_tight)
    plan_tight, log_tight = DynamicModel(dyn_tight, cfg_tight, use_dominance_pruning=False).solve()
    if plan_tight is None:
        raise RuntimeError(f"1200万紧预算滚动未解出：{log_tight}")

    x_rep_inc, _ = solve_dynamic_milp(dyn_net, cfg_net, t0=1, X_committed=x_locked, use_dominance_pruning=False)
    repeat_ok = x_rep_inc is not None and bool(np.array_equal(x_rep_inc, x_inc))

    name_net = "正式滚动_双班35%_g8%_人工上涨"
    name_once = "对照_2027一次买齐正式方案"
    name_tight = "紧预算滚动_1200万_同一规则"
    year_df = pd.concat([
        year_table(dyn_net, plan_net).assign(方案=name_net),
        year_table(dyn_net, plan_oneshot).assign(方案=name_once),
        year_table(dyn_tight, plan_tight).assign(方案=name_tight),
    ], ignore_index=True)
    _save("q4_4_基准方案_逐年明细.csv", year_df)

    stock_df = pd.concat([
        stock_table(dyn_net, plan_net, "正式滚动"),
        stock_table(dyn_net, plan_oneshot, "对照一次买齐"),
        stock_table(dyn_tight, plan_tight, "紧预算滚动"),
    ], ignore_index=True)
    _save("q4_4_基准方案_存量台账.csv", stock_df)
    _save("q4_4_基准方案_站点年度覆盖.csv", site_table(dyn_net, plan_net, "正式滚动"))

    summ_df = pd.DataFrame([
        summary_row(dyn_net, plan_net, name_net),
        summary_row(dyn_net, plan_oneshot, name_once),
        summary_row(dyn_tight, plan_tight, name_tight),
    ])
    _save("q4_4_基准方案_摘要.csv", summ_df)
    _save("q4_4_基准口径.csv", pd.DataFrame([
        {"项目": "需求年增长率", "取值": 0.08},
        {"项目": "2028人工系数", "取值": 1.08},
        {"项目": "2029及以后人工系数", "取值": 1.17},
        {"项目": "双班", "取值": 1},
        {"项目": "份额上限", "取值": 0.35},
        {"项目": "2029备机净采购上限万元", "取值": 600},
        {"项目": "法定4000额度下正式方案过期合计", "取值": float(plan_net["lost_total"])},
        {"项目": "预备金口径", "取值": "未用于服务采购和备机的建议额度不作为方案失效，列为技术攻关与需求上修预备金"},
    ]))

    plan_cov = plan_oneshot
    chk_frames = []
    for lbl, d_, c_, p_ in [
        ("Q3对账(仅2027)", dyn_recon, cfg_recon, plan_recon),
        ("正式滚动", dyn_net, cfg_net, plan_net),
        ("对照一次买齐", dyn_net, cfg_net, plan_oneshot),
        ("分期紧预算1200", dyn_tight, cfg_tight, plan_tight),
        ("逐年独立静态", dyn_net, cfg_net, plan_myopic),
    ]:
        df_c = verify_plan(d_, p_, c_)
        df_c.insert(0, "方案", lbl)
        chk_frames.append(df_c)
    all_chk = pd.concat(chk_frames, ignore_index=True)
    _save("q4_4_状态校验.csv", all_chk)

    feas_sites = [i for i in range(len(ins.sids)) if ins.site_arcs[i]]
    feas_df = pd.DataFrame([
        {"指标": "合法采购弧", "值": len(ins.arcs)},
        {"指标": "可部署站点数", "值": len(feas_sites)},
        {"指标": "无可行产品站点数", "值": len(ins.sids) - len(feas_sites)},
        {"指标": "总需求(2027)", "值": TOTAL_DEMAND},
        {"指标": "最大可达覆盖(2027)", "值": MAX_REACHABLE_COVERAGE},
        {"指标": "最大可达覆盖率", "值": MAX_REACHABLE_COVERAGE / TOTAL_DEMAND},
        {"指标": "三年建议额度(4000/年)", "值": 12000.0},
        {"指标": "正式滚动窗口支出", "值": float(plan_net["spend"].sum())},
        {"指标": "一次买齐窗口支出", "值": float(plan_cov["spend"].sum())},
        {"指标": "正式滚动建议额度使用率", "值": float(plan_net["spend"].sum() / 12000.0)},
        {"指标": "正式滚动若按4000下达的到期额度", "值": float(plan_net["lost_total"])},
    ])
    _save("q4_4_可行域事实.csv", feas_df)

    return {
        "reconcile_ok": bool(q3_cmp["一致"].all() and recon_struct["一致"].all()),
        "repeat_identical": repeat_ok,
        "n_checks": int(len(all_chk)),
        "n_failed": int((~all_chk["通过"]).sum()),
        "anchor_first_spend": float(plan_recon["spend"][0]),
        "anchor_tco6": float(plan_recon["npv_lifecycle"]),
        "net_base_cov29": float(plan_net["covered_2029"]),
        "net_base_nb": float(plan_net["net_benefit"]),
        "cov_base_npv": float(plan_cov["npv_lifecycle"]),
        "tight1200_units": [int(plan_tight["X"][t].sum()) for t in range(3)],
    }


# --------------------------------------------------------------------------------------
# Q4-5 采购策略对照与近期(2027-2028)/远期(2029)分阶段采购方案
# --------------------------------------------------------------------------------------
def _phased_rows(dyn: DynamicInstance, plan: dict[str, Any], label: str, extra: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for pname, idx in [("近期2027-2028", [0, 1]), ("远期2029", [2])]:
        rows.append({
            "方案": label, **extra, "阶段": pname,
            "采购台数": int(sum(plan["X"][t].sum() for t in idx)),
            "净采购支出": float(sum(plan["net_purchase"][t] for t in idx)),
            "购置补贴": float(sum(plan["subsidy"][t] for t in idx)),
            "配套与改造": float(sum(plan["charger_cost"][t] + plan["retrofit"][t] for t in idx)),
            "运维电费": float(sum(plan["om"][t] + plan["energy"][t] for t in idx)),
            "阶段现金支出": float(sum(plan["spend"][t] for t in idx)),
            "阶段末存量": int(plan["site_units"][idx[-1]].sum()),
            "阶段末覆盖": float(plan["covered"][idx[-1]].sum()),
            "阶段末缺口": float(plan["gap"][idx[-1]].sum()),
            "阶段末覆盖率": float(plan["covered"][idx[-1]].sum() / dyn.D[idx[-1]].sum()),
            "阶段名义额度": float(sum(plan["quota"][t] for t in idx)),
            "阶段过期额度": float(sum(plan["lost"][t] for t in idx)),
            "折现支出": float(sum(plan["df"][t] * plan["spend"][t] for t in idx)),
        })
    return rows


def run_q4_5(logger: logging.Logger) -> dict[str, Any]:
    logger.info("=== Q4-5 采购策略对照与分阶段方案 ===")
    ins = _get_base()
    growths = [0.0, 0.05, 0.10]
    quotas = [4000.0, 1200.0]
    strategies = [
        ("一次性采购", "oneshot"),
        ("逐年独立静态", "myopic"),
        ("滚动优化_净效益", "rolling_net"),
        ("滚动优化_纯成本", "rolling_cost"),
    ]

    summary_rows, year_rows, phase_rows, stock_frames, check_frames = [], [], [], [], []
    plans: dict[tuple, tuple] = {}

    for quota in quotas:
        for g in growths:
            target = MAX_REACHABLE_COVERAGE * ((1.0 + g) ** 2)
            for sname, skey in strategies:
                cfg = DynamicConfig(
                    objective="cost" if skey == "rolling_cost" else "net",
                    annual_quota=quota,
                    demand_growth=g,
                    service_target=target,
                    purchase_years=(2027,) if skey == "oneshot" else None,
                )
                dyn = DynamicInstance(ins, cfg)
                lbl = f"{sname}|Q={int(quota)}|g={g:.2f}"
                if skey == "myopic":
                    plan, _ = run_myopic(dyn, cfg)
                    feasible = plan is not None and plan["covered_2029"] >= target - 1e-4
                else:
                    plan, log = DynamicModel(dyn, cfg).solve()
                    feasible = plan is not None
                plans[(quota, g, skey)] = (dyn, plan, feasible)

                if plan is None:
                    summary_rows.append({
                        "方案": lbl, "年度额度": quota, "需求增长": g, "策略": sname,
                        "2029服务要求": target, "可行": False,
                    })
                    continue

                summary_rows.append(summary_row(dyn, plan, lbl, {
                    "年度额度": quota, "需求增长": g, "策略": sname,
                    "2029服务要求": target, "可行": feasible,
                    "首年覆盖": plan["covered_2027"],
                    "最差年覆盖率": float(min(plan["covered"][t].sum() / dyn.D[t].sum() for t in range(dyn.T))),
                }))
                yt = year_table(dyn, plan)
                for t in range(dyn.T):
                    year_rows.append({"方案": lbl, "年度额度": quota, "需求增长": g, "策略": sname, **yt.iloc[t].to_dict()})
                phase_rows.extend(_phased_rows(dyn, plan, lbl, {"年度额度": quota, "需求增长": g, "策略": sname}))
                stock_frames.append(stock_table(dyn, plan, lbl))
                chk = verify_plan(dyn, plan, cfg)
                chk.insert(0, "方案", lbl)
                check_frames.append(chk)

    _save("q4_5_策略对照.csv", pd.DataFrame(summary_rows))
    _save("q4_5_策略逐年明细.csv", pd.DataFrame(year_rows))
    _save("q4_5_分阶段方案.csv", pd.DataFrame(phase_rows))
    _save("q4_5_策略存量台账.csv", pd.concat(stock_frames, ignore_index=True))
    _save("q4_5_策略状态校验.csv", pd.concat(check_frames, ignore_index=True))

    # 滚动价值分解
    decomp = []
    for quota in quotas:
        for g in growths:
            _, p_r, ok_r = plans[(quota, g, "rolling_net")]
            if not ok_r or p_r is None:
                continue
            for rkey, rname in [("oneshot", "一次性采购"), ("myopic", "逐年独立静态"), ("rolling_cost", "滚动优化_纯成本")]:
                _, p_o, ok_o = plans[(quota, g, rkey)]
                if p_o is None:
                    decomp.append({"年度额度": quota, "需求增长": g, "对照基准": rname, "对照可行": False})
                    continue
                decomp.append({
                    "年度额度": quota, "需求增长": g, "对照基准": rname, "对照可行": ok_o,
                    "滚动净现值": p_r["npv_lifecycle"], "对照净现值": p_o["npv_lifecycle"],
                    "净现值差(滚动-对照)": p_r["npv_lifecycle"] - p_o["npv_lifecycle"],
                    "滚动覆盖任务年": p_r["coverage_years"], "对照覆盖任务年": p_o["coverage_years"],
                    "覆盖任务年差": p_r["coverage_years"] - p_o["coverage_years"],
                    "滚动效益现值": p_r["benefit_pv"], "对照效益现值": p_o["benefit_pv"],
                    "效益现值差": p_r["benefit_pv"] - p_o["benefit_pv"],
                    "滚动净效益": p_r["net_benefit"], "对照净效益": p_o["net_benefit"],
                    "净效益差": p_r["net_benefit"] - p_o["net_benefit"],
                    "滚动2027覆盖": p_r["covered_2027"], "对照2027覆盖": p_o["covered_2027"],
                })
    _save("q4_5_滚动价值分解.csv", pd.DataFrame(decomp))

    # 覆盖时机前沿（纯成本口径，lambda 扫描）
    frontier = []
    prev = None
    for lam in [0.0, 0.25, 0.50, 0.75, 0.90, 1.00]:
        cfg = DynamicConfig(objective="cost", service_target=MAX_REACHABLE_COVERAGE, coverage_floor_2027=lam * MAX_REACHABLE_COVERAGE)
        dyn = DynamicInstance(ins, cfg)
        plan, _ = DynamicModel(dyn, cfg).solve()
        row = {
            "首年覆盖下限比例": lam,
            "首年覆盖下限": lam * MAX_REACHABLE_COVERAGE,
            "2027覆盖": plan["covered_2027"],
            "2029覆盖": plan["covered_2029"],
            "采购台数": plan["total_units"],
            "2027采购": int(plan["X"][0].sum()),
            "2028采购": int(plan["X"][1].sum()),
            "2029采购": int(plan["X"][2].sum()),
            "全周期净现值": plan["npv_lifecycle"],
            "覆盖任务年": plan["coverage_years"],
            "人力替代效益现值": plan["benefit_pv"],
            "净效益": plan["net_benefit"],
        }
        if prev is not None:
            d_npv = row["全周期净现值"] - prev["全周期净现值"]
            d_cy = row["覆盖任务年"] - prev["覆盖任务年"]
            row["边际成本增量"] = d_npv
            row["边际任务年增量"] = d_cy
            row["边际切换价值(万元/任务年)"] = d_npv / d_cy if abs(d_cy) > 1e-9 else np.nan
        frontier.append(row)
        prev = row
    fr_df = pd.DataFrame(frontier)
    _save("q4_5_覆盖时机前沿.csv", fr_df)

    # 策略 × 额度交叉
    cross_rows = []
    for q in [800, 1200, 1600, 2000, 3000, 4000]:
        for sname, skey in [("一次性采购", "oneshot"), ("逐年独立静态", "myopic"), ("滚动优化_净效益", "rolling_net")]:
            cfg = DynamicConfig(objective="net", annual_quota=float(q), service_target=MAX_REACHABLE_COVERAGE,
                                purchase_years=(2027,) if skey == "oneshot" else None)
            dyn = DynamicInstance(ins, cfg)
            if skey == "myopic":
                plan, _ = run_myopic(dyn, cfg)
                ok = plan["covered_2029"] >= MAX_REACHABLE_COVERAGE - 1e-4
            else:
                plan, log = DynamicModel(dyn, cfg).solve()
                ok = plan is not None and plan["covered_2029"] >= MAX_REACHABLE_COVERAGE - 1e-4
            if plan is None:
                cross_rows.append({"年度额度": q, "策略": sname, "达到2417期末覆盖": False, "求解状态": log["status"]})
            else:
                cross_rows.append({
                    "年度额度": q, "策略": sname, "达到2417期末覆盖": bool(ok),
                    "采购台数": plan["total_units"],
                    "2027采购": int(plan["X"][0].sum()), "2028采购": int(plan["X"][1].sum()), "2029采购": int(plan["X"][2].sum()),
                    "2027覆盖": plan["covered_2027"], "2029覆盖": plan["covered_2029"],
                    "窗口现金支出": plan["spend_total"], "全周期净现值": plan["npv_lifecycle"],
                    "净效益": plan["net_benefit"], "过期额度": plan["lost_total"],
                })
    _save("q4_5_策略额度交叉.csv", pd.DataFrame(cross_rows))
    return {"n_strategy_rows": len(summary_rows), "frontier_rows": len(fr_df)}


# --------------------------------------------------------------------------------------
# Q4-6 采购时机与等待价值（并行网格 + 全 34 站切换曲线）
# --------------------------------------------------------------------------------------
def _tech_coef(theta: float) -> tuple[float, float, float]:
    c1 = max(0.05, 1.0 - 0.12 * theta)
    c2 = max(0.05, c1 * (1.0 - 0.090909 * theta))
    return (1.0, c1, c2)


def _sub_rates(phi: float) -> tuple[float, float, float]:
    return tuple(max(0.0, 0.30 - phi * (0.30 - b)) for b in BASE_SUBSIDY)  # type: ignore


def _solve_q46_grid_item(task: tuple[float, float, float, str]) -> dict[str, Any]:
    theta, phi, g, strat = task
    ins = _get_base()
    target = MAX_REACHABLE_COVERAGE * ((1.0 + g) ** 2)
    tech = _tech_coef(theta)
    subs = _sub_rates(phi)
    pyears = (2027,) if strat == "front2027" else ((2029,) if strat == "wait2029" else None)
    obj = "cost" if strat in ("front2027", "wait2029", "rolling_cost") else "net"
    cfg = DynamicConfig(
        objective=obj, annual_quota=4000.0, tech_coef=tech, subsidy_rates=subs,
        demand_growth=g, service_target=target, purchase_years=pyears,
    )
    dyn = DynamicInstance(ins, cfg)
    plan, log = DynamicModel(dyn, cfg).solve()
    if plan is None:
        return {"theta": theta, "phi": phi, "g": g, "strategy": strat, "可行": False, "status": log["status"]}
    return {
        "theta": theta, "phi": phi, "g": g, "strategy": strat, "可行": True, "status": log["status"],
        "总采购台数": plan["total_units"],
        "2027采购": int(plan["X"][0].sum()), "2028采购": int(plan["X"][1].sum()), "2029采购": int(plan["X"][2].sum()),
        "2027覆盖": plan["covered_2027"], "2029覆盖": plan["covered_2029"],
        "窗口现金支出": plan["spend_total"], "全周期净现值": plan["npv_lifecycle"],
        "覆盖任务年": plan["coverage_years"], "折现任务年": plan["cov_eval"], "人力替代效益现值": plan["benefit_pv"],
        "净效益": plan["net_benefit"], "残值现值": plan["salvage_pv"],
        "net_purchase": plan["net_purchase"].tolist(),
        "om_energy": (plan["om"] + plan["energy"]).tolist(),
        "support": (plan["charger_cost"] + plan["retrofit"]).tolist(),
        "cohort_pv": plan["cohort_pv"],
        "df": plan["df"].tolist(),
        "X": plan["X"],
        "spend": plan["spend"].tolist(),
        "covered_by_year": [float(plan["covered"][t].sum()) for t in range(dyn.T)],
    }


def _solve_q46_site_item(task: tuple[float, int, float, dict[str, Any]]) -> dict[str, Any]:
    g, site_idx, r, front_ref = task
    ins = _get_base()
    deploy_sites = [i for i in range(len(ins.sids)) if ins.site_arcs[i]]
    lock = {j: (0,) for j in deploy_sites}
    lock[site_idx] = (2,)
    cfg = DynamicConfig(
        objective="cost", annual_quota=4000.0,
        tech_coef=(1.0, (1.0 + r) / 2.0, float(r)),
        subsidy_rates=BASE_SUBSIDY, demand_growth=g,
        service_target=MAX_REACHABLE_COVERAGE * ((1.0 + g) ** 2),
    )
    dyn = DynamicInstance(ins, cfg)
    plan, _ = DynamicModel(dyn, cfg, year_lock=lock).solve()
    dC = float(front_ref["npv"] - plan["npv_lifecycle"]) if plan else np.nan
    dCY = float(front_ref["cov_eval"] - plan["cov_eval"]) if plan else np.nan
    m = dC / dCY if (plan and abs(dCY) > 1e-9) else np.nan
    w = float(ins.sites["现有人工成本(万元/年)"].iloc[site_idx] / ins.D[site_idx])
    return {
        "g": g, "站点": ins.sids[site_idx], "任务量": float(ins.D[site_idx]),
        "单位任务价值": w, "price_ratio_2029": r,
        "边际切换价值": m, "m_over_w": m / w if w else np.nan,
    }


def run_q4_6(quick: bool = False, workers: int = DEFAULT_WORKERS, logger: logging.Logger | None = None) -> dict[str, Any]:
    if logger:
        logger.info("=== Q4-6 采购时机与等待价值 ===")
    ins = _get_base()
    theta_grid = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5] if quick else [round(0.25 * k, 2) for k in range(11)]
    phi_grid = [0.0, 1.0, 2.0] if quick else [0.0, 0.5, 1.0, 1.5, 2.0]
    g_grid = [0.0, 0.05, 0.10] if quick else [0.0, 0.03, 0.05, 0.10, 0.15]
    strats = ["front2027", "wait2029", "rolling_net", "rolling_cost"]

    tasks = [(th, ph, g, s) for th in theta_grid for ph in phi_grid for g in g_grid for s in strats]
    res_list = run_parallel(_solve_q46_grid_item, tasks, max_workers=workers, chunksize=16)
    drop_cols = ("net_purchase", "om_energy", "support", "cohort_pv", "df", "X", "spend", "covered_by_year")
    grid_df = pd.DataFrame([{k: v for k, v in r.items() if k not in drop_cols} for r in res_list])
    _save("q4_6_路径网格_汇总.csv", grid_df)

    # 等待价值分解 + 五项精确机制分解
    by_key = {(r["theta"], r["phi"], r["g"], r["strategy"]): r for r in res_list if r["可行"]}
    dec_rows, mech_rows = [], []
    for th in theta_grid:
        for ph in phi_grid:
            for g in g_grid:
                pf = by_key.get((th, ph, g, "front2027"))
                pw = by_key.get((th, ph, g, "wait2029"))
                if not pf or not pw:
                    continue
                for pair, skey in [("front_vs_wait", "wait2029"), ("front_vs_cost", "rolling_cost"), ("front_vs_rolling", "rolling_net")]:
                    po = by_key.get((th, ph, g, skey))
                    if not po:
                        continue
                    dC = pf["全周期净现值"] - po["全周期净现值"]
                    dB = pf["人力替代效益现值"] - po["人力替代效益现值"]
                    dCY = pf["折现任务年"] - po["折现任务年"]
                    dec_rows.append({
                        "theta": th, "phi": ph, "g": g, "pair": pair,
                        "C_front": pf["全周期净现值"], "C_other": po["全周期净现值"],
                        "dC_等待降价收益": dC,
                        "B_front": pf["人力替代效益现值"], "B_other": po["人力替代效益现值"],
                        "dB_提前覆盖收益": dB,
                        "净等待价值": dC - dB,
                        "NB_front": pf["净效益"], "NB_other": po["净效益"],
                        "dCY": dCY,
                        "v_star_平均": dC / dCY if abs(dCY) > 1e-9 else np.nan,
                        "提前更优": pf["净效益"] > po["净效益"],
                    })
                # 5 项精确机制分解：C_front - C_wait = 购置折现差 + 运维电费现值差 + 配套时点差 - 残值现值差
                df = np.asarray(pf["df"], dtype=float)
                pur_f = float(np.dot(df, pf["net_purchase"]))
                pur_w = float(np.dot(df, pw["net_purchase"]))
                sup_f = float(np.dot(df, pf["support"]))
                sup_w = float(np.dot(df, pw["support"]))
                sal_f, sal_w = float(pf["残值现值"]), float(pw["残值现值"])
                om_pv_f = float(pf["cohort_pv"] - pur_f + sal_f)
                om_pv_w = float(pw["cohort_pv"] - pur_w + sal_w)
                total_dc = float(pf["全周期净现值"] - pw["全周期净现值"])
                # 若同结构延迟至 2029 的纯价格/折现效应（近似拆分价格 vs 结构）
                tech2, sub2 = _tech_coef(th)[2], _sub_rates(ph)[2]
                cfg_f0 = DynamicConfig(objective="cost", annual_quota=4000.0, tech_coef=_tech_coef(th), subsidy_rates=_sub_rates(ph), demand_growth=g)
                dyn_f0 = DynamicInstance(ins, cfg_f0)
                X_f = np.asarray(pf["X"], dtype=float)
                pur_same_struct_w = float(sum(X_f[0, k] * dyn_f0.net[2, ins.arcs[k][1]] * df[2] for k in range(len(ins.arcs)) if X_f[0, k]))
                price_timing_eff = pur_f - pur_same_struct_w
                struct_eff = pur_same_struct_w - pur_w
                om_eff = om_pv_f - om_pv_w
                sup_eff = sup_f - sup_w
                sal_eff = -(sal_f - sal_w)
                mech_rows.append({
                    "theta": th, "phi": ph, "g": g,
                    "总等待降价收益dC": total_dc,
                    "采购价格与折现效应": price_timing_eff,
                    "采购结构替换效应": struct_eff,
                    "运维与电费时点效应": om_eff,
                    "配套与改造时点效应": sup_eff,
                    "残值现值时点效应": sal_eff,
                    "分解残差": total_dc - (price_timing_eff + struct_eff + om_eff + sup_eff + sal_eff),
                })
    dec_df = pd.DataFrame(dec_rows)
    _save("q4_6_等待价值分解.csv", dec_df)
    _save("q4_6_机制分解.csv", pd.DataFrame(mech_rows))
    _save("q4_6_切换点曲线.csv", dec_df[dec_df["pair"] == "front_vs_wait"].copy())

    # 代表情景逐年对照
    rep_rows = []
    for lbl, th, ph, g in [("基准", 1.0, 1.0, 0.0), ("快降价高增长", 2.0, 1.0, 0.10), ("无补贴零降价", 0.0, 2.0, 0.05)]:
        th_use = min(theta_grid, key=lambda x: abs(x - th))
        ph_use = min(phi_grid, key=lambda x: abs(x - ph))
        g_use = min(g_grid, key=lambda x: abs(x - g))
        for skey in strats:
            r = by_key.get((th_use, ph_use, g_use, skey))
            if not r:
                continue
            for t, yr in enumerate([2027, 2028, 2029]):
                rep_rows.append({
                    "代表情景": lbl, "theta": th_use, "phi": ph_use, "g": g_use,
                    "策略": skey, "年份": yr,
                    "当年采购": int(np.asarray(r["X"])[t].sum()),
                    "当年净采购": r["net_purchase"][t],
                    "当年现金支出": r["spend"][t],
                    "有效覆盖": r["covered_by_year"][t],
                })
    _save("q4_6_代表情景_逐年对照.csv", pd.DataFrame(rep_rows))

    # 站点级切换曲线（全部 34 个可部署站）
    deploy_sites = [i for i in range(len(ins.sids)) if ins.site_arcs[i]]
    r_grid = [1.0, 0.8, 0.5, 0.2, 0.0] if quick else [round(1.0 - 0.1 * k, 2) for k in range(11)]
    site_tasks = []
    for g in [0.0, 0.05, 0.10]:
        lock_front = {j: (0,) for j in deploy_sites}
        cfg_f = DynamicConfig(objective="cost", annual_quota=4000.0, demand_growth=g,
                              service_target=MAX_REACHABLE_COVERAGE * ((1.0 + g) ** 2))
        plan_f, _ = DynamicModel(DynamicInstance(ins, cfg_f), cfg_f, year_lock=lock_front).solve()
        f_ref = {"npv": plan_f["npv_lifecycle"], "cy": plan_f["coverage_years"], "cov_eval": plan_f["cov_eval"]}
        for i in deploy_sites:
            for r in r_grid:
                site_tasks.append((g, i, r, f_ref))
    site_rows = run_parallel(_solve_q46_site_item, site_tasks, max_workers=workers, chunksize=16)
    site_df = pd.DataFrame(site_rows)
    _save("q4_6_站点时机切换.csv", site_df)

    sw_sum = []
    for (g, sid), sub in site_df.groupby(["g", "站点"]):
        m08 = float(sub.loc[np.isclose(sub["price_ratio_2029"], 0.8), "边际切换价值"].iloc[0])
        m00 = float(sub.loc[np.isclose(sub["price_ratio_2029"], 0.0), "边际切换价值"].iloc[0])
        w = float(sub["单位任务价值"].iloc[0])
        sw_sum.append({
            "g": g, "站点": sid, "任务量": float(sub["任务量"].iloc[0]), "单位任务价值": w,
            "m_at_0.8": m08, "m_at_0.0": m00, "r=0.8即划算提前": m08 < w, "免费仍划算提前": m00 < w,
        })
    _save("q4_6_站点时机切换_汇总.csv", pd.DataFrame(sw_sum))

    base_dec = dec_df[(np.isclose(dec_df["theta"], 1.0)) & (np.isclose(dec_df["phi"], 1.0)) & (np.isclose(dec_df["g"], 0.0)) & (dec_df["pair"] == "front_vs_wait")].iloc[0]
    return {
        "n_grid_rows": len(grid_df),
        "base_wait_cost_save": float(base_dec["dC_等待降价收益"]),
        "base_early_cov_gain": float(base_dec["dB_提前覆盖收益"]),
        "base_net_wait_value": float(base_dec["净等待价值"]),
        "base_v_star": float(base_dec["v_star_平均"]),
    }


# --------------------------------------------------------------------------------------
# Q4-7 预测误差与滚动重优化（无未来信息，公共随机数，多核并行）
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ForecastPolicy:
    kind: str  # "fixed" | "periodic" | "trigger" | "oracle"
    reopt_years: tuple[int, ...] = ()
    gap_share: float | None = None
    budget_share: float | None = None
    price_share: float | None = None
    reopt_cost: float = 0.0
    label: str = ""


def _apply_demand(dyn: DynamicInstance, D_mat: np.ndarray) -> DynamicInstance:
    """用给定 E×n_s 需求矩阵替换 dyn.D / w / w_raw / arc_ub。"""
    import copy
    d2 = copy.copy(dyn)
    d2.D = np.asarray(D_mat, dtype=float)
    d2.w_raw = d2.L[None, :] / d2.D
    d2.w = d2.w_raw.copy()
    dmax = d2.D.max(axis=0)
    d2.arc_ub = np.array([min(int(d2.U[i]), max(0, int(math.ceil(dmax[i] / d2.q[j])))) for i, j in d2.arcs], dtype=int)
    return d2


def _eval_q47_path(task: dict[str, Any]) -> list[dict[str, Any]]:
    """并行单元：在单条随机需求实现路径上跑一组可比策略（共用同一随机数实现）。"""
    ins = _get_base()
    D_true = np.asarray(task["D_true"], dtype=float)
    g_hats = task["g_hats"]
    realized_tech = tuple(task["realized_tech"])
    announced_tech = tuple(task["announced_tech"])
    quota = float(task["quota"])
    policies: list[ForecastPolicy] = task["policies"]

    rel_g = 1e-4 if quota < 3000.0 else 1e-5
    t_lim = 15.0 if quota < 3000.0 else 30.0
    cfg_eval = DynamicConfig(objective="net", annual_quota=quota, tech_coef=realized_tech, mip_rel_gap=rel_g, mip_abs_gap=1e-2, time_limit=t_lim)
    dyn_eval = _apply_demand(DynamicInstance(ins, cfg_eval), D_true)
    deploy_mask = np.array([bool(ins.site_arcs[i]) for i in range(len(ins.sids))])
    target_true = float(D_true[2, deploy_mask].sum())

    # Oracle 完美信息（统一无强制负边际约束的可行域上界，保证 regret >= 0）
    oracle_plan = None
    if any(p.kind == "oracle" for p in policies):
        X_or, _ = solve_dynamic_milp(dyn_eval, cfg_eval, t0=0, objective="net")
        oracle_plan = simulate(dyn_eval, X_or, cfg_eval)

    # 2027 初始计划（由 t=0 观测和 g_hats[0] 决定，非 oracle 策略全部共享相同可行域）
    D_hat0 = np.zeros((6, len(ins.sids)))
    D_hat0[0] = D_true[0]
    for e in range(1, 6):
        D_hat0[e] = D_true[0] * ((1.0 + g_hats[0]) ** e)
    cfg_dec0 = DynamicConfig(objective="net", annual_quota=quota, tech_coef=announced_tech, mip_rel_gap=rel_g, mip_abs_gap=1e-2, time_limit=t_lim)
    dyn_dec0 = _apply_demand(DynamicInstance(ins, cfg_dec0), D_hat0)
    X_plan0, _ = solve_dynamic_milp(dyn_dec0, cfg_dec0, t0=0, objective="net")

    out_rows = []
    for pol in policies:
        if pol.kind == "oracle":
            pl = oracle_plan
            nb_net = pl["net_benefit"]
            out_rows.append({
                "path_id": task["path_id"], "policy": pol.label, "quota": quota,
                "b": task["b"], "sigma_g": task["sigma_g"], "g_true": task["g_true"],
                "reopt_cost": 0.0, "n_reopt": 0,
                "covered_2029": pl["covered_2029"], "target_true": target_true,
                "gap_vs_target": max(0.0, target_true - pl["covered_2029"]),
                "npv_lifecycle": pl["npv_lifecycle"], "benefit_pv": pl["benefit_pv"],
                "net_benefit": nb_net, "regret": 0.0,
            })
            continue

        if pol.kind == "fixed":
            pl = simulate(dyn_eval, X_plan0, cfg_eval)
            n_reopt = 0
        else:
            X_cur = X_plan0.copy()
            X_comm = np.zeros_like(X_plan0)
            X_comm[0] = X_cur[0]
            n_reopt = 0
            for t in (1, 2):
                # 截至 t 年的已实现预算状态
                cfg_part = replace(cfg_eval, tech_coef=realized_tech)
                dyn_part = _apply_demand(DynamicInstance(ins, cfg_part), D_true)
                led_so_far = simulate(dyn_part, X_comm, cfg_part)
                carry_in = float(led_so_far["carry_out"][t - 1])

                # 构造 t 年无未来信息的预测路径
                D_hat_t = np.zeros((6, len(ins.sids)))
                for e in range(6):
                    if e <= t:
                        D_hat_t[e] = D_true[e]
                    else:
                        D_hat_t[e] = D_true[t] * ((1.0 + g_hats[t]) ** (e - t))

                do_reopt = False
                if pol.kind == "periodic":
                    do_reopt = t in pol.reopt_years
                elif pol.kind == "trigger":
                    if pol.gap_share is not None:
                        proj_cap = np.bincount(dyn_eval.arc_site, weights=X_cur.sum(axis=0) * dyn_eval.q[dyn_eval.arc_prod], minlength=len(ins.sids))
                        proj_cov = float(np.minimum(D_hat_t[2], proj_cap).sum())
                        tgt_t = float(D_hat_t[2, deploy_mask].sum())
                        do_reopt = abs(proj_cov - tgt_t) / max(tgt_t, 1e-9) > pol.gap_share
                    elif pol.budget_share is not None:
                        avail_t = cfg_eval.quota_of(t) + carry_in
                        led_planned = simulate(dyn_part, X_cur, cfg_part)
                        planned_spend = float(led_planned["spend"][t])
                        slack_ratio = (avail_t - planned_spend) / max(avail_t, 1e-9)
                        do_reopt = slack_ratio > pol.budget_share
                    elif pol.price_share is not None:
                        p_dev = abs(realized_tech[t] - announced_tech[t]) / max(announced_tech[t], 1e-9)
                        do_reopt = p_dev > pol.price_share

                if do_reopt:
                    n_reopt += 1
                    tech_known = tuple(realized_tech[k] if k <= t else announced_tech[k] for k in range(3))
                    cfg_t = DynamicConfig(objective="net", annual_quota=quota, tech_coef=tech_known, mip_rel_gap=rel_g, mip_abs_gap=1e-2, time_limit=t_lim)
                    dyn_t = _apply_demand(DynamicInstance(ins, cfg_t), D_hat_t)
                    X_new, _ = solve_dynamic_milp(dyn_t, cfg_t, t0=t, X_committed=X_comm, carry_in=carry_in, D_hat=D_hat_t, w_hat=dyn_t.w, service_target=None, objective="net")
                    if X_new is not None:
                        X_cur[t:] = X_new[t:]
                X_comm[t] = X_cur[t]
            pl = simulate(dyn_eval, X_comm, cfg_eval)

        nb_after_cost = pl["net_benefit"] - pol.reopt_cost * n_reopt
        regret = (oracle_plan["net_benefit"] - nb_after_cost) if oracle_plan is not None else np.nan
        out_rows.append({
            "path_id": task["path_id"], "policy": pol.label, "quota": quota,
            "b": task["b"], "sigma_g": task["sigma_g"], "g_true": task["g_true"],
            "reopt_cost": pol.reopt_cost, "n_reopt": n_reopt,
            "covered_2029": pl["covered_2029"], "target_true": target_true,
            "gap_vs_target": max(0.0, target_true - pl["covered_2029"]),
            "npv_lifecycle": pl["npv_lifecycle"], "benefit_pv": pl["benefit_pv"],
            "net_benefit": nb_after_cost, "regret": regret,
        })
    return out_rows


def _generate_q47_tasks(
    b: float, sigma_g: float, g_true: float, n_paths: int, seed: int,
    policies: list[ForecastPolicy], quota: float = 4000.0, price_surprise: float = 0.0,
) -> list[dict[str, Any]]:
    ins = _get_base()
    rng = np.random.default_rng(seed)
    D0 = ins.D
    announced = (1.0, 0.88, 0.80)
    realized = (1.0, 0.88 * (1.0 + price_surprise), 0.80 * (1.0 + price_surprise))
    tasks = []
    for pid in range(n_paths):
        etas = rng.normal(size=6)
        D_true = np.zeros((6, len(ins.sids)))
        D_true[0] = D0
        for e in range(1, 6):
            D_true[e] = D_true[e - 1] * (1.0 + g_true) * math.exp(SIGMA_ETA * etas[e])
        z_g = rng.normal(size=3)
        g_hats = [max(-0.2, g_true + b + sigma_g * float(z_g[t])) for t in range(3)]
        tasks.append({
            "path_id": pid, "D_true": D_true, "g_hats": g_hats,
            "announced_tech": announced, "realized_tech": realized,
            "quota": quota, "policies": policies, "b": b, "sigma_g": sigma_g, "g_true": g_true,
        })
    return tasks


def _agg_q47(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return df.groupby(keys, as_index=False).agg(
        样本数=("path_id", "count"),
        平均净效益=("net_benefit", "mean"),
        净效益标准差=("net_benefit", "std"),
        平均后悔值=("regret", "mean"),
        P95后悔值=("regret", lambda s: float(s.quantile(0.95)) if s.notna().any() else np.nan),
        平均期末缺口=("gap_vs_target", "mean"),
        最大期末缺口=("gap_vs_target", "max"),
        平均重优化次数=("n_reopt", "mean"),
        触发率=("n_reopt", lambda s: float((s > 0).mean())),
    )


def run_q4_7(quick: bool = False, workers: int = DEFAULT_WORKERS, logger: logging.Logger | None = None) -> dict[str, Any]:
    if logger:
        logger.info("=== Q4-7 预测误差与滚动重优化 ===")
    n_main = 10 if quick else 50
    n_freq = 15 if quick else 100
    n_trig = 12 if quick else 50

    pol_fixed = ForecastPolicy("fixed", label="不调整")
    pol_annual = ForecastPolicy("periodic", (1, 2), reopt_cost=2.0, label="每年再优化")
    pol_2028 = ForecastPolicy("periodic", (1,), reopt_cost=2.0, label="仅2028再优化")
    pol_oracle = ForecastPolicy("oracle", label="完美信息")

    # E1 预测误差网格
    e1_tasks = []
    for b in [-0.05, -0.03, 0.0, 0.03, 0.05]:
        for sg in [0.0, 0.02, 0.05, 0.08, 0.12]:
            e1_tasks.extend(_generate_q47_tasks(b, sg, 0.05, n_main, SEED_BASE + 100000,
                                                [pol_fixed, pol_annual, ForecastPolicy("trigger", gap_share=0.05, reopt_cost=2.0, label="缺口触发5%"), pol_oracle]))
    e1_df = pd.DataFrame([r for grp in run_parallel(_eval_q47_path, e1_tasks, max_workers=workers, chunksize=8) for r in grp])
    _save("q4_7_逐路径明细.csv", e1_df)
    _save("q4_7_预测误差网格.csv", _agg_q47(e1_df, ["b", "sigma_g", "policy"]))

    # E2 更新频率 + E3 再优化成本（E3 直接复用 E2 中 sigma=0.05 或单独跑 100 路径）
    e2_tasks = []
    for sg in [0.0, 0.03, 0.06, 0.10]:
        e2_tasks.extend(_generate_q47_tasks(0.0, sg, 0.05, n_freq, SEED_BASE + 200000, [pol_fixed, pol_2028, pol_annual, pol_oracle]))
    e2_df = pd.DataFrame([r for grp in run_parallel(_eval_q47_path, e2_tasks, max_workers=workers, chunksize=8) for r in grp])
    _save("q4_7_更新频率.csv", _agg_q47(e2_df, ["sigma_g", "policy"]))

    # E3 再优化成本（补齐 pol_oracle 基准以输出完整后悔值）
    e3_base_tasks = _generate_q47_tasks(0.0, 0.05, 0.05, n_freq, SEED_BASE + 300000, [pol_fixed, ForecastPolicy("periodic", (1, 2), reopt_cost=0.0, label="每年再优化"), pol_oracle])
    e3_base = pd.DataFrame([r for grp in run_parallel(_eval_q47_path, e3_base_tasks, max_workers=workers, chunksize=8) for r in grp])
    e3_rows = []
    for c_cost in [0.0, 1.0, 2.0, 5.0, 10.0, 20.0]:
        sub = e3_base.copy()
        sub["reopt_cost"] = c_cost
        sub["net_benefit"] = np.where(sub["policy"] == "每年再优化", sub["net_benefit"] - c_cost * sub["n_reopt"], sub["net_benefit"])
        sub["regret"] = np.where(sub["policy"] == "每年再优化", sub["regret"] + c_cost * sub["n_reopt"], sub["regret"])
        agg = _agg_q47(sub, ["reopt_cost", "policy"])
        e3_rows.append(agg)
    _save("q4_7_再优化成本.csv", pd.concat(e3_rows, ignore_index=True))

    # E4 触发规则（合并同情景批处理 + 含 oracle 基准，含 4000 宽松 & 1600 紧预算对照）
    e4_frames, e4_diag = [], []
    gap_ths = [0.02, 0.05, 0.10, 0.20]
    gap_pols = [pol_fixed, pol_annual, pol_oracle] + [
        ForecastPolicy("trigger", gap_share=th, reopt_cost=2.0, label=f"缺口触发{th:.0%}") for th in gap_ths
    ]
    tks_g = _generate_q47_tasks(0.0, 0.06, 0.05, n_trig, SEED_BASE + 400000, gap_pols)
    df_g = pd.DataFrame([r for grp in run_parallel(_eval_q47_path, tks_g, max_workers=workers, chunksize=8) for r in grp])
    for th in gap_ths:
        lbl = f"缺口触发{th:.0%}"
        sub = df_g[df_g["policy"].isin(["不调整", "每年再优化", "完美信息", lbl])].copy()
        sub["trigger_type"] = "缺口"
        sub["threshold"] = th
        e4_frames.append(_agg_q47(sub, ["trigger_type", "threshold", "quota", "policy"]))
        sub_t = df_g[df_g["policy"] == lbl]
        e4_diag.append({"trigger_type": "缺口", "threshold": th, "quota": 4000.0,
                        "trigger_rate": float((sub_t["n_reopt"] > 0).mean()), "mean_reopt": float(sub_t["n_reopt"].mean())})

    bud_ths = [0.10, 0.30]
    for q_trig in [4000.0, 1600.0]:
        b_pols = [pol_fixed, pol_annual, pol_oracle] + [
            ForecastPolicy("trigger", budget_share=th, reopt_cost=2.0, label=f"预算触发{th:.0%}") for th in bud_ths
        ]
        tks_b = _generate_q47_tasks(0.0, 0.06, 0.05, n_trig, SEED_BASE + 410000, b_pols, quota=q_trig)
        df_b = pd.DataFrame([r for grp in run_parallel(_eval_q47_path, tks_b, max_workers=workers, chunksize=8) for r in grp])
        for th in bud_ths:
            lbl = f"预算触发{th:.0%}"
            sub = df_b[df_b["policy"].isin(["不调整", "每年再优化", "完美信息", lbl])].copy()
            sub["trigger_type"] = "预算"
            sub["threshold"] = th
            e4_frames.append(_agg_q47(sub, ["trigger_type", "threshold", "quota", "policy"]))
            sub_t = df_b[df_b["policy"] == lbl]
            e4_diag.append({"trigger_type": "预算", "threshold": th, "quota": q_trig,
                            "trigger_rate": float((sub_t["n_reopt"] > 0).mean()), "mean_reopt": float(sub_t["n_reopt"].mean())})

    prc_ths = [0.02, 0.05]
    for surp in [-0.10, 0.0, 0.10]:
        p_pols = [pol_fixed, pol_annual, pol_oracle] + [
            ForecastPolicy("trigger", price_share=th, reopt_cost=2.0, label=f"价格触发{th:.0%}") for th in prc_ths
        ]
        tks_p = _generate_q47_tasks(0.0, 0.03, 0.05, n_trig, SEED_BASE + 420000, p_pols, price_surprise=surp)
        df_p = pd.DataFrame([r for grp in run_parallel(_eval_q47_path, tks_p, max_workers=workers, chunksize=8) for r in grp])
        for th in prc_ths:
            lbl = f"价格触发{th:.0%}"
            sub = df_p[df_p["policy"].isin(["不调整", "每年再优化", "完美信息", lbl])].copy()
            sub["trigger_type"] = f"价格(惊喜{surp:+.0%})"
            sub["threshold"] = th
            e4_frames.append(_agg_q47(sub, ["trigger_type", "threshold", "quota", "policy"]))
            sub_t = df_p[df_p["policy"] == lbl]
            e4_diag.append({"trigger_type": f"价格(惊喜{surp:+.0%})", "threshold": th, "quota": 4000.0,
                            "trigger_rate": float((sub_t["n_reopt"] > 0).mean()), "mean_reopt": float(sub_t["n_reopt"].mean())})

    _save("q4_7_触发规则.csv", pd.concat(e4_frames, ignore_index=True))
    _save("q4_7_触发诊断.csv", pd.DataFrame(e4_diag))

    # E5 增长路径稳健性
    e5_tasks = []
    for gt in [0.0, 0.05, 0.10]:
        for sg in [0.0, 0.05, 0.10]:
            e5_tasks.extend(_generate_q47_tasks(0.0, sg, gt, n_main, SEED_BASE + 500000, [pol_fixed, pol_annual, pol_oracle]))
    e5_df = pd.DataFrame([r for grp in run_parallel(_eval_q47_path, e5_tasks, max_workers=workers, chunksize=8) for r in grp])
    _save("q4_7_增长路径稳健性.csv", _agg_q47(e5_df, ["g_true", "sigma_g", "policy"]))

    # 路径示例（验证无未来信息预测结构）
    ex_task = _generate_q47_tasks(0.0, 0.05, 0.05, 1, SEED_BASE + 999, [pol_fixed])[0]
    D_ex = np.asarray(ex_task["D_true"], dtype=float)
    g_h = ex_task["g_hats"]
    ex_rows = []
    for e, yr in enumerate(range(2027, 2033)):
        row_ex = {"评价年": yr, "真实总需求": float(D_ex[e].sum())}
        for t_obs, yr_obs in [(0, 2027), (1, 2028), (2, 2029)]:
            if e <= t_obs:
                pred = float(D_ex[e].sum())
            else:
                pred = float((D_ex[t_obs] * ((1.0 + g_h[t_obs]) ** (e - t_obs))).sum())
            row_ex[f"{yr_obs}时点预测"] = pred
        ex_rows.append(row_ex)
    _save("q4_7_路径示例.csv", pd.DataFrame(ex_rows))

    return {"e1_rows": len(e1_df), "e2_rows": len(e2_df), "e5_rows": len(e5_df)}


# --------------------------------------------------------------------------------------
# Q4-8 年度预算与结转实验（适配清洗版 3000.15 万规模）
# --------------------------------------------------------------------------------------
def run_q4_8(logger: logging.Logger) -> dict[str, Any]:
    logger.info("=== Q4-8 年度预算与结转实验 ===")
    ins = _get_base()
    q3_plans = load_q3_representative_plans(ins)

    # (1) 固定方案事后可行性矩阵（recommended & coverage_preferred）
    fixed_rows = []
    for sname in ["recommended", "coverage_preferred"]:
        sm = q3_plans[sname]["summary"]
        sp0, pr0 = float(sm["annual_cost"]), float(sm["net_purchase"])
        for q in [1000, 1500, 2000, 2500, 2950, 3000, 3200, 3500, 4000]:
            for rho in [0.60, 0.75, 0.85, 1.00]:
                ok = (sp0 <= q + 1e-6) and (pr0 <= rho * q + 1e-6)
                fixed_rows.append({
                    "固定方案": sname, "年度额度": q, "采购占比": rho, "采购上限": rho * q,
                    "方案首年支出": sp0, "方案净采购": pr0,
                    "固定方案可执行": ok,
                    "额度缺口": max(0.0, sp0 - q), "采购上限缺口": max(0.0, pr0 - rho * q),
                })
    _save("q4_8_固定方案可行性.csv", pd.DataFrame(fixed_rows))

    # (2) 年度额度分配情景（总计 12000 万基准 7 组 + 总计 3600 万紧总额 4 组）
    schedules = [
        ("宽松_均衡下达", (4000, 4000, 4000)),
        ("宽松_首年全额", (12000, 0, 0)),
        ("宽松_前重后轻", (6000, 4000, 2000)),
        ("宽松_极前重", (8000, 4000, 0)),
        ("宽松_后重", (2000, 4000, 6000)),
        ("宽松_首年为零", (0, 6000, 6000)),
        ("宽松_中后重", (2000, 5000, 5000)),
        ("紧缩_均衡下达", (1200, 1200, 1200)),
        ("紧缩_前重后轻", (2000, 1000, 600)),
        ("紧缩_后重前轻", (600, 1200, 1800)),
        ("紧缩_首年为零", (0, 1800, 1800)),
    ]
    alloc_rows, alloc_year_rows, diag_rows = [], [], []
    for name, sched in schedules:
        cfg = DynamicConfig(objective="net", service_target=MAX_REACHABLE_COVERAGE, quota_schedule=sched)
        dyn = DynamicInstance(ins, cfg)
        plan, log = DynamicModel(dyn, cfg).solve()
        if plan is None:
            alloc_rows.append({"方案": name, "额度序列": str(sched), "可行": False, "求解状态": log["status"]})
            continue
        alloc_rows.append(summary_row(dyn, plan, name, {"额度序列": str(sched), "可行": True, "求解状态": log["status"]}))
        yt = year_table(dyn, plan)
        for t in range(dyn.T):
            r_y = yt.iloc[t].to_dict()
            alloc_year_rows.append({"额度方案": name, **r_y})
            diag_rows.append({
                "额度方案": name, "年份": r_y["年份"], "额度": r_y["名义额度"], "结转流入": r_y["结转流入"],
                "可用额度": r_y["可用额度"], "支出": r_y["当年现金支出"], "闲置": r_y["预算余量"],
                "过期": r_y["过期额度"], "受额度约束": bool(r_y["预算余量"] < 14.0), "覆盖": r_y["有效覆盖"],
            })
    _save("q4_8_额度分配.csv", pd.DataFrame(alloc_rows))
    _save("q4_8_额度分配_逐年明细.csv", pd.DataFrame(alloc_year_rows))
    _save("q4_8_预算错配诊断.csv", pd.DataFrame(diag_rows))

    # (3) 结转规则 × 额度水平
    carry_rows = []
    for q in [800, 1200, 1600, 2000, 3000, 4000]:
        for rname, share in [("不得结转", 0.0), ("结转50%", 0.5), ("结转100%", 1.0), ("结转200%", 2.0)]:
            cfg = DynamicConfig(objective="net", service_target=MAX_REACHABLE_COVERAGE, annual_quota=float(q), carryover_cap_share=share)
            dyn = DynamicInstance(ins, cfg)
            plan, log = DynamicModel(dyn, cfg).solve()
            if plan is None:
                carry_rows.append({"年度额度": q, "结转规则": rname, "结转上限": share * q, "可行": False, "求解状态": log["status"]})
            else:
                carry_rows.append({
                    "年度额度": q, "结转规则": rname, "结转上限": share * q, "可行": True,
                    "2027覆盖": plan["covered_2027"], "2029覆盖": plan["covered_2029"],
                    "总台数": plan["total_units"], "全周期净现值": plan["npv_lifecycle"],
                    "净效益": plan["net_benefit"], "结转2028": float(plan["carry_out"][0]),
                    "结转2029": float(plan["carry_out"][1]), "过期额度": plan["lost_total"], "求解状态": log["status"],
                })
    _save("q4_8_结转规则.csv", pd.DataFrame(carry_rows))

    # (4) 采购支出占比敏感性
    share_rows = []
    for q in [1200, 2000, 3000, 4000]:
        for rho in [0.30, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 1.00]:
            cfg = DynamicConfig(objective="net", service_target=MAX_REACHABLE_COVERAGE, annual_quota=float(q), procurement_share=rho)
            dyn = DynamicInstance(ins, cfg)
            plan, log = DynamicModel(dyn, cfg).solve()
            if plan is None:
                share_rows.append({"年度额度": q, "采购占比上限": rho, "采购上限": rho * q, "可行": False, "求解状态": log["status"]})
            else:
                share_rows.append({
                    "年度额度": q, "采购占比上限": rho, "采购上限": rho * q, "可行": True,
                    "2027覆盖": plan["covered_2027"], "2029覆盖": plan["covered_2029"],
                    "总台数": plan["total_units"], "全周期净现值": plan["npv_lifecycle"],
                    "净效益": plan["net_benefit"], "求解状态": log["status"],
                })
    _save("q4_8_采购占比敏感性.csv", pd.DataFrame(share_rows))

    # (5) 解析约束阈值
    sm_cov = q3_plans["coverage_preferred"]["summary"]
    proc_need, total_need, om_need = float(sm_cov["net_purchase"]), float(sm_cov["annual_cost"]), float(sm_cov["first_om"])
    th_rows = [
        {"约束": "年度额度(首年满覆盖)", "阈值": total_need, "说明": "额度 >= 3000.146 万元时可当年一次性实现 2417 满覆盖"},
        {"约束": "年度额度(85%采购占比)", "阈值": proc_need / 0.85, "说明": "净采购 2358.94 / 0.85 = 2775.224 万元"},
        {"约束": "采购占比(额度4000)", "阈值": proc_need / 4000.0, "说明": "占比 >= 58.97% 时可在首年完成满覆盖采购"},
        {"约束": "首年运维上限", "阈值": om_need, "说明": "满覆盖首年运维+电费 165.206 万元，远低于 900 万元上限"},
        {"约束": "单站点台数上限", "阈值": float(ins.U.max()), "说明": "清洗版站点上限 U_i in {2,3,4}，真正瓶颈是 S008/S030 无合法产品"},
    ]
    _save("q4_8_约束阈值.csv", pd.DataFrame(th_rows))
    return {"n_alloc": len(alloc_rows), "n_carry": len(carry_rows)}


def _make_figures() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.sans-serif": [
            "Noto Sans CJK SC", "WenQuanYi Zen Hei", "Heiti SC",
            "Hiragino Sans GB", "Arial Unicode MS", "SimHei", "DejaVu Sans",
        ],
        "axes.unicode_minus": False, "font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
    })
    df5 = pd.read_csv(RESULT / "q4_5_策略逐年明细.csv")
    sub = df5[(df5["年度额度"] == 1200.0) & (np.isclose(df5["需求增长"], 0.05))]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    for st in sub["策略"].unique():
        s = sub[sub["策略"] == st].sort_values("年份")
        ax1.plot(s["年份"], s["有效覆盖"], marker="o", lw=1.8, label=st)
        ax2.plot(s["年份"], s["当年现金支出"], marker="s", lw=1.8, label=st)
    ax1.set_title("紧预算(1200万/年, g=5%)下各策略逐年覆盖")
    ax1.set_xticks([2027, 2028, 2029])
    ax1.set_ylabel("有效覆盖 (单/日)")
    ax1.legend(fontsize=8)
    ax2.set_title("紧预算(1200万/年, g=5%)下逐年现金支出")
    ax2.set_xticks([2027, 2028, 2029])
    ax2.set_ylabel("当年现金支出 (万元)")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_q4d_strategy_compare.png", dpi=220)
    plt.close(fig)


def run_dynamic_and_timing(quick: bool = False, workers: int = DEFAULT_WORKERS) -> dict[str, Any]:
    t0 = time.perf_counter()
    for d in (RESULT, FIGURES, LOGS):
        d.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("q4_dynamic_timing")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(logging.FileHandler(LOGS / "run.log", mode="w", encoding="utf-8"))
    logger.addHandler(logging.StreamHandler())

    r4 = run_q4_4(logger)
    r5 = run_q4_5(logger)
    r6 = run_q4_6(quick=quick, workers=workers, logger=logger)
    r7 = run_q4_7(quick=quick, workers=workers, logger=logger)
    r8 = run_q4_8(logger)
    _make_figures()

    elapsed = time.perf_counter() - t0
    meta = {
        "module": "q4_dynamic_timing",
        "experiments": ["Q4-4", "Q4-5", "Q4-6", "Q4-7", "Q4-8"],
        "data_sha256": hashlib.sha256(CLEAN_DATA.read_bytes()).hexdigest(),
        "quick": quick,
        "elapsed_seconds": round(elapsed, 2),
        "q4_4": r4, "q4_5": r5, "q4_6": r6, "q4_7": r7, "q4_8": r8,
    }
    (RESULT / "run_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    summary_lines = [
        "# 问题四 Q4-4 至 Q4-8 动态优化与时机预测摘要",
        "",
        f"- Q3 对账一致：{r4['reconcile_ok']}（首年 {r4['anchor_first_spend']:.4f} 万元，TCO6 {r4['anchor_tco6']:.4f} 万元）；重复求解一致：{r4['repeat_identical']}。",
        f"- 状态校验：{r4['n_checks']} 项校验中失败 {r4['n_failed']} 项。",
        f"- Q4-6 基准等待价值分解：等待降价收益 {r6['base_wait_cost_save']:.2f} 万元，提前覆盖收益 {r6['base_early_cov_gain']:.2f} 万元，净等待价值 {r6['base_net_wait_value']:.2f} 万元，平均临界价值 {r6['base_v_star']:.4f} 万元/任务年。",
        f"- 耗时：{elapsed:.2f}s",
    ]
    (RESULT / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
    logger.info("Q4-4..Q4-8 全部完成，耗时 %.2fs", elapsed)
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()
    run_dynamic_and_timing(quick=args.quick, workers=args.workers)


if __name__ == "__main__":
    main()
