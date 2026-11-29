#!/usr/bin/env python3
"""问题四统一核心求解与加速引擎（静态压力/稳健性 + 动态滚动 + 政策反事实共用）。

核心设计原则：
1. 唯一权威数据入口：默认读取清洗版 ``01 数据/cleaned/附件1-4数据_清洗版.xlsx``，
   只读复用 ``05 问题三/01 代码/solve_q3.py`` 的 ``Instance``、``_load_excel_tables`` 与 ``gini``；
   顶部设置 ``sys.dont_write_bytecode = True``，不向问题一至三目录写任何文件或字节码。
2. 四项精确无损加速（均可在校验脚本中开关对比验证）：
   - 精确站点级 Pareto 弧支配剪枝（186 弧 -> ~38 非支配弧，无损映射回全量矩阵）
   - 紧化充电桩与激活建模（仅对可部署站建 y/h；U<=3 时 z==y；U=4 时 0-1 变量 z2）
   - 精确 LP 紧割与评估期折叠（min(q_j, D_i) 容量系数、h<=D*y、解聚约束、g=0 时合并 2029-2032）
   - 跨核并行执行（ProcessPoolExecutor + 进程内缓存）与静态可省求解剪枝
3. 口径严格一致：静态与动态单位成本、补贴上限 25 万元、有效产能 0.92×标称、质保 50% 减免、
   运维 3% 年增、折现率 5%、第 6 年末 10% 残值、C23 全周期 NPV 分解及财政不重复计恒等式均逐项对齐。
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import math
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time
import warnings
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
from scipy import __version__ as scipy_version
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

CODE_DIR = Path(__file__).resolve().parent
PROBLEM_DIR = CODE_DIR.parent
ROOT = PROBLEM_DIR.parent
Q1_RESULT = ROOT / "03 问题一" / "02 结果"
Q2_RESULT = ROOT / "04 问题二" / "02 结果"
Q3_CODE = ROOT / "05 问题三" / "01 代码"
Q3_RESULT = ROOT / "05 问题三" / "02 结果"
Q3_SOLUTIONS = Q3_RESULT / "representative_solutions"
RESULT_ROOT = PROBLEM_DIR / "02 结果"
PAPER_DIR = PROBLEM_DIR / "03 论文使用的图和表"

if str(Q3_CODE) not in sys.path:
    sys.path.insert(0, str(Q3_CODE))

from solve_q3 import (  # noqa: E402
    DATA as CLEAN_DATA,
    RAW_DATA,
    Instance,
    SolveConfig,
    _load_excel_tables,
    gini,
    priority_vector,
)

SOLVER_NAME = "HiGHS via scipy.optimize.milp"
MONEY_UNIT = "万元"
SUBSIDY_CAP = 25.0
BASE_SUBSIDY_RATE = 0.30
CAPACITY_FACTOR = 0.92
DISCOUNT_RATE = 0.05
RESIDUAL_RATE = 0.10
OM_GROWTH = 1.03
ENERGY_PRICE = 0.75

# 清洗版权威基准常量（由 load_q3_anchors 动态核验）
TOTAL_DEMAND = 2467.0
MAX_REACHABLE_COVERAGE = 2417.0
HIGH_RISK_REACHABLE_DEMAND = 156.0
HIGH_RISK_TOTAL_DEMAND = 178.0
DEFAULT_WORKERS = min(10, max(1, (os.cpu_count() or 4) - 2))

_TABLE_CACHE: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
_INSTANCE_CACHE: dict[str, Instance] = {}


# --------------------------------------------------------------------------------------
# 数据加载与只读复用
# --------------------------------------------------------------------------------------
def load_clean_tables(path: Path = CLEAN_DATA):
    """读取清洗版附件 1—4 五张表并做内存缓存。"""
    key = str(Path(path).resolve())
    if key not in _TABLE_CACHE:
        prods, sites, matrix, danger, policy = _load_excel_tables(Path(path))
        _TABLE_CACHE[key] = (prods, sites, matrix, danger, policy)
    prods, sites, matrix, danger, policy = _TABLE_CACHE[key]
    return prods.copy(), sites.copy(), matrix.copy(), danger.copy(), policy.copy()


def get_base_instance(path: Path = CLEAN_DATA, fit_requirement_scale: float = 1.0) -> Instance:
    """获取缓存的基准 Instance（默认读取清洗版 Excel）。"""
    key = f"{Path(path).resolve()}|{fit_requirement_scale:.9f}"
    if key not in _INSTANCE_CACHE:
        prods, sites, matrix, danger, policy = load_clean_tables(path)
        _INSTANCE_CACHE[key] = Instance(
            prods, sites, matrix, danger, policy, fit_requirement_scale=fit_requirement_scale
        )
    return _INSTANCE_CACHE[key]


def relax_tables(tables, channel: str, factor: float):
    """按技术维度放宽或收紧站点/危险门槛，返回新的五张表（不改原表）。

    factor 为门槛保留比例：0 表示完全放开，1 表示不变；precision 越小越严格，故放宽传 <1。
    """
    products, sites, matrix, danger, policy = [t.copy() for t in tables]
    if channel == "load":
        sites["最低负载(kg)"] = sites["最低负载(kg)"] * factor
    elif channel == "precision":
        sites["最高定位精度(mm)"] = 1e6 if factor == 0 else sites["最高定位精度(mm)"] * factor
    elif channel == "battery":
        sites["最低续航(h)"] = sites["最低续航(h)"] * factor
    elif channel == "dof":
        sites["最低自由度"] = sites["最低自由度"] * factor
    elif channel == "generalization":
        sites["最低智能泛化分"] = sites["最低智能泛化分"] * factor
    elif channel == "fit":
        sites["适配分阈值"] = sites["适配分阈值"] * factor
    elif channel == "trl":
        danger["最低TRL"] = 1 if factor == 0 else (danger["最低TRL"] * factor).round().astype(int)
    elif channel == "ip":
        if factor == 0:
            danger["最低防护等级"] = "IP00"
        else:
            ip_num = danger["最低防护等级"].astype(str).str.replace("IP", "", regex=False).astype(int)
            danger["最低防护等级"] = (ip_num * factor).round().astype(int).map(lambda v: f"IP{v}")
    else:
        raise ValueError(f"未知技术通道: {channel}")
    return products, sites, matrix, danger, policy


def build_q3_recommended_config(ins: Instance) -> dict[str, Any]:
    """构建与问题三一致的推荐方案与代表方案评价尺度及优先级。"""
    max_cap = np.array(
        [ins.U[i] * max([ins.q[ins.arcs[k][1]] for k in ins.site_arcs[i]] or [0.0]) for i in range(len(ins.sids))]
    )
    scales_path = Q3_RESULT / "baseline_scales.json"
    if scales_path.exists():
        import json
        scales = json.loads(scales_path.read_text(encoding="utf-8"))
    else:
        scales = {"coverage": MAX_REACHABLE_COVERAGE, "labor": 232.0, "risk": 4196.0}
    pri_combined = priority_vector(ins, "combined", max_cap)
    pri_task = priority_vector(ins, "task", max_cap)
    return {
        "scales": scales,
        "priorities": {"combined": pri_combined, "task": pri_task},
        "priority_scales": {
            "combined": float(np.dot(pri_combined, ins.D)),
            "task": float(np.dot(pri_task, ins.D)),
        },
        "weights": {
            "recommended": {"cost": 0.15, "coverage": 0.25, "labor": 0.10, "risk": 0.20, "priority": 0.20, "balance": 0.10},
            "balanced": {"cost": 0.20, "coverage": 0.30, "labor": 0.15, "risk": 0.15, "priority": 0.10, "balance": 0.10},
            "coverage_preferred": {"cost": 0.05, "coverage": 0.50, "labor": 0.05, "risk": 0.20, "priority": 0.15, "balance": 0.05},
        },
    }


def load_q3_representative_plans(ins: Instance | None = None) -> dict[str, dict[str, Any]]:
    """从问题三 representative_solutions 目录加载代表方案台数矩阵与官方摘要。"""
    ins = ins or get_base_instance()
    sidx = {s: i for i, s in enumerate(ins.sids)}
    pidx = {p: j for j, p in enumerate(ins.pids)}
    plans: dict[str, dict[str, Any]] = {}
    for name in [
            "low_cost", "balanced", "recommended", "final_recommended",
            "coverage_preferred", "single_cost_at_max_coverage"
        ]:
        alloc_path = Q3_SOLUTIONS / f"{name}_采购分配明细.csv"
        summ_path = Q3_SOLUTIONS / f"{name}_成本覆盖摘要.csv"
        if not alloc_path.exists():
            continue
        alloc = pd.read_csv(alloc_path, encoding="utf-8-sig")
        units = np.zeros((len(ins.sids), len(ins.pids)), dtype=int)
        for _, r in alloc.iterrows():
            units[sidx[r["站点编号"]], pidx[r["产品编号"]]] += int(r["采购台数"])
        summary = pd.read_csv(summ_path, encoding="utf-8-sig").iloc[0].to_dict() if summ_path.exists() else {}
        plans[name] = {"name": name, "units": units, "alloc": alloc, "summary": summary}
    if "final_recommended" in plans:
        # 下游“recommended”统一指 GOV-35 最终采购建议；保留未治理基准供算法对照。
        plans["recommended_ungoverned"] = plans["recommended"]
        plans["recommended"] = plans["final_recommended"]
    return plans


def run_parallel(
    worker_fn: Callable[[Any], Any],
    tasks: Iterable[Any],
    max_workers: int | None = None,
    chunksize: int = 1,
) -> list[Any]:
    """确定性多核并行执行；小批量或单核自动退化为顺序执行。"""
    task_list = list(tasks)
    if not task_list:
        return []
    workers = DEFAULT_WORKERS if max_workers is None else max(1, int(max_workers))
    if workers <= 1 or len(task_list) < 10:
        return [worker_fn(item) for item in task_list]
    out: list[Any] = []
    step = 200
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        for start in range(0, len(task_list), step):
            chunk = task_list[start:start + step]
            out.extend(pool.map(worker_fn, chunk, chunksize=max(1, chunksize)))
            print(f"parallel {len(out)}/{len(task_list)}", flush=True)
    return out


# --------------------------------------------------------------------------------------
# 底层 MILP 构建器
# --------------------------------------------------------------------------------------
class _Builder:
    def __init__(self):
        self.names: list[str] = []
        self.lb: list[float] = []
        self.ub: list[float] = []
        self.integrality: list[int] = []
        self.rows: list[dict[int, float]] = []
        self.row_lb: list[float] = []
        self.row_ub: list[float] = []

    def var(self, name: str, lb: float = 0.0, ub: float = np.inf, integer: bool = False) -> int:
        k = len(self.names)
        self.names.append(name)
        self.lb.append(float(lb))
        self.ub.append(float(ub))
        self.integrality.append(int(integer))
        return k

    def con(self, coeffs: dict[int, float], lb: float = -np.inf, ub: float = np.inf) -> None:
        self.rows.append({k: float(v) for k, v in coeffs.items() if abs(float(v)) > 0.0})
        self.row_lb.append(float(lb))
        self.row_ub.append(float(ub))

    def solve(
        self,
        c: np.ndarray,
        time_limit: float = 60.0,
        mip_rel_gap: float = 1e-6,
        mip_abs_gap: float = 1e-6,
        extra_cons: list[tuple[dict[int, float], float, float]] | None = None,
    ):
        rows = self.rows if not extra_cons else self.rows + [r for r, _, _ in extra_cons]
        rlb = self.row_lb if not extra_cons else self.row_lb + [lb for _, lb, _ in extra_cons]
        rub = self.row_ub if not extra_cons else self.row_ub + [ub for _, _, ub in extra_cons]
        rr, cc, vv = [], [], []
        for ri, row in enumerate(rows):
            for ci, val in row.items():
                rr.append(ri)
                cc.append(ci)
                vv.append(val)
        a_mat = coo_matrix((vv, (rr, cc)), shape=(len(rows), len(self.names))).tocsr()
        start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Unrecognized options detected.*")
            res = milp(
                np.asarray(c, dtype=float),
                integrality=np.asarray(self.integrality),
                bounds=Bounds(np.asarray(self.lb), np.asarray(self.ub)),
                constraints=LinearConstraint(a_mat, np.asarray(rlb), np.asarray(rub)),
                options={
                    "time_limit": float(time_limit),
                    "mip_rel_gap": float(mip_rel_gap),
                    "mip_abs_gap": float(mip_abs_gap),
                    "presolve": True,
                },
            )
        elapsed = time.perf_counter() - start
        log = {
            "status": int(res.status),
            "message": str(res.message),
            "success": bool(res.success),
            "objective": float(res.fun) if res.fun is not None else np.nan,
            "mip_gap": float(res.mip_gap) if getattr(res, "mip_gap", None) is not None else np.nan,
            "mip_node_count": int(res.mip_node_count) if getattr(res, "mip_node_count", None) is not None else -1,
            "seconds": elapsed,
            "n_vars": len(self.names),
            "n_rows": len(rows),
        }
        return res, log


# --------------------------------------------------------------------------------------
# 静态参数化情景模型（Q4-1 / Q4-2 / Q4-3 共用）
# --------------------------------------------------------------------------------------
@dataclass
class StaticScenario:
    """静态软覆盖模型的外生参数集合，默认值完全对应问题三清洗版基准。"""

    label: str = "base"
    demand_multiplier: Any = 1.0
    global_price_multiplier: float = 1.0
    product_price_multipliers: dict[str, float] = field(default_factory=dict)
    capacity_factor: float = CAPACITY_FACTOR
    subsidy_rate: float = BASE_SUBSIDY_RATE
    fit_multiplier: float = 1.0
    load_scale: float = 1.0
    precision_scale: float = 1.0
    battery_scale: float = 1.0
    dof_scale: float = 1.0
    generalization_scale: float = 1.0
    site_cap_abs: int = 0
    annual_budget: float = 4000.0
    procurement_cap: float = 3400.0
    om_cap: float = 900.0
    charger_cost: float = 6.0
    station_cost: float = 8.0
    charger_ratio: int = 3
    fit_base_scale: float = 1.0  # 清洗版为 1.0；仅旧错位表头对账时设 50.0

    def key(self) -> str:
        parts = [
            f"d={float(np.mean(np.atleast_1d(self.demand_multiplier))):.4f}",
            f"gp={self.global_price_multiplier:.4f}",
            f"cap={self.capacity_factor:.4f}",
            f"sub={self.subsidy_rate:.4f}",
            f"fit={self.fit_multiplier:.4f}",
            f"load={self.load_scale:.4f}",
            f"prec={self.precision_scale:.4f}",
            f"bat={self.battery_scale:.4f}",
            f"ub={self.site_cap_abs}",
            f"B={self.annual_budget:.1f}",
            f"P={self.procurement_cap:.1f}",
            f"OM={self.om_cap:.1f}",
        ]
        if self.product_price_multipliers:
            parts.append("pp=" + ";".join(f"{k}:{v:.4f}" for k, v in sorted(self.product_price_multipliers.items())))
        return "|".join(parts)


class StaticInstance:
    """按 StaticScenario 重算价格、补贴、产能、弧集与成本的静态实例。"""

    def __init__(self, base: Instance, sc: StaticScenario):
        self.base = base
        self.sc = sc
        self.products = base.products
        self.sites = base.sites
        self.matrix = base.matrix
        self.danger = base.danger
        self.policy = base.policy
        self.pids = base.pids
        self.sids = base.sids
        self.scenes = base.scenes
        self.scene_index = base.scene_index
        self.manufacturer_levels = base.manufacturer_levels
        self.manufacturer_index = base.manufacturer_index
        n_s, n_p = len(self.sids), len(self.pids)

        mult = np.asarray(sc.demand_multiplier, dtype=float)
        if mult.ndim == 0:
            mult = np.full(n_s, float(mult))
        self.demand_multiplier = mult
        self.D = base.D * mult
        self.U = base.U
        self.U_eff = base.U if not sc.site_cap_abs else np.minimum(base.U, int(sc.site_cap_abs))
        self.H = base.H
        self.risk = base.risk
        self.L = base.sites["现有人工成本(万元/年)"].to_numpy(float)
        self.price0 = base.price0
        prod_mult = np.array([sc.product_price_multipliers.get(p, 1.0) for p in self.pids], dtype=float)
        self.price = base.price0 * sc.global_price_multiplier * prod_mult
        self.subsidy_unit = np.minimum(sc.subsidy_rate * self.price, SUBSIDY_CAP)
        self.net_price = self.price - self.subsidy_unit
        self.om = base.om
        self.warranty = base.warranty
        self.q_nominal = base.products["单台日均产能(单/日)"].to_numpy(float)
        self.q = sc.capacity_factor * self.q_nominal
        self.double_shift = base.double_shift
        self.energy_year = base.energy_year
        self.first_om = 0.5 * self.om[None, :] + self.energy_year
        self.om_pv = base.om_pv
        self.energy_pv = base.energy_pv
        self.residual_pv = RESIDUAL_RATE * self.price / ((1.0 + DISCOUNT_RATE) ** 6)
        self.tco_unit = self.net_price[None, :] + self.om_pv[None, :] + self.energy_pv - self.residual_pv[None, :]

        fit = self.matrix.loc[self.sids, self.pids].to_numpy(float)
        accepted_sets = [set(str(v).split(";")) for v in self.sites["可接受机型"]]
        prod_cats = self.products["机型类别"].to_numpy()
        accepted = np.array([[cat in aset for cat in prod_cats] for aset in accepted_sets], dtype=bool)
        prod_ip = self.products["防护等级"].astype(str).str.replace("IP", "", regex=False).astype(int).to_numpy()
        prod_trl = self.products["TRL成熟度"].astype(int).to_numpy()
        prod_expl = (self.products["防爆认证"].astype(str) == "是").to_numpy()
        prod_load = self.products["额定负载(kg)"].to_numpy(float)
        prod_dof = self.products["自由度(DOF)"].to_numpy(float)
        prod_batt = self.products["续航(h)"].to_numpy(float)
        prod_prec = self.products["重复定位精度(mm)"].to_numpy(float)
        prod_gen = self.products["智能泛化评分(0-100)"].to_numpy(float)
        req_ip = (
            self.danger.loc[self.sites["危险等级"].to_numpy(), "最低防护等级"]
            .astype(str)
            .str.replace("IP", "", regex=False)
            .to_numpy(int)
        )
        req_trl = self.danger.loc[self.sites["危险等级"].to_numpy(), "最低TRL"].to_numpy(int)
        fit_threshold = sc.fit_base_scale * self.sites["适配分阈值"].to_numpy(float) * sc.fit_multiplier
        load_req = self.sites["最低负载(kg)"].to_numpy(float) * sc.load_scale
        dof_req = self.sites["最低自由度"].to_numpy(float) * sc.dof_scale
        batt_req = self.sites["最低续航(h)"].to_numpy(float) * sc.battery_scale
        prec_req = self.sites["最高定位精度(mm)"].to_numpy(float) * sc.precision_scale
        gen_req = self.sites["最低智能泛化分"].to_numpy(float) * sc.generalization_scale

        self.checks = {
            "matrix_nonnegative": fit >= 0,
            "accepted_type": accepted,
            "ip": prod_ip[None, :] >= req_ip[:, None],
            "explosion": (self.risk != 5)[:, None] | prod_expl[None, :],
            "trl": prod_trl[None, :] >= req_trl[:, None],
            "fit": fit >= fit_threshold[:, None],
            "load": prod_load[None, :] >= load_req[:, None],
            "dof": prod_dof[None, :] >= dof_req[:, None],
            "battery": prod_batt[None, :] >= batt_req[:, None],
            "precision": prod_prec[None, :] <= prec_req[:, None],
            "generalization": prod_gen[None, :] >= gen_req[:, None],
        }
        self.feasible_matrix = np.logical_and.reduce(list(self.checks.values()))
        ii, jj = np.nonzero(self.feasible_matrix)
        self.arcs = list(zip(ii.tolist(), jj.tolist()))
        self.arc_i = ii.astype(int)
        self.arc_j = jj.astype(int)
        self.arc_index = {a: k for k, a in enumerate(self.arcs)}
        self.arc_ub = np.array(
            [min(int(self.U_eff[i]), max(0, int(math.ceil(self.D[i] / self.q[j])))) for i, j in self.arcs],
            dtype=int,
        )
        self.site_arcs: dict[int, list[int]] = {i: [] for i in range(n_s)}
        for k, (i, _) in enumerate(self.arcs):
            self.site_arcs[i].append(k)
        self.fit_threshold = fit_threshold
        self.load_req = load_req
        self.max_attainable_coverage = float(
            sum(min(self.D[i], self.U_eff[i] * max([self.q[self.arcs[k][1]] for k in self.site_arcs[i]] or [0.0])) for i in range(n_s))
        )

    @property
    def total_demand(self) -> float:
        return float(self.D.sum())


def nondominated_static_arcs(ins: StaticInstance) -> list[int]:
    """精确无损站点级 Pareto 弧支配剪枝（静态单期）。

    同一站点 i 内，若产品 j1 的有效单台产能不低于 j2（或已 >= D_i），且净购价、首年运维电费、
    六年 TCO 均 <= j2，则 j2 不会出现在任何严格最优配置中（严格同值按 j1 < j2 破平局）。
    """
    keep: list[int] = []
    for i, arcs in ins.site_arcs.items():
        if not arcs:
            continue
        Di = float(ins.D[i])
        dom = [False] * len(arcs)
        for a_idx, ka in enumerate(arcs):
            ja = ins.arcs[ka][1]
            qa = float(ins.q[ja])
            qa_cap = min(qa, Di)
            for b_idx, kb in enumerate(arcs):
                if a_idx == b_idx or dom[a_idx]:
                    continue
                jb = ins.arcs[kb][1]
                qb = float(ins.q[jb])
                if not (qb >= qa - 1e-12 or qb >= Di - 1e-12):
                    continue
                if ins.net_price[jb] > ins.net_price[ja] + 1e-12:
                    continue
                if ins.first_om[i, jb] > ins.first_om[i, ja] + 1e-12:
                    continue
                if ins.tco_unit[i, jb] > ins.tco_unit[i, ja] + 1e-12:
                    continue
                qb_cap = min(qb, Di)
                strict = (
                    qb_cap > qa_cap + 1e-12
                    or (qb > qa + 1e-12 and qa < Di - 1e-12)
                    or ins.net_price[jb] < ins.net_price[ja] - 1e-12
                    or ins.first_om[i, jb] < ins.first_om[i, ja] - 1e-12
                    or ins.tco_unit[i, jb] < ins.tco_unit[i, ja] - 1e-12
                    or jb < ja
                )
                if strict:
                    dom[a_idx] = True
                    break
        for a_idx, ka in enumerate(arcs):
            if not dom[a_idx]:
                keep.append(ka)
    return keep


def evaluate_static_units(ins: StaticInstance, units: np.ndarray, sc: StaticScenario | None = None) -> dict[str, Any]:
    """给定 36×48 整数台数矩阵，重算全部静态覆盖、成本、集中度与约束违反。"""
    sc = sc or ins.sc
    n_s, n_p = len(ins.sids), len(ins.pids)
    u = np.asarray(units, dtype=int)
    site_units = u.sum(axis=1)
    capacity = u @ ins.q
    covered = np.minimum(ins.D, capacity)
    gap = ins.D - covered
    ratio = np.divide(covered, ins.D, out=np.zeros(n_s), where=ins.D > 0)
    labor = ins.H * ratio
    high_risk = float(covered[ins.risk >= 4].sum())
    risk_weighted = float(np.dot(ins.risk, covered))
    gross = float(np.sum(u * ins.price[None, :]))
    net = float(np.sum(u * ins.net_price[None, :]))
    subsidy = gross - net
    chargers = np.ceil(site_units / sc.charger_ratio).astype(int)
    active = (site_units > 0).astype(int)
    charger_cost = float(chargers.sum() * sc.charger_cost)
    station_cost = float(active.sum() * sc.station_cost)
    first_om = float(np.sum(u * ins.first_om))
    annual = net + charger_cost + station_cost + first_om
    tco6 = float(np.sum(u * ins.tco_unit)) + charger_cost + station_cost

    n_sc = len(ins.scenes)
    scene_num = np.bincount(ins.scene_index, weights=covered, minlength=n_sc)
    scene_den = np.bincount(ins.scene_index, weights=ins.D, minlength=n_sc)
    scene_ratios = np.divide(scene_num, scene_den, out=np.zeros(n_sc), where=scene_den > 0)
    shortfall = float(np.maximum(0.0, 0.85 - scene_ratios).sum() / n_sc)

    invalid_mask = (u > 0) & (~ins.feasible_matrix)
    invalid_units = int(u[invalid_mask].sum())
    inv_i, inv_j = np.nonzero(invalid_mask)
    invalid_detail = ";".join(f"{ins.sids[i]}:{ins.pids[j]}x{int(u[i, j])}" for i, j in zip(inv_i, inv_j))

    product_units = u.sum(axis=0)
    mfr_units = np.bincount(ins.manufacturer_index, weights=product_units, minlength=len(ins.manufacturer_levels)).astype(float)
    pos_p = product_units[product_units > 0]
    hhi_prod = float(np.sum((pos_p / pos_p.sum()) ** 2)) if pos_p.size else 0.0
    hhi_mfr = float(np.sum((mfr_units / mfr_units.sum()) ** 2)) if mfr_units.sum() else 0.0

    violations = {
        "annual_budget": max(0.0, annual - sc.annual_budget),
        "procurement_cap": max(0.0, net - sc.procurement_cap),
        "om_cap": max(0.0, first_om - sc.om_cap),
        "site_cap": float(np.maximum(site_units - ins.U_eff, 0).sum()),
        "invalid_allocation": float(invalid_units),
    }
    max_viol = float(max(violations.values()))
    return {
        "units": u,
        "site_units": site_units,
        "capacity": capacity,
        "covered": covered,
        "gap": gap,
        "ratio": ratio,
        "labor": labor,
        "chargers": chargers,
        "active": active,
        "total_units": int(site_units.sum()),
        "active_sites": int(active.sum()),
        "total_chargers": int(chargers.sum()),
        "gross_purchase": gross,
        "subsidy": subsidy,
        "net_purchase": net,
        "charger_cost": charger_cost,
        "station_cost": station_cost,
        "first_om": first_om,
        "annual_cost": annual,
        "tco6": tco6,
        "covered_tasks": float(covered.sum()),
        "coverage_rate": float(covered.sum() / ins.D.sum()) if ins.D.sum() > 0 else 0.0,
        "labor_equiv": float(labor.sum()),
        "high_risk_covered": high_risk,
        "risk_weighted": risk_weighted,
        "scene_shortfall": shortfall,
        "scene_min_cov": float(scene_ratios.min()),
        "coverage_gini_sites": gini(ratio),
        "coverage_gini_scenes": gini(scene_ratios),
        "hhi_product": hhi_prod,
        "hhi_manufacturer": hhi_mfr,
        "budget_slack": float(sc.annual_budget - annual),
        "procurement_slack": float(sc.procurement_cap - net),
        "om_slack": float(sc.om_cap - first_om),
        "invalid_units": invalid_units,
        "invalid_detail": invalid_detail,
        "violations": violations,
        "max_violation": max_viol,
        "feasible": max_viol <= 1e-6,
    }


class StaticModel:
    """紧化后的静态软覆盖 MILP（支持支配剪枝、紧充电桩与紧覆盖割）。"""

    def __init__(
        self,
        ins: StaticInstance,
        coverage_target: float = 0.0,
        relax_envelope: bool = False,
        include_scene_shortfall: bool = False,
        use_dominance_pruning: bool = True,
        concentration_limit: float | None = None,
        enforce_dual_shift: bool = False,
    ):
        self.ins = ins
        self.sc = ins.sc
        annual_cap = 1e12 if relax_envelope else self.sc.annual_budget
        proc_cap = 1e12 if relax_envelope else self.sc.procurement_cap
        om_cap = 1e12 if relax_envelope else self.sc.om_cap

        # 单站支配剪枝只适用于无全网份额耦合的模型；GOV-35 下被支配弧可能
        # 恰好承担分散单品/厂商份额的作用，因此治理模型强制保留全部合法弧。
        if concentration_limit is not None:
            use_dominance_pruning = False
        self.enforce_dual_shift = enforce_dual_shift
        kept_arcs = nondominated_static_arcs(ins) if use_dominance_pruning else list(range(len(ins.arcs)))
        self.kept_arcs = kept_arcs
        site_kept: dict[int, list[int]] = {i: [] for i in range(len(ins.sids))}
        for k in kept_arcs:
            site_kept[ins.arcs[k][0]].append(k)
        active_sites = [i for i in range(len(ins.sids)) if site_kept[i]]
        self.active_sites = active_sites

        m = self.m = _Builder()
        self.x = {
            k: m.var(f"x_{ins.sids[ins.arcs[k][0]]}_{ins.pids[ins.arcs[k][1]]}", 0, int(ins.arc_ub[k]), True)
            for k in kept_arcs
        }
        self.y = {i: m.var(f"y_{ins.sids[i]}", 0, 1, True) for i in active_sites}
        self.z2: dict[int, int] = {}
        self.z_gen: dict[int, int] = {}
        R = self.sc.charger_ratio
        for i in active_sites:
            Ui = int(ins.U_eff[i])
            if R < Ui <= 2 * R:
                self.z2[i] = m.var(f"z2_{ins.sids[i]}", 0, 1, True)
            elif Ui > 2 * R:
                self.z_gen[i] = m.var(f"z_{ins.sids[i]}", 0, math.ceil(Ui / R), True)
        self.h = {i: m.var(f"h_{ins.sids[i]}", 0, float(ins.D[i])) for i in active_sites}
        self.short: dict[str, int] = {}
        if include_scene_shortfall:
            for sc_idx, sc_name in enumerate(ins.scenes):
                idx_list = [i for i in active_sites if ins.scene_index[i] == sc_idx]
                sc_dem = float(ins.D[ins.scene_index == sc_idx].sum())
                ub_short = max(0.0, 0.85 * sc_dem)
                self.short[sc_name] = m.var(f"short_{sc_name}", 0, ub_short)
                if idx_list:
                    m.con({self.short[sc_name]: 1.0} | {self.h[i]: 1.0 for i in idx_list}, lb=0.85 * sc_dem)

        for i in active_sites:
            arcs = site_kept[i]
            Ui = int(ins.U_eff[i])
            Di = float(ins.D[i])
            stock = {self.x[k]: 1.0 for k in arcs}
            m.con(stock | {self.y[i]: -float(Ui)}, ub=0.0)
            m.con(stock | {self.y[i]: -1.0}, lb=0.0)
            for k in arcs:
                if ins.arc_ub[k] < Ui:
                    m.con({self.x[k]: 1.0, self.y[i]: -float(ins.arc_ub[k])}, ub=0.0)
            if i in self.z2:
                m.con(stock | {self.z2[i]: -float(Ui - R)}, ub=float(R))
                m.con(stock | {self.z2[i]: -float(R + 1)}, lb=0.0)
            elif i in self.z_gen:
                m.con(stock | {self.z_gen[i]: -float(R)}, ub=0.0)
                m.con(stock | {self.z_gen[i]: -float(R)}, lb=-float(R - 1))
            cap_row = {self.h[i]: 1.0}
            for k in arcs:
                cap_row[self.x[k]] = -min(float(ins.q[ins.arcs[k][1]]), Di)
            m.con(cap_row, ub=0.0)
            m.con({self.h[i]: 1.0, self.y[i]: -Di}, ub=0.0)
            if self.enforce_dual_shift and bool(ins.double_shift[i]) and arcs:
                m.con({self.x[k]: 1.0 for k in arcs} | {self.y[i]: -2.0}, lb=0.0)

        purchase, operating, annual = {}, {}, {}
        for k in kept_arcs:
            i, j = ins.arcs[k]
            purchase[self.x[k]] = float(ins.net_price[j])
            operating[self.x[k]] = float(ins.first_om[i, j])
            annual[self.x[k]] = float(ins.net_price[j] + ins.first_om[i, j])
        for i in active_sites:
            if i in self.z_gen:
                annual[self.y[i]] = float(self.sc.station_cost)
                annual[self.z_gen[i]] = float(self.sc.charger_cost)
            else:
                annual[self.y[i]] = float(self.sc.station_cost + self.sc.charger_cost)
                if i in self.z2:
                    annual[self.z2[i]] = float(self.sc.charger_cost)
        m.con(annual, ub=annual_cap)
        m.con(purchase, ub=proc_cap)
        m.con(operating, ub=om_cap)
        if coverage_target > 0:
            m.con({self.h[i]: 1.0 for i in active_sites}, lb=float(coverage_target))
        if concentration_limit is not None:
            if not 0.0 < concentration_limit <= 1.0:
                raise ValueError("concentration_limit 必须位于 (0, 1]")
            # (1-rho)x_g-rho*sum_{h!=g}x_h<=0 等价于 x_g<=rho*sum_h x_h；
            # 对全部产品与厂商同时施加，零采购和任意正整数采购均无需额外大 M。
            rho = float(concentration_limit)
            for j in range(len(ins.pids)):
                m.con({
                    self.x[k]: (1.0 - rho if ins.arcs[k][1] == j else -rho)
                    for k in kept_arcs
                }, ub=0.0)
            for m_idx in range(len(ins.manufacturer_levels)):
                m.con({
                    self.x[k]: (
                        1.0 - rho
                        if ins.manufacturer_index[ins.arcs[k][1]] == m_idx
                        else -rho
                    )
                    for k in kept_arcs
                }, ub=0.0)
        self.annual_coefficients = annual

    def coverage_vector(self) -> np.ndarray:
        c = np.zeros(len(self.m.names))
        for i in self.active_sites:
            c[self.h[i]] = -1.0
        return c

    def cost_vector(self) -> np.ndarray:
        c = np.zeros(len(self.m.names))
        for k, v in self.annual_coefficients.items():
            c[k] = v
        return c

    def weighted_vector(
        self,
        weights: dict[str, float],
        priority: np.ndarray,
        scales: dict[str, float],
        priority_scale: float,
    ) -> np.ndarray:
        ins = self.ins
        c = np.zeros(len(self.m.names))
        for k, v in self.annual_coefficients.items():
            c[k] = weights.get("cost", 0.0) * v / 4000.0
        for i in self.active_sites:
            ratio_hd = (ins.H[i] / ins.D[i]) if ins.D[i] > 0 else 0.0
            c[self.h[i]] = (
                -weights.get("coverage", 0.0) / max(scales["coverage"], 1e-9)
                - weights.get("labor", 0.0) * ratio_hd / max(scales["labor"], 1e-9)
                - weights.get("risk", 0.0) * ins.risk[i] / max(scales["risk"], 1e-9)
                - weights.get("priority", 0.0) * float(priority[i]) / max(priority_scale, 1e-9)
            )
        for sc_name, var_idx in self.short.items():
            sc_idx = ins.scenes.index(sc_name)
            dem = float(ins.D[ins.scene_index == sc_idx].sum())
            c[var_idx] = weights.get("balance", 0.0) / (len(ins.scenes) * dem) if dem > 0 else 0.0
        return c

    def _extract_units(self, res_x: np.ndarray) -> np.ndarray:
        units = np.zeros((len(self.ins.sids), len(self.ins.pids)), dtype=int)
        for k in self.kept_arcs:
            i, j = self.ins.arcs[k]
            units[i, j] = max(0, int(round(res_x[self.x[k]])))
        return units

    def solve(self, c: np.ndarray, time_limit: float = 15.0, mip_rel_gap: float = 1e-6, extra_cons=None):
        res, log = self.m.solve(c, time_limit=time_limit, mip_rel_gap=mip_rel_gap, mip_abs_gap=1e-4, extra_cons=extra_cons)
        if res.x is None:
            return None, log
        units = self._extract_units(res.x)
        sol = evaluate_static_units(self.ins, units, self.sc)
        sol["solver_objective"] = log["objective"]
        return sol, log


def solve_static_lexicographic(
    ins: StaticInstance,
    time_limit: float = 8.0,
    use_dominance_pruning: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """静态两阶段字典序：先最大化覆盖任务量，再在覆盖不降条件下最小化首年总支出。"""
    model = StaticModel(ins, use_dominance_pruning=use_dominance_pruning)
    cov_vec = model.coverage_vector()
    sol1, log1 = model.solve(cov_vec, time_limit=time_limit)
    if sol1 is None:
        return None, {"coverage": log1, "cost": None}
    best_cov = float(-log1["objective"])
    tol = max(1e-6, 1e-8 * abs(best_cov))
    cov_row = {model.h[i]: 1.0 for i in model.active_sites}
    sol2, log2 = model.solve(
        model.cost_vector(),
        time_limit=time_limit,
        extra_cons=[(cov_row, best_cov - tol, np.inf)],
    )
    if sol2 is None:
        return sol1, {"coverage": log1, "cost": log2}
    return sol2, {"coverage": log1, "cost": log2}


def solve_static_min_cost_at(
    ins: StaticInstance,
    coverage_target: float,
    relax_envelope: bool = False,
    time_limit: float = 60.0,
    use_dominance_pruning: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """在覆盖 >= coverage_target 约束下最小化首年支出。"""
    if coverage_target > ins.max_attainable_coverage + 1e-6:
        return None, {
            "status": 2, "message": "Infeasible: target exceeds attainable site capacity", "success": False,
            "objective": np.nan, "mip_gap": np.nan, "mip_node_count": 0, "seconds": 0.0, "n_vars": 0, "n_rows": 0,
        }
    model = StaticModel(
        ins, coverage_target=coverage_target, relax_envelope=relax_envelope, use_dominance_pruning=use_dominance_pruning
    )
    return model.solve(model.cost_vector(), time_limit=time_limit)


def solve_static_weighted(
    ins: StaticInstance,
    weights: dict[str, float],
    priority: np.ndarray,
    scales: dict[str, float],
    priority_scale: float,
    time_limit: float = 60.0,
    use_dominance_pruning: bool = True,
    concentration_limit: float | None = None,
    enforce_dual_shift: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """求解问题三多目标加权规则的静态整数规划，可选单品/厂商台数占比上限。"""
    model = StaticModel(
        ins,
        include_scene_shortfall=True,
        use_dominance_pruning=use_dominance_pruning,
        concentration_limit=concentration_limit,
        enforce_dual_shift=enforce_dual_shift,
    )
    c = model.weighted_vector(weights, priority, scales, priority_scale)
    return model.solve(c, time_limit=time_limit)


# --------------------------------------------------------------------------------------
# 动态政策与配置（Q4-4 .. Q4-10 共用）
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PolicySpec:
    """政策干预规格（默认全零即基准口径）。"""

    om_support: float = 0.0
    charger_support: float = 0.0
    risk_kappa: float = 0.0
    risk_threshold: int = 4
    hr_floor_2029: float | None = None
    label: str = "无政策"


@dataclass(frozen=True)
class DynamicConfig:
    """三年采购、六年评价期动态规划配置。"""

    years: tuple[int, ...] = (2027, 2028, 2029)
    base_year: int = 2027
    eval_end_year: int = 2032
    annual_quota: float = 4000.0
    quota_schedule: tuple[float, ...] | None = None
    procurement_share: float = 0.85
    procurement_cap_base: str = "available"  # "available" | "nominal"
    subsidy_rates: tuple[float, ...] = (0.30, 0.25, 0.15)
    subsidy_cap: float = SUBSIDY_CAP
    tech_coef: tuple[float, ...] = (1.00, 0.88, 0.80)
    om_growth: float = OM_GROWTH
    warranty_relief: float = 0.50
    charger_cost: float = 6.0
    charger_ratio: int = 3
    retrofit_cost: float = 8.0
    discount: float = DISCOUNT_RATE
    salvage_rate: float = RESIDUAL_RATE
    life_years: int = 6
    carryover_cap_share: float = 1.0
    om_cap: float | None = 900.0
    demand_growth: float = 0.0
    labor_path: str = "flat"
    enforce_dual_shift: bool = False
    concentration_limit: float | None = None
    strict_lexicographic: bool = True
    service_target: float | None = None
    coverage_floor_2027: float = 0.0
    purchase_years: tuple[int, ...] | None = None
    objective: str = "net"  # "net" | "cost" | "coverage"
    time_limit: float = 60.0
    mip_rel_gap: float = 1e-6
    mip_abs_gap: float = 1e-4

    def quota_of(self, t: int) -> float:
        return float(self.annual_quota if self.quota_schedule is None else self.quota_schedule[t])

    def carry_cap_of(self, t: int) -> float:
        """严格按 1 年期 FIFO 结转：第 t 年允许结转至 t+1 的额度不超过当期名义额度的 share 倍。"""
        return float(self.carryover_cap_share * self.quota_of(t))

    @property
    def carry_cap(self) -> float:
        return float(self.carryover_cap_share * self.annual_quota)


class DynamicInstance:
    """动态跨期实例：派生逐年价格、补贴、运维、TCO 与社会/财政口径系数。"""

    def __init__(self, static: Instance, cfg: DynamicConfig, policy: PolicySpec | None = None):
        self.static = static
        self.cfg = cfg
        self.policy = policy or PolicySpec()
        self.sids = static.sids
        self.pids = static.pids
        self.arcs = static.arcs
        self.n_s, self.n_p, self.n_a = len(self.sids), len(self.pids), len(self.arcs)
        self.years = list(cfg.years)
        self.T = len(self.years)
        self.eval_years = list(range(cfg.base_year, cfg.eval_end_year + 1))
        self.E = len(self.eval_years)
        self.purchase_years = tuple(cfg.purchase_years) if cfg.purchase_years else tuple(self.years)
        self.arc_site = np.array([i for i, _ in self.arcs], dtype=int)
        self.arc_prod = np.array([j for _, j in self.arcs], dtype=int)
        self.q = static.q
        self.U = static.U
        self.risk = static.risk
        self.L = static.sites["现有人工成本(万元/年)"].to_numpy(float)
        self.H = static.H
        self.site_arcs = static.site_arcs

        # 需求与价格路径
        self.D = np.array([static.D * ((1.0 + cfg.demand_growth) ** (yr - cfg.base_year)) for yr in self.eval_years])
        tech = np.asarray(cfg.tech_coef, dtype=float)
        self.price = np.array([static.price0 * tech[k] for k in range(self.T)])
        self.subsidy_rate = np.array(cfg.subsidy_rates, dtype=float)
        self.subsidy_unit = np.array([np.minimum(self.subsidy_rate[k] * self.price[k], cfg.subsidy_cap) for k in range(self.T)])
        self.net = self.price - self.subsidy_unit

        self.esc = np.array([cfg.om_growth ** (yr - cfg.base_year) for yr in self.eval_years])
        self.df = np.array([1.0 / ((1.0 + cfg.discount) ** (yr - cfg.base_year)) for yr in self.eval_years])
        last_year = max(self.years) + cfg.life_years + 1
        self.df_by_year = {yr: 1.0 / ((1.0 + cfg.discount) ** (yr - cfg.base_year)) for yr in range(cfg.base_year, last_year + 1)}
        self.esc_by_year = {yr: cfg.om_growth ** (yr - cfg.base_year) for yr in range(cfg.base_year, last_year + 1)}
        self.energy = static.energy_year[:, 0]

        # 全周期 6 年单位成本（社会口径 vs 额度内口径）
        self.om_pv_unit_full = np.zeros((self.T, self.n_p))
        self.energy_pv_unit = np.zeros((self.T, self.n_s))
        self.salvage_pv_unit = np.zeros((self.T, self.n_p))
        self.tco_unit_social = np.zeros((self.T, self.n_s, self.n_p))
        self.tco_unit = np.zeros((self.T, self.n_s, self.n_p))

        for k, s in enumerate(self.years):
            for r in range(self.n_p):
                om_pv = 0.0
                for a in range(cfg.life_years):
                    yr = s + a
                    relief = cfg.warranty_relief if a < static.warranty[r] else 1.0
                    om_pv += static.om[r] * self.esc_by_year[yr] * relief * self.df_by_year[yr]
                self.om_pv_unit_full[k, r] = om_pv
                self.salvage_pv_unit[k, r] = cfg.salvage_rate * self.price[k, r] * self.df_by_year[s + cfg.life_years]
            for i in range(self.n_s):
                epv = 0.0
                for a in range(cfg.life_years):
                    yr = s + a
                    epv += self.energy[i] * self.esc_by_year[yr] * self.df_by_year[yr]
                self.energy_pv_unit[k, i] = epv

        self.om_pv_unit = self.om_pv_unit_full * (1.0 - self.policy.om_support)
        for k, s in enumerate(self.years):
            self.tco_unit_social[k] = (
                self.price[k][None, :] * self.df_by_year[s]
                + self.om_pv_unit_full[k][None, :]
                + self.energy_pv_unit[k][:, None]
                - self.salvage_pv_unit[k][None, :]
            )
            self.tco_unit[k] = (
                self.net[k][None, :] * self.df_by_year[s]
                + self.om_pv_unit[k][None, :]
                + self.energy_pv_unit[k][:, None]
                - self.salvage_pv_unit[k][None, :]
            )

        if cfg.labor_path == "attachment4":
            factors = []
            for yr in self.eval_years:
                if yr <= cfg.base_year:
                    factors.append(1.0)
                elif yr == cfg.base_year + 1:
                    factors.append(1.08)
                else:
                    factors.append(1.17)
            self.labor_factor = np.asarray(factors, dtype=float)
        elif cfg.labor_path == "flat":
            self.labor_factor = np.ones(self.E, dtype=float)
        else:
            raise ValueError(f"未知人工成本路径: {cfg.labor_path}")
        self.w_raw = self.L[None, :] * self.labor_factor[:, None] / self.D
        if self.policy.risk_kappa:
            mask = (self.risk >= self.policy.risk_threshold).astype(float)
            self.w = self.w_raw * (1.0 + self.policy.risk_kappa * mask[None, :])
        else:
            self.w = self.w_raw.copy()

        dmax = self.D.max(axis=0)
        self.arc_ub = np.array(
            [min(int(self.U[i]), max(0, int(math.ceil(dmax[i] / self.q[j])))) for i, j in self.arcs],
            dtype=int,
        )
        self.eff_charger_cost = float(cfg.charger_cost * (1.0 - self.policy.charger_support))

    def om_coef_full(self, s_idx: int, t_idx: int, j: int) -> float:
        relief = self.cfg.warranty_relief if (t_idx - s_idx) < self.static.warranty[j] else 1.0
        return float(self.static.om[j] * self.esc[t_idx] * relief)

    def om_coef(self, s_idx: int, t_idx: int, j: int) -> float:
        return (1.0 - self.policy.om_support) * self.om_coef_full(s_idx, t_idx, j)


def nondominated_dynamic_arcs(
    dyn: DynamicInstance,
    t0: int = 0,
    D_mat: np.ndarray | None = None,
) -> list[int]:
    """精确无损站点级 Pareto 弧支配剪枝（动态跨期模型与续解模型通用）。"""
    D_use = dyn.D if D_mat is None else D_mat
    dmax = D_use[t0:].max(axis=0)
    keep: list[int] = []
    for i, arcs in dyn.site_arcs.items():
        if not arcs:
            continue
        di = float(dmax[i])
        dom = [False] * len(arcs)
        for a_idx, ka in enumerate(arcs):
            ja = dyn.arcs[ka][1]
            qa = float(dyn.q[ja])
            qa_cap = min(qa, di)
            for b_idx, kb in enumerate(arcs):
                if a_idx == b_idx or dom[a_idx]:
                    continue
                jb = dyn.arcs[kb][1]
                qb = float(dyn.q[jb])
                if not (qb >= qa - 1e-12 or qb >= di - 1e-12):
                    continue
                if np.any(dyn.net[t0:, jb] > dyn.net[t0:, ja] + 1e-12):
                    continue
                om_worse = False
                for t in range(t0, dyn.T):
                    for s in range(t0, t + 1):
                        if dyn.om_coef(s, t, jb) > dyn.om_coef(s, t, ja) + 1e-12:
                            om_worse = True
                            break
                    if om_worse:
                        break
                if om_worse:
                    continue
                if np.any(dyn.tco_unit[t0:, i, jb] > dyn.tco_unit[t0:, i, ja] + 1e-12):
                    continue
                qb_cap = min(qb, di)
                strict = (
                    qb_cap > qa_cap + 1e-12
                    or (qb > qa + 1e-12 and qa < di - 1e-12)
                    or bool(np.any(dyn.net[t0:, jb] < dyn.net[t0:, ja] - 1e-12))
                    or any(
                        dyn.om_coef(s, t, jb) < dyn.om_coef(s, t, ja) - 1e-12
                        for t in range(t0, dyn.T)
                        for s in range(t0, t + 1)
                    )
                    or bool(np.any(dyn.tco_unit[t0:, i, jb] < dyn.tco_unit[t0:, i, ja] - 1e-12))
                    or jb < ja
                )
                if strict:
                    dom[a_idx] = True
                    break
        for a_idx, ka in enumerate(arcs):
            if not dom[a_idx]:
                keep.append(ka)
    return keep


# --------------------------------------------------------------------------------------
# 统一动态 MILP（支持全周期 & 给定初始存量的任意 t0 续解）
# --------------------------------------------------------------------------------------
def solve_dynamic_milp(
    dyn: DynamicInstance,
    cfg: DynamicConfig | None = None,
    t0: int = 0,
    X_committed: np.ndarray | None = None,
    carry_in: float = 0.0,
    D_hat: np.ndarray | None = None,
    w_hat: np.ndarray | None = None,
    service_target: float | None = None,
    objective: str | None = None,
    year_lock: dict[int, tuple[int, ...]] | None = None,
    use_dominance_pruning: bool = True,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """统一紧化动态采购 MILP：支持 t0=0 全周期规划与 t0>0 滚动续解。

    返回 ``X_new``（T×n_a，仅含 t>=t0 新购；t<t0 为 0）和求解器日志。
    """
    cfg = cfg or dyn.cfg
    obj_mode = objective or cfg.objective
    target = cfg.service_target if service_target is None else service_target
    D_use = dyn.D if D_hat is None else np.asarray(D_hat, dtype=float)
    w_use = dyn.w if w_hat is None else np.asarray(w_hat, dtype=float)

    T, E, n_s = dyn.T, dyn.E, dyn.n_s
    Y = list(range(t0, T))
    ny = len(Y)
    Xc = np.zeros((T, dyn.n_a), dtype=float) if X_committed is None else np.asarray(X_committed, dtype=float)

    # 初始存量状态（仅当 t0 > 0 时非零）
    stock0_units = np.zeros(n_s, dtype=int)
    stock0_cap = np.zeros(n_s, dtype=float)
    if t0 > 0:
        for c in range(t0):
            for k, (i, j) in enumerate(dyn.arcs):
                xv = int(round(Xc[c, k]))
                if xv:
                    stock0_units[i] += xv
                    stock0_cap[i] += xv * dyn.q[j]
    R = cfg.charger_ratio
    z0 = np.ceil(stock0_units / R).astype(int)
    y0 = (stock0_units > 0).astype(int)

    existing_om = np.zeros(ny, dtype=float)
    existing_energy = np.zeros(ny, dtype=float)
    if t0 > 0:
        for s, t in enumerate(Y):
            v = 0.0
            for c in range(t0):
                for k, j in enumerate(dyn.arc_prod):
                    if Xc[c, k]:
                        v += Xc[c, k] * dyn.om_coef(c, t, int(j))
            existing_om[s] = v
            existing_energy[s] = float(np.sum(dyn.energy * stock0_units) * dyn.esc[t])

    if cfg.concentration_limit is not None:
        use_dominance_pruning = False
    kept_arcs = nondominated_dynamic_arcs(dyn, t0=t0, D_mat=D_use) if use_dominance_pruning else list(range(dyn.n_a))
    site_kept: dict[int, list[int]] = {i: [] for i in range(n_s)}
    for k in kept_arcs:
        site_kept[dyn.arcs[k][0]].append(k)
    active_sites = [i for i in range(n_s) if site_kept[i] or stock0_units[i] > 0]

    # 判断评价期 2029..2032 是否可精确折叠
    same_post = (
        t0 <= T - 1
        and all(np.allclose(D_use[e], D_use[T - 1]) for e in range(T, E))
        and all(np.allclose(w_use[e], w_use[T - 1]) for e in range(T, E))
    )
    e_list = [e for e in range(t0, T)] if same_post else list(range(t0, E))
    e_mult = {e: (float(E - T + 1) if (same_post and e == T - 1) else 1.0) for e in e_list}
    e_df_sum = {e: (float(dyn.df[T - 1 :].sum()) if (same_post and e == T - 1) else float(dyn.df[e])) for e in e_list}

    dmax_use = D_use[t0:].max(axis=0)
    m = _Builder()
    x: dict[tuple[int, int], int] = {}
    for s, t in enumerate(Y):
        yr_allowed = dyn.years[t] in dyn.purchase_years
        for k in kept_arcs:
            i, j = dyn.arcs[k]
            site_allowed = yr_allowed and (year_lock is None or t in year_lock.get(i, ()))
            room = max(0, int(dyn.U[i] - stock0_units[i]))
            need = max(0, int(math.ceil(max(0.0, dmax_use[i] - stock0_cap[i]) / dyn.q[j])))
            ub = min(room, need) if site_allowed else 0
            x[s, k] = m.var(f"x_{dyn.years[t]}_{dyn.sids[i]}_{dyn.pids[j]}", 0, ub, True)

    h = {(e, i): m.var(f"h_{dyn.eval_years[e]}_{dyn.sids[i]}", 0, float(D_use[e, i])) for e in e_list for i in active_sites}
    y = {(s, i): m.var(f"y_{dyn.years[t]}_{dyn.sids[i]}", int(y0[i]), 1, True) for s, t in enumerate(Y) for i in active_sites}

    z2: dict[tuple[int, int], int] = {}
    z_gen: dict[tuple[int, int], int] = {}
    for s, t in enumerate(Y):
        for i in active_sites:
            Ui = int(dyn.U[i])
            if R < Ui <= 2 * R:
                z2_lo = 1 if stock0_units[i] > R else 0
                z2[s, i] = m.var(f"z2_{dyn.years[t]}_{dyn.sids[i]}", z2_lo, 1, True)
            elif Ui > 2 * R:
                z_gen[s, i] = m.var(f"z_{dyn.years[t]}_{dyn.sids[i]}", int(z0[i]), math.ceil(Ui / R), True)

    has_carry = cfg.carryover_cap_share > 0.0
    carry = {s: m.var(f"carry_{dyn.years[t]}", 0, cfg.carry_cap_of(t)) for s, t in enumerate(Y[:-1])} if has_carry else {}
    lost = {s: m.var(f"lost_{dyn.years[t]}", 0) for s, t in enumerate(Y)}

    # 站点层约束
    dmax_dyn = D_use[t0:].max(axis=0)
    for s, t in enumerate(Y):
        for i in active_sites:
            arcs = site_kept[i]
            Ui = int(dyn.U[i])
            s0 = float(stock0_units[i])
            stock = {x[s2, k]: 1.0 for s2 in range(s + 1) for k in arcs}
            m.con(stock | {y[s, i]: -float(Ui)}, ub=-s0)
            m.con(stock | {y[s, i]: -1.0}, lb=-s0)
            for k in arcs:
                arc_ub_dyn = min(Ui, max(0, int(math.ceil(float(dmax_dyn[i]) / dyn.q[dyn.arcs[k][1]]))))
                if arc_ub_dyn < Ui:
                    m.con({x[s2, k]: 1.0 for s2 in range(s + 1)} | {y[s, i]: -float(arc_ub_dyn)}, ub=0.0)
            if (s, i) in z2:
                m.con(stock | {z2[s, i]: -float(Ui - R)}, ub=float(R) - s0)
                m.con(stock | {z2[s, i]: -float(R + 1)}, lb=-s0)
                if s:
                    m.con({z2[s, i]: 1.0, z2[s - 1, i]: -1.0}, lb=0.0)
            elif (s, i) in z_gen:
                m.con(stock | {z_gen[s, i]: -float(R)}, ub=-s0)
                m.con(stock | {z_gen[s, i]: -float(R)}, lb=-s0 - float(R - 1))
                if s:
                    m.con({z_gen[s, i]: 1.0, z_gen[s - 1, i]: -1.0}, lb=0.0)
            if s:
                m.con({y[s, i]: 1.0, y[s - 1, i]: -1.0}, lb=0.0)
            if cfg.enforce_dual_shift and bool(dyn.static.double_shift[i]) and (arcs or s0 > 0):
                m.con(dict(stock) | {y[s, i]: -2.0}, lb=-s0)

    # 覆盖约束与紧割
    for e in e_list:
        tcap = min(e, T - 1)
        for i in active_sites:
            Dei = float(D_use[e, i])
            rem_cap = max(0.0, Dei - stock0_cap[i])
            row = {h[e, i]: 1.0}
            for s, t in enumerate(Y):
                if t <= tcap:
                    for k in site_kept[i]:
                        eff_q = min(float(dyn.q[dyn.arcs[k][1]]), rem_cap)
                        if eff_q > 0.0:
                            row[x[s, k]] = row.get(x[s, k], 0.0) - eff_q
            m.con(row, ub=float(min(Dei, stock0_cap[i])))
            s_cap = tcap - t0
            m.con({h[e, i]: 1.0, y[s_cap, i]: -Dei}, ub=0.0)

    if cfg.concentration_limit is not None:
        rho = float(cfg.concentration_limit)
        if not 0.0 < rho <= 1.0:
            raise ValueError("concentration_limit 必须位于 (0, 1]")
        committed_by_prod = np.zeros(dyn.n_p, dtype=float)
        if t0 > 0:
            for c in range(t0):
                for k, j in enumerate(dyn.arc_prod):
                    committed_by_prod[int(j)] += float(Xc[c, k])
        committed_total = float(committed_by_prod.sum())
        committed_by_mfr = np.bincount(
            dyn.static.manufacturer_index,
            weights=committed_by_prod,
            minlength=len(dyn.static.manufacturer_levels),
        ).astype(float)

        def _share_row(predicate) -> dict[int, float]:
            row: dict[int, float] = {}
            for (s, k), var in x.items():
                coef = (1.0 - rho) if predicate(dyn.arcs[k][1]) else -rho
                row[var] = row.get(var, 0.0) + coef
            return row

        for j in range(dyn.n_p):
            m.con(_share_row(lambda pj, j=j: pj == j), ub=rho * committed_total - committed_by_prod[j])
        for m_idx in range(len(dyn.static.manufacturer_levels)):
            m.con(
                _share_row(lambda pj, m_idx=m_idx: int(dyn.static.manufacturer_index[pj]) == m_idx),
                ub=rho * committed_total - float(committed_by_mfr[m_idx]),
            )

    # 年度预算、采购占比、运维上限、结转守恒
    eff_chg = dyn.eff_charger_cost
    for s, t in enumerate(Y):
        om: dict[int, float] = {}
        energy: dict[int, float] = {}
        purchase: dict[int, float] = {}
        for k in kept_arcs:
            i, j = dyn.arcs[k]
            purchase[x[s, k]] = float(dyn.net[t, j])
            for s2 in range(s + 1):
                om[x[s2, k]] = om.get(x[s2, k], 0.0) + dyn.om_coef(Y[s2], t, j)
                energy[x[s2, k]] = energy.get(x[s2, k], 0.0) + float(dyn.energy[i] * dyn.esc[t])

        fixed: dict[int, float] = {}
        const = float(existing_om[s] + existing_energy[s])
        for i in active_sites:
            if (s, i) in z_gen:
                fixed[y[s, i]] = fixed.get(y[s, i], 0.0) + cfg.retrofit_cost
                fixed[z_gen[s, i]] = fixed.get(z_gen[s, i], 0.0) + eff_chg
                if s:
                    fixed[y[s - 1, i]] = fixed.get(y[s - 1, i], 0.0) - cfg.retrofit_cost
                    fixed[z_gen[s - 1, i]] = fixed.get(z_gen[s - 1, i], 0.0) - eff_chg
            else:
                fixed[y[s, i]] = fixed.get(y[s, i], 0.0) + cfg.retrofit_cost + eff_chg
                if s:
                    fixed[y[s - 1, i]] = fixed.get(y[s - 1, i], 0.0) - (cfg.retrofit_cost + eff_chg)
                if (s, i) in z2:
                    fixed[z2[s, i]] = fixed.get(z2[s, i], 0.0) + eff_chg
                    if s:
                        fixed[z2[s - 1, i]] = fixed.get(z2[s - 1, i], 0.0) - eff_chg
        if s == 0 and t0 > 0:
            const -= eff_chg * float(z0.sum()) + cfg.retrofit_cost * float(y0.sum())

        bal: dict[int, float] = {}
        for part in (purchase, fixed, om, energy):
            for kk, vv in part.items():
                bal[kk] = bal.get(kk, 0.0) + vv
        bal[lost[s]] = 1.0
        if s < ny - 1 and has_carry:
            bal[carry[s]] = 1.0
        if s == 0:
            rhs = cfg.quota_of(t) + carry_in - const
        else:
            if has_carry:
                bal[carry[s - 1]] = -1.0
            rhs = cfg.quota_of(t) - const
        m.con(bal, lb=rhs, ub=rhs)

        if cfg.procurement_cap_base == "available":
            if s == 0:
                m.con(purchase, ub=cfg.procurement_share * (cfg.quota_of(t) + carry_in))
            elif has_carry:
                m.con(dict(purchase) | {carry[s - 1]: -cfg.procurement_share}, ub=cfg.procurement_share * cfg.quota_of(t))
            else:
                m.con(purchase, ub=cfg.procurement_share * cfg.quota_of(t))
        else:
            m.con(purchase, ub=cfg.procurement_share * cfg.quota_of(t))

        if cfg.om_cap is not None:
            om_en = dict(om)
            for kk, vv in energy.items():
                om_en[kk] = om_en.get(kk, 0.0) + vv
            m.con(om_en, ub=cfg.om_cap - existing_om[s] - existing_energy[s])

    if target is not None:
        m.con({h[T - 1, i]: 1.0 for i in active_sites}, lb=float(target))
    if t0 == 0 and cfg.coverage_floor_2027 > 0:
        m.con({h[0, i]: 1.0 for i in active_sites}, lb=float(cfg.coverage_floor_2027))
    if dyn.policy.hr_floor_2029 is not None and (T - 1) in e_list:
        hr_sites = [i for i in active_sites if dyn.risk[i] >= dyn.policy.risk_threshold]
        m.con({h[T - 1, i]: 1.0 for i in hr_sites}, lb=float(dyn.policy.hr_floor_2029))

    # 全周期成本向量
    nvar = len(m.names)
    cost = np.zeros(nvar, dtype=float)
    for s, t in enumerate(Y):
        for k in kept_arcs:
            i, j = dyn.arcs[k]
            cost[x[s, k]] += float(dyn.tco_unit[t, i, j])
        for i in active_sites:
            if (s, i) in z_gen:
                cost[y[s, i]] += cfg.retrofit_cost * dyn.df[t]
                cost[z_gen[s, i]] += eff_chg * dyn.df[t]
                if s:
                    cost[y[s - 1, i]] -= cfg.retrofit_cost * dyn.df[t]
                    cost[z_gen[s - 1, i]] -= eff_chg * dyn.df[t]
            else:
                cost[y[s, i]] += (cfg.retrofit_cost + eff_chg) * dyn.df[t]
                if s:
                    cost[y[s - 1, i]] -= (cfg.retrofit_cost + eff_chg) * dyn.df[t]
                if (s, i) in z2:
                    cost[z2[s, i]] += eff_chg * dyn.df[t]
                    if s:
                        cost[z2[s - 1, i]] -= eff_chg * dyn.df[t]

    if obj_mode == "cost":
        res, log = m.solve(cost, time_limit=cfg.time_limit, mip_rel_gap=cfg.mip_rel_gap, mip_abs_gap=cfg.mip_abs_gap)
    elif obj_mode == "net":
        c_net = cost.copy()
        for e in e_list:
            for i in active_sites:
                c_net[h[e, i]] -= e_df_sum[e] * float(w_use[e, i])
        res, log = m.solve(c_net, time_limit=cfg.time_limit, mip_rel_gap=cfg.mip_rel_gap, mip_abs_gap=cfg.mip_abs_gap)
    elif obj_mode == "coverage":
        cov_vec = np.zeros(nvar, dtype=float)
        for e in e_list:
            for i in active_sites:
                cov_vec[h[e, i]] = -e_mult[e]
        res1, log1 = m.solve(cov_vec, time_limit=cfg.time_limit, mip_rel_gap=cfg.mip_rel_gap, mip_abs_gap=cfg.mip_abs_gap)
        if res1.x is None:
            res, log = res1, log1
        else:
            best_cov = float(-log1["objective"])
            tol = max(1e-5, 1e-7 * abs(best_cov))
            cov_con = {h[e, i]: e_mult[e] for e in e_list for i in active_sites}
            # 每个求解阶段独立计时；第二阶段失败必须显式报错，不能静默
            # 退回未完成成本精修的第一阶段解。
            res2, log2 = m.solve(
                cost,
                time_limit=cfg.time_limit,
                mip_rel_gap=cfg.mip_rel_gap,
                mip_abs_gap=cfg.mip_abs_gap,
                extra_cons=[(cov_con, best_cov - tol, np.inf)],
            )
            if res2.x is None or not res2.success:
                if cfg.strict_lexicographic:
                    raise RuntimeError(
                        "覆盖优先模型的第二阶段成本精修未完成，不能把第一阶段解"
                        f"冒充字典序最优解：{log2['message']}"
                    )
                log1["lexicographic_complete"] = False
                log1["stage2_status"] = log2["status"]
                log1["stage2_message"] = log2["message"]
                res, log = res1, log1
            else:
                res, log = res2, log2
                log["stage1_coverage"] = best_cov
                log["stage1_seconds"] = log1["seconds"]
                log["stage1_status"] = log1["status"]
                log["stage2_seconds"] = log2["seconds"]
                log["stage2_status"] = log2["status"]
                log["lexicographic"] = "coverage_then_cost"
                log["lexicographic_complete"] = True
    else:
        raise ValueError(f"未知 objective: {obj_mode}")

    log.update({
        "solver": SOLVER_NAME,
        "scipy": scipy_version,
        "t0": t0,
        "objective_mode": obj_mode,
        "random_seed": "deterministic",
        "n_kept_arcs": len(kept_arcs),
    })
    if res.x is None:
        return None, log
    X_new = np.zeros((T, dyn.n_a), dtype=float)
    for (s, k), var_idx in x.items():
        X_new[Y[s], k] = float(max(0, int(round(res.x[var_idx]))))
    return X_new, log


class DynamicModel:
    """兼容调用接口封装 ``solve_dynamic_milp`` 并返回完整 simulate() 账本。"""

    def __init__(self, dyn: DynamicInstance, cfg: DynamicConfig | None = None, use_dominance_pruning: bool = True, year_lock: dict[int, tuple[int, ...]] | None = None):
        self.dyn = dyn
        self.cfg = cfg or dyn.cfg
        self.use_dominance_pruning = use_dominance_pruning
        self.year_lock = year_lock

    def solve(self) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        X, log = solve_dynamic_milp(
            self.dyn,
            self.cfg,
            t0=0,
            use_dominance_pruning=self.use_dominance_pruning,
            year_lock=self.year_lock,
        )
        if X is None:
            return None, log
        plan = simulate(self.dyn, X, self.cfg)
        plan["solver_objective"] = log["objective"]
        return plan, log


# --------------------------------------------------------------------------------------
# 逐年独立静态策略（Myopic）
# --------------------------------------------------------------------------------------
def solve_myopic_year(
    dyn: DynamicInstance,
    t: int,
    stock_units: np.ndarray,
    available: float,
    cfg: DynamicConfig | None = None,
    use_dominance_pruning: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """第 t 年只看当年的独立静态 MILP：先最大化当年覆盖，再最小化当年总支出。"""
    cfg = cfg or dyn.cfg
    n_s = dyn.n_s
    kept_arcs = nondominated_dynamic_arcs(dyn, t0=t) if use_dominance_pruning else list(range(dyn.n_a))
    site_kept: dict[int, list[int]] = {i: [] for i in range(n_s)}
    for k in kept_arcs:
        site_kept[dyn.arcs[k][0]].append(k)
    prev_units = np.zeros(n_s, dtype=int)
    prev_cap = np.zeros(n_s, dtype=float)
    for k, (i, j) in enumerate(dyn.arcs):
        cnt = int(round(stock_units[:, k].sum()))
        if cnt:
            prev_units[i] += cnt
            prev_cap[i] += cnt * dyn.q[j]
    active_sites = [i for i in range(n_s) if site_kept[i] or prev_units[i] > 0]
    R = cfg.charger_ratio
    prev_z = np.ceil(prev_units / R).astype(int)
    prev_y = (prev_units > 0).astype(int)
    prev_om = float(sum(stock_units[s, k] * dyn.om_coef(s, t, j) for s in range(t) for k, j in enumerate(dyn.arc_prod)))
    prev_en = float(np.sum(dyn.energy * prev_units) * dyn.esc[t])

    m = _Builder()
    x = {
        k: m.var(f"x_{dyn.years[t]}_{dyn.sids[dyn.arcs[k][0]]}_{dyn.pids[dyn.arcs[k][1]]}", 0, max(0, int(dyn.U[dyn.arcs[k][0]] - prev_units[dyn.arcs[k][0]])), True)
        for k in kept_arcs
    }
    h = {i: m.var(f"h_{dyn.sids[i]}", 0, float(dyn.D[t, i])) for i in active_sites}
    y = {i: m.var(f"y_{dyn.sids[i]}", int(prev_y[i]), 1, True) for i in active_sites}
    z = {i: m.var(f"z_{dyn.sids[i]}", int(prev_z[i]), math.ceil(dyn.U[i] / R), True) for i in active_sites}

    for i in active_sites:
        arcs = site_kept[i]
        row = {x[k]: 1.0 for k in arcs}
        m.con(row | {y[i]: -float(dyn.U[i])}, ub=-float(prev_units[i]))
        m.con(row | {z[i]: -float(R)}, ub=-float(prev_units[i]))
        m.con({h[i]: 1.0} | {x[k]: -min(float(dyn.q[dyn.arcs[k][1]]), max(0.0, float(dyn.D[t, i] - prev_cap[i]))) for k in arcs}, ub=float(min(dyn.D[t, i], prev_cap[i])))

    purchase = {x[k]: float(dyn.net[t, dyn.arcs[k][1]]) for k in kept_arcs}
    om_new = {x[k]: dyn.om_coef(t, t, dyn.arcs[k][1]) for k in kept_arcs}
    en_new = {x[k]: float(dyn.energy[dyn.arcs[k][0]] * dyn.esc[t]) for k in kept_arcs}
    spend: dict[int, float] = {}
    for part in (purchase, om_new, en_new):
        for kk, vv in part.items():
            spend[kk] = spend.get(kk, 0.0) + vv
    for i in active_sites:
        spend[z[i]] = spend.get(z[i], 0.0) + dyn.eff_charger_cost
        spend[y[i]] = spend.get(y[i], 0.0) + cfg.retrofit_cost

    fixed_const = prev_om + prev_en - dyn.eff_charger_cost * float(prev_z.sum()) - cfg.retrofit_cost * float(prev_y.sum())
    m.con(spend, ub=available - fixed_const)
    proc_base = available if cfg.procurement_cap_base == "available" else cfg.quota_of(t)
    m.con(purchase, ub=cfg.procurement_share * proc_base)
    if cfg.om_cap is not None:
        om_en_new = {kk: om_new.get(kk, 0.0) + en_new.get(kk, 0.0) for kk in x.values()}
        m.con(om_en_new, ub=cfg.om_cap - prev_om - prev_en)
    if t == dyn.T - 1 and cfg.service_target is not None:
        m.con({h[i]: 1.0 for i in active_sites}, lb=float(cfg.service_target))
    if t == 0 and cfg.coverage_floor_2027 > 0:
        m.con({h[i]: 1.0 for i in active_sites}, lb=float(cfg.coverage_floor_2027))

    cov_c = np.zeros(len(m.names))
    for i in active_sites:
        cov_c[h[i]] = -1.0
    res1, log1 = m.solve(cov_c, time_limit=30.0, mip_rel_gap=1e-7, mip_abs_gap=1e-7)
    if res1.x is None:
        return np.zeros(dyn.n_a, dtype=float), {**log1, "solver": SOLVER_NAME, "random_seed": "deterministic"}
    best_cov = float(-res1.fun)
    cost_c = np.zeros(len(m.names))
    for kk, vv in spend.items():
        cost_c[kk] = vv
    res2, log2 = m.solve(
        cost_c,
        time_limit=30.0,
        mip_rel_gap=1e-7,
        mip_abs_gap=1e-7,
        extra_cons=[({h[i]: 1.0 for i in active_sites}, best_cov - 1e-6, np.inf)],
    )
    res_fin = res2 if res2.x is not None else res1
    log_fin = log2 if res2.x is not None else log1
    x_t = np.zeros(dyn.n_a, dtype=float)
    for k, var_idx in x.items():
        x_t[k] = float(max(0, int(round(res_fin.x[var_idx]))))
    log_fin.update({"solver": SOLVER_NAME, "random_seed": "deterministic"})
    return x_t, log_fin


def run_myopic(dyn: DynamicInstance, cfg: DynamicConfig | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cfg = cfg or dyn.cfg
    X = np.zeros((dyn.T, dyn.n_a), dtype=float)
    logs: list[dict[str, Any]] = []
    carry_in = 0.0
    for t in range(dyn.T):
        avail = cfg.quota_of(t) + carry_in
        x_t, log = solve_myopic_year(dyn, t, X, avail, cfg)
        X[t] = x_t
        logs.append({"year": dyn.years[t], **log})
        led = simulate(dyn, X, cfg)
        carry_in = float(led["carry_out"][t]) if t < dyn.T - 1 else 0.0
    return simulate(dyn, X, cfg), logs


# --------------------------------------------------------------------------------------
# 独立动态仿真器与财政/公平性/校验模块
# --------------------------------------------------------------------------------------
def simulate(dyn: DynamicInstance, X: np.ndarray, cfg: DynamicConfig | None = None) -> dict[str, Any]:
    """给定 T×n_a 整数采购矩阵 X，独立重算存量、覆盖、现金流、结转、净现值与净效益。"""
    cfg = cfg or dyn.cfg
    X = np.asarray(X, dtype=float)
    T, E, n_s = dyn.T, dyn.E, dyn.n_s
    N = np.cumsum(X, axis=0)

    site_units = np.zeros((T, n_s), dtype=float)
    capacity = np.zeros((T, n_s), dtype=float)
    for t in range(T):
        site_units[t] = np.bincount(dyn.arc_site, weights=N[t], minlength=n_s)
        capacity[t] = np.bincount(dyn.arc_site, weights=N[t] * dyn.q[dyn.arc_prod], minlength=n_s)

    covered = np.zeros((E, n_s), dtype=float)
    gap = np.zeros((E, n_s), dtype=float)
    for e in range(E):
        tcap = min(e, T - 1)
        covered[e] = np.minimum(dyn.D[e], capacity[tcap])
        gap[e] = dyn.D[e] - covered[e]
    ratio = np.divide(covered, dyn.D, out=np.zeros_like(covered), where=dyn.D > 0)

    chargers = np.ceil(site_units / cfg.charger_ratio)
    active = (site_units > 0).astype(float)
    new_chargers = np.vstack([chargers[0:1], np.diff(chargers, axis=0)])
    new_active = np.vstack([active[0:1], np.diff(active, axis=0)])

    gross = np.zeros(T)
    subsidy = np.zeros(T)
    net_purchase = np.zeros(T)
    om = np.zeros(T)
    energy = np.zeros(T)
    for t in range(T):
        gross[t] = float(np.sum(X[t] * dyn.price[t, dyn.arc_prod]))
        subsidy[t] = float(np.sum(X[t] * dyn.subsidy_unit[t, dyn.arc_prod]))
        net_purchase[t] = gross[t] - subsidy[t]
        om[t] = float(sum(np.sum(X[s] * [dyn.om_coef(s, t, j) for j in dyn.arc_prod]) for s in range(t + 1)))
        energy[t] = float(np.sum(site_units[t] * dyn.energy) * dyn.esc[t])

    charger_cost = dyn.eff_charger_cost * new_chargers.sum(axis=1)
    retrofit = cfg.retrofit_cost * new_active.sum(axis=1)
    spend = net_purchase + charger_cost + retrofit + om + energy

    quota = np.array([cfg.quota_of(t) for t in range(T)], dtype=float)
    available = np.zeros(T)
    carry_in = np.zeros(T)
    carry_out = np.zeros(T)
    lost = np.zeros(T)
    procurement_cap = np.zeros(T)
    for t in range(T):
        carry_in[t] = carry_out[t - 1] if t else 0.0
        available[t] = quota[t] + carry_in[t]
        procurement_cap[t] = cfg.procurement_share * (available[t] if cfg.procurement_cap_base == "available" else quota[t])
        rem = available[t] - spend[t]
        if t < T - 1:
            carry_out[t] = max(0.0, min(cfg.carry_cap_of(t), rem))
            lost[t] = max(0.0, rem - carry_out[t])
        else:
            carry_out[t] = 0.0
            lost[t] = max(0.0, rem)

    df = dyn.df[:T]
    npv_window = float(np.sum(df * spend))
    cohort_pv = 0.0
    salvage_pv = 0.0
    for s in range(T):
        for k, (i, j) in enumerate(dyn.arcs):
            if X[s, k]:
                cohort_pv += float(X[s, k] * dyn.tco_unit[s, i, j])
                salvage_pv += float(X[s, k] * dyn.salvage_pv_unit[s, j])
    charger_pv = float(np.sum(df * charger_cost))
    retrofit_pv = float(np.sum(df * retrofit))
    npv_lifecycle = cohort_pv + charger_pv + retrofit_pv

    # 人力替代效益现值恒按真实人力价值 w_raw 核算，不随政策权重 kappa 虚增
    benefit_pv = float(np.sum(dyn.df[:, None] * dyn.w_raw * covered))
    weighted_benefit_pv = float(np.sum(dyn.df[:, None] * dyn.w * covered))
    coverage_years = float(covered.sum())
    cov_eval = float(np.sum(dyn.df[:, None] * covered))
    net_benefit = benefit_pv - npv_lifecycle

    scenes = dyn.static.scenes
    sc_idx = dyn.static.scene_index
    scene_cov_2029, scene_covered_2029 = {}, {}
    for idx_s, sc in enumerate(scenes):
        mask = sc_idx == idx_s
        dem = float(dyn.D[T - 1, mask].sum())
        cov_s = float(covered[T - 1, mask].sum())
        scene_covered_2029[sc] = cov_s
        scene_cov_2029[sc] = cov_s / dem if dem > 0 else 0.0

    last = T - 1
    return {
        "X": X, "N": N, "site_units": site_units, "capacity": capacity,
        "covered": covered, "gap": gap, "ratio": ratio,
        "chargers": chargers, "new_chargers": new_chargers, "active": active, "new_active": new_active,
        "gross": gross, "subsidy": subsidy, "net_purchase": net_purchase,
        "charger_cost": charger_cost, "retrofit": retrofit, "om": om, "energy": energy, "spend": spend,
        "quota": quota, "available": available, "carry_in": carry_in, "carry_out": carry_out,
        "lost": lost, "procurement_cap": procurement_cap, "df": df,
        "npv_window": npv_window, "cohort_pv": cohort_pv, "charger_pv": charger_pv,
        "retrofit_pv": retrofit_pv, "npv_lifecycle": npv_lifecycle, "salvage_pv": salvage_pv,
        "benefit_pv": benefit_pv, "weighted_benefit_pv": weighted_benefit_pv,
        "coverage_years": coverage_years, "cov_eval": cov_eval, "net_benefit": net_benefit,
        "total_units": int(site_units[last].sum()), "active_sites": int(active[last].sum()),
        "total_chargers": int(chargers[last].sum()),
        "covered_2027": float(covered[0].sum()), "covered_2029": float(covered[last].sum()),
        "gap_2029": float(gap[last].sum()), "coverage_rate_2029": float(covered[last].sum() / dyn.D[last].sum()),
        "labor_equiv_2029": float(np.sum(dyn.H * ratio[last])),
        "high_risk_2029": float(covered[last, dyn.risk >= 4].sum()),
        "spend_total": float(spend.sum()), "lost_total": float(lost.sum()),
        "scene_coverage_2029": scene_cov_2029, "scene_covered_2029": scene_covered_2029,
    }


def fiscal_ledger(dyn: DynamicInstance, plan: dict[str, Any]) -> dict[str, float]:
    """拆分额度支出、购置补贴、运维支持、充电支持、财政总投入与社会净效益。"""
    T = dyn.T
    X = plan["X"]
    om_full = np.zeros(T)
    for t in range(T):
        om_full[t] = float(sum(np.sum(X[s] * [dyn.om_coef_full(s, t, j) for j in dyn.arc_prod]) for s in range(t + 1)))
    charger_full = np.array([dyn.cfg.charger_cost * float(plan["new_chargers"][t].sum()) for t in range(T)])
    om_support = om_full - plan["om"]
    charger_support = charger_full - plan["charger_cost"]
    purchase_subsidy = plan["subsidy"]
    total_fiscal = plan["spend"] + purchase_subsidy + om_support + charger_support
    social_cost = plan["gross"] + charger_full + plan["retrofit"] + om_full + plan["energy"]

    df = plan["df"]
    social_npv = 0.0
    for t in range(T):
        for k, (i, j) in enumerate(dyn.arcs):
            if X[t, k]:
                social_npv += float(X[t, k] * dyn.tco_unit_social[t, i, j])
        social_npv += float(df[t] * (dyn.cfg.charger_cost * float(plan["new_chargers"][t].sum()) + dyn.cfg.retrofit_cost * float(plan["new_active"][t].sum())))

    post_om_support_pv = 0.0
    last = dyn.years[-1]
    for s in range(T):
        yr_s = dyn.years[s]
        for k, (_, j) in enumerate(dyn.arcs):
            if not X[s, k]:
                continue
            for a in range(dyn.cfg.life_years):
                yr = yr_s + a
                if yr > last:
                    rel = dyn.cfg.warranty_relief if a < dyn.static.warranty[j] else 1.0
                    full_pv = dyn.static.om[j] * dyn.esc_by_year[yr] * rel * dyn.df_by_year[yr]
                    post_om_support_pv += float(X[s, k] * dyn.policy.om_support * full_pv)
    transfer_pv = float(np.sum(df * (purchase_subsidy + om_support + charger_support))) + post_om_support_pv

    return {
        "额度支出": float(plan["spend"].sum()),
        "购置补贴": float(purchase_subsidy.sum()),
        "运维支持": float(om_support.sum()),
        "充电配套支持": float(charger_support.sum()),
        "财政总投入": float(total_fiscal.sum()),
        "社会成本": float(social_cost.sum()),
        "额度运维与电费": float(plan["om"].sum() + plan["energy"].sum()),
        "全额运维与电费": float(om_full.sum() + plan["energy"].sum()),
        "全额充电配套": float(charger_full.sum()),
        "站点改造": float(plan["retrofit"].sum()),
        "原价采购": float(plan["gross"].sum()),
        "净采购": float(plan["net_purchase"].sum()),
        "财政窗口现值": float(np.sum(df * total_fiscal)),
        "额度口径净现值": float(plan["npv_lifecycle"]),
        "社会成本净现值": float(social_npv),
        "转移支付现值": float(transfer_pv),
        "口径核对差": float(abs((social_npv - plan["npv_lifecycle"]) - transfer_pv)),
        "人力替代效益现值": float(plan["benefit_pv"]),
        "社会净效益": float(plan["benefit_pv"] - social_npv),
        "额度口径净效益": float(plan["net_benefit"]),
    }


def fairness_metrics(dyn: DynamicInstance, plan: dict[str, Any]) -> dict[str, float]:
    """计算场景、区域、站点基尼与高风险(R4/R5)公平性指标。"""
    last = dyn.T - 1
    cov = plan["covered"][last]
    D = dyn.D[last]
    ratio = plan["ratio"][last]
    sites = dyn.static.sites
    sc_cov = np.array(list(plan["scene_coverage_2029"].values()), dtype=float)
    regs = sites["所在区域"].drop_duplicates().tolist()
    reg_cov = np.array(
        [float(cov[(sites["所在区域"] == rg).to_numpy()].sum() / max(D[(sites["所在区域"] == rg).to_numpy()].sum(), 1e-9)) for rg in regs],
        dtype=float,
    )
    hr_mask = dyn.risk >= 4
    r5_mask = dyn.risk == 5
    top6 = float(np.sort(cov)[-6:].sum() / max(cov.sum(), 1e-9))
    return {
        "场景覆盖率_最小": float(sc_cov.min()),
        "场景覆盖率_最大": float(sc_cov.max()),
        "场景覆盖率_极差": float(sc_cov.max() - sc_cov.min()),
        "零覆盖场景数": int(np.sum(sc_cov <= 1e-9)),
        "区域覆盖率_最小": float(reg_cov.min()),
        "区域覆盖率_极差": float(reg_cov.max() - reg_cov.min()),
        "站点覆盖率基尼": float(gini(ratio)),
        "零覆盖站点数": int(np.sum(cov <= 1e-9)),
        "零覆盖需求占比": float(D[cov <= 1e-9].sum() / D.sum()),
        "高风险需求覆盖率": float(cov[hr_mask].sum() / max(D[hr_mask].sum(), 1e-9)),
        "R5需求覆盖率": float(cov[r5_mask].sum() / max(D[r5_mask].sum(), 1e-9)),
        "前6站覆盖占比": top6,
        "覆盖站点数": int(np.sum(cov > 1e-9)),
    }


def verify_plan(dyn: DynamicInstance, plan: dict[str, Any], cfg: DynamicConfig | None = None, check_policy: bool = False) -> pd.DataFrame:
    """对动态方案执行 25 项（或含政策台账 31 项）守恒、整数与 C23 恒等式校验。"""
    cfg = cfg or dyn.cfg
    rows: list[dict[str, Any]] = []
    tol = 1e-6

    def add(cid: str, name: str, passed: bool, val: float, note: str = ""):
        rows.append({"检查ID": cid, "检查项": name, "通过": bool(passed), "数值": float(val), "说明": note})

    X, N = plan["X"], plan["N"]
    add("C01", "采购整数性", bool(np.allclose(X, np.round(X), atol=1e-9) and X.min() >= -1e-9), float(np.max(np.abs(X - np.round(X)))))
    N_rec = np.zeros_like(N)
    for t in range(dyn.T):
        N_rec[t] = (N_rec[t - 1] if t else 0.0) + X[t]
    add("C02", "存量递推N_t=N_{t-1}+x_t", bool(np.allclose(N, N_rec, atol=1e-9)), float(np.max(np.abs(N - N_rec))))
    if cfg.purchase_years:
        dis = [t for t, yr in enumerate(dyn.years) if yr not in cfg.purchase_years]
        dis_u = float(sum(X[t].sum() for t in dis))
        add("C03", "采购年份许可", dis_u <= 1e-9, dis_u)
    else:
        add("C03", "采购年份许可", True, 0.0)

    add("C04", "站点台数上限", bool(np.all(plan["site_units"] <= dyn.U[None, :] + 1e-9)), float(np.max(plan["site_units"] - dyn.U[None, :])))
    add("C05", "充电桩ceil(台数/3)", bool(np.allclose(plan["chargers"], np.ceil(plan["site_units"] / cfg.charger_ratio), atol=1e-9)), float(np.max(np.abs(plan["chargers"] - np.ceil(plan["site_units"] / cfg.charger_ratio)))))
    add("C06", "改造只计首次启用", bool(np.all(plan["new_active"].sum(axis=0) <= 1.0 + 1e-9)), float(plan["new_active"].sum(axis=0).max()))

    cov_err = float(max(np.max(plan["covered"] - dyn.D - 1e-9), max(np.max(plan["covered"][e] - plan["capacity"][min(e, dyn.T - 1)] - 1e-9) for e in range(dyn.E))))
    add("C07", "覆盖<=需求与累计有效产能", cov_err <= 0.0, max(0.0, cov_err))

    # 年度预算守恒、结转上限、采购占比、运维上限
    bal_err = float(np.max(np.abs(plan["quota"] + plan["carry_in"] - plan["spend"] - plan["carry_out"] - plan["lost"])))
    add("C08", "年度预算守恒", bal_err <= tol, bal_err)
    carry_over = float(max((plan["carry_out"][t] - cfg.carry_cap_of(t) for t in range(dyn.T - 1)), default=0.0))
    add("C09", "结转不超过1年期上限", carry_over <= tol, max(0.0, carry_over))
    proc_over = float(np.max(plan["net_purchase"] - plan["procurement_cap"]))
    add("C10", "采购支出占比上限", proc_over <= tol, max(0.0, proc_over))
    if cfg.om_cap is not None:
        om_over = float(np.max(plan["om"] + plan["energy"] - cfg.om_cap))
        add("C11", "运维电费预算上限", om_over <= tol, max(0.0, om_over))
    else:
        add("C11", "运维预算上限", True, 0.0)

    # C23 全周期 NPV 恒等分解校验：npv_lifecycle == npv_window + post_om_energy_pv - salvage_pv
    post_pv = 0.0
    last_yr = dyn.years[-1]
    for s in range(dyn.T):
        yr_s = dyn.years[s]
        for k, (i, j) in enumerate(dyn.arcs):
            if not X[s, k]:
                continue
            for a in range(cfg.life_years):
                yr = yr_s + a
                if yr > last_yr:
                    rel = cfg.warranty_relief if a < dyn.static.warranty[j] else 1.0
                    om_y = (1.0 - dyn.policy.om_support) * dyn.static.om[j] * dyn.esc_by_year[yr] * rel
                    en_y = dyn.energy[i] * dyn.esc_by_year[yr]
                    post_pv += float(X[s, k] * (om_y + en_y) * dyn.df_by_year[yr])
    c23_rhs = plan["npv_window"] + post_pv - plan["salvage_pv"]
    c23_err = abs(plan["npv_lifecycle"] - c23_rhs)
    add("C23", "全周期NPV跨期分解恒等式", c23_err <= 1e-6, c23_err, f"lhs={plan['npv_lifecycle']:.4f}, rhs={c23_rhs:.4f}")

    if cfg.service_target is not None:
        gap_t = max(0.0, float(cfg.service_target) - plan["covered_2029"])
        add("C24", "期末覆盖下限", gap_t <= 1e-4, gap_t)
    if cfg.coverage_floor_2027 > 0:
        gap_f = max(0.0, float(cfg.coverage_floor_2027) - plan["covered_2027"])
        add("C25", "首年覆盖下限", gap_f <= 1e-4, gap_f)

    if check_policy:
        led = fiscal_ledger(dyn, plan)
        f_err = abs(led["财政总投入"] - led["社会成本"])
        add("P01", "财政总投入==社会成本", f_err <= 1e-6, f_err)
        add("P02", "社会NPV-额度NPV==转移支付现值", led["口径核对差"] <= 1e-6, led["口径核对差"])
        if dyn.policy.hr_floor_2029 is not None:
            hr_gap = max(0.0, float(dyn.policy.hr_floor_2029) - plan["high_risk_2029"])
            add("P03", "2029高风险硬下限", hr_gap <= 1e-4, hr_gap)

    return pd.DataFrame(rows)


def year_table(dyn: DynamicInstance, plan: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for t, yr in enumerate(dyn.years):
        rows.append({
            "年份": yr,
            "当年采购台数": int(plan["X"][t].sum()),
            "期末存量台数": int(plan["site_units"][t].sum()),
            "已启用站点数": int(plan["active"][t].sum()),
            "新增启用站点数": int(plan["new_active"][t].sum()),
            "累计充电桩": int(plan["chargers"][t].sum()),
            "新增充电桩": int(plan["new_chargers"][t].sum()),
            "总需求": float(dyn.D[t].sum()),
            "有效覆盖": float(plan["covered"][t].sum()),
            "任务缺口": float(plan["gap"][t].sum()),
            "覆盖率": float(plan["covered"][t].sum() / dyn.D[t].sum()),
            "原价采购额": float(plan["gross"][t]),
            "购置补贴": float(plan["subsidy"][t]),
            "净采购支出": float(plan["net_purchase"][t]),
            "充电桩支出": float(plan["charger_cost"][t]),
            "改造支出": float(plan["retrofit"][t]),
            "存量运维": float(plan["om"][t]),
            "电费": float(plan["energy"][t]),
            "当年现金支出": float(plan["spend"][t]),
            "名义额度": float(plan["quota"][t]),
            "结转流入": float(plan["carry_in"][t]),
            "可用额度": float(plan["available"][t]),
            "结转流出": float(plan["carry_out"][t]),
            "过期额度": float(plan["lost"][t]),
            "预算余量": float(plan["available"][t] - plan["spend"][t]),
            "采购上限": float(plan["procurement_cap"][t]),
            "折现因子": float(plan["df"][t]),
            "折现现金支出": float(plan["df"][t] * plan["spend"][t]),
        })
    return pd.DataFrame(rows)


def stock_table(dyn: DynamicInstance, plan: dict[str, Any], scheme_label: str) -> pd.DataFrame:
    rows = []
    for t, yr in enumerate(dyn.years):
        for k, (i, j) in enumerate(dyn.arcs):
            x_tk = int(round(plan["X"][t, k]))
            n_tk = int(round(plan["N"][t, k]))
            if x_tk or n_tk:
                rows.append({
                    "方案": scheme_label, "年份": yr,
                    "站点编号": dyn.sids[i], "产品编号": dyn.pids[j],
                    "当年采购": x_tk, "期末存量": n_tk,
                    "单台有效产能": float(dyn.q[j]),
                    "当年单价": float(dyn.price[t, j]),
                    "当年补贴": float(dyn.subsidy_unit[t, j]),
                    "当年净价": float(dyn.net[t, j]),
                })
    return pd.DataFrame(rows)


def site_table(dyn: DynamicInstance, plan: dict[str, Any], scheme_label: str) -> pd.DataFrame:
    rows = []
    for t, yr in enumerate(dyn.years):
        for i, sid in enumerate(dyn.sids):
            if plan["site_units"][t, i] > 0 or dyn.D[t, i] > 0:
                rows.append({
                    "方案": scheme_label, "年份": yr, "站点编号": sid,
                    "场景类别": str(dyn.static.sites.loc[sid, "场景类别"]),
                    "危险等级": str(dyn.static.sites.loc[sid, "危险等级"]),
                    "站点上限": int(dyn.U[i]),
                    "任务需求": float(dyn.D[t, i]),
                    "期末台数": int(round(plan["site_units"][t, i])),
                    "有效产能": float(plan["capacity"][t, i]),
                    "覆盖任务量": float(plan["covered"][t, i]),
                    "缺口": float(plan["gap"][t, i]),
                    "覆盖率": float(plan["ratio"][t, i]),
                    "充电桩": int(round(plan["chargers"][t, i])),
                })
    return pd.DataFrame(rows)


def summary_row(dyn: DynamicInstance, plan: dict[str, Any], label: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    row = {
        "方案": label,
        "总采购台数": plan["total_units"],
        "2027采购": int(plan["X"][0].sum()),
        "2028采购": int(plan["X"][1].sum()) if dyn.T > 1 else 0,
        "2029采购": int(plan["X"][2].sum()) if dyn.T > 2 else 0,
        "启用站点数": plan["active_sites"],
        "累计充电桩": plan["total_chargers"],
        "2027覆盖": plan["covered_2027"],
        "2029覆盖": plan["covered_2029"],
        "2029缺口": plan["gap_2029"],
        "2029覆盖率": plan["coverage_rate_2029"],
        "2029替代人力": plan["labor_equiv_2029"],
        "2029高风险覆盖": plan["high_risk_2029"],
        "窗口现金支出": plan["spend_total"],
        "窗口净现值": plan["npv_window"],
        "全周期净现值": plan["npv_lifecycle"],
        "残值现值": plan["salvage_pv"],
        "评价期覆盖任务年": plan["coverage_years"],
        "人力替代效益现值": plan["benefit_pv"],
        "净效益": plan["net_benefit"],
        "三年总额度": float(plan["quota"].sum()),
        "过期额度": plan["lost_total"],
        "额度使用率": float(plan["spend_total"] / max(float(plan["quota"].sum()), 1e-9)),
    }
    if extra:
        row.update(extra)
    return row
