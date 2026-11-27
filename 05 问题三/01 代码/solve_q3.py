#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import __version__ as scipy_version
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

CODE_DIR = Path(__file__).resolve().parent
PROBLEM_DIR = CODE_DIR.parent
ROOT = PROBLEM_DIR.parent
RAW_DATA = ROOT / "01 数据" / "【更正版】具身智能机器人示范应用_附件1-4数据.xlsx"
DATA = ROOT / "01 数据" / "cleaned" / "附件1-4数据_清洗版.xlsx"
RESULT = PROBLEM_DIR / "02 结果"
PAPER = PROBLEM_DIR / "03 论文使用的图和表"
LOG = RESULT / "logs"
for directory in (RESULT, PAPER, LOG):
    directory.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("q3")
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(LOG / "run.log", mode="w", encoding="utf-8"), logging.StreamHandler()],
        force=True,
    )

_EXCEL_CACHE: dict[tuple[str, int], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).replace("\n", "") for c in df.columns]
    return df


def _load_excel_tables(path: Path = DATA) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if path == DATA and not path.exists():
        import sys
        q1_code = str(ROOT / "03 问题一" / "01 代码")
        if q1_code not in sys.path:
            sys.path.insert(0, q1_code)
        from clean_data import ensure_clean_data
        path = ensure_clean_data()
    resolved = path.resolve()
    mtime = resolved.stat().st_mtime_ns
    key = (str(resolved), mtime)
    if key not in _EXCEL_CACHE:
        with pd.ExcelFile(resolved) as xl:
            products = clean_columns(xl.parse(sheet_name="01-附件1产品库", header=1)).set_index("产品编号")
            sites = clean_columns(xl.parse(sheet_name="02-附件2站点需求", header=1)).set_index("站点编号")
            matrix = clean_columns(xl.parse(sheet_name="03-附件3适配矩阵", header=1)).set_index("站点编号")
            danger = clean_columns(xl.parse(sheet_name="04-附件3b危险约束", header=1)).set_index("危险等级")
            policy = clean_columns(xl.parse(sheet_name="05-附件4政策参数", header=1))
        _EXCEL_CACHE[key] = (products, sites, matrix, danger, policy)
    return _EXCEL_CACHE[key]


def gini(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    if len(x) == 0 or np.sum(x) <= 1e-12:
        return 0.0
    x = np.sort(x)
    n = len(x)
    return float((2 * np.sum(np.arange(1, n + 1) * x) / (n * np.sum(x))) - (n + 1) / n)


def haversine(lon1, lat1, lon2, lat2) -> float:
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return float(6371.0088 * 2 * np.arcsin(np.sqrt(a)))


@dataclass
class Instance:
    products: pd.DataFrame
    sites: pd.DataFrame
    matrix: pd.DataFrame
    danger: pd.DataFrame
    policy: pd.DataFrame
    load_requirement_scale: float = 1.0
    removed_products: set[str] = field(default_factory=set)
    price_multipliers: dict[str, float] = field(default_factory=dict)
    precision_requirement_scale: float = 1.0
    battery_requirement_scale: float = 1.0
    generalization_requirement_scale: float = 1.0
    fit_requirement_scale: float = 1.0
    upgrade_all_performance: bool = False

    def __post_init__(self):
        self.pids = self.products.index.tolist()
        self.sids = self.sites.index.tolist()
        n_s, n_p = len(self.sids), len(self.pids)
        self.manufacturer_levels, self.manufacturer_index = np.unique(
            self.products["厂商代号"].to_numpy(), return_inverse=True
        )
        self.scenes = self.sites["场景类别"].drop_duplicates().tolist()
        scene_to_idx = {sc: idx for idx, sc in enumerate(self.scenes)}
        self.scene_index = np.array([scene_to_idx[sc] for sc in self.sites["场景类别"]], dtype=int)
        self.D = self.sites["日均任务量(单/日)"].to_numpy(float)
        self.U = self.sites["单站点采购台数上限"].to_numpy(int)
        self.H = self.sites["可替代人力(人)"].to_numpy(float)
        self.risk = self.sites["危险等级"].str[1:].to_numpy(int)
        self.price0 = self.products["单价(万元/台)"].to_numpy(float)
        self.price = np.array(
            [self.price0[j] * self.price_multipliers.get(r, 1.0) for j, r in enumerate(self.pids)],
            dtype=float,
        )
        self.om = self.products["年运维(万元/台·年)"].to_numpy(float)
        self.warranty = self.products["质保(年)"].to_numpy(int)
        self.q = 0.92 * self.products["单台日均产能(单/日)"].to_numpy(float)
        self.net_price = self.price - np.minimum(0.30 * self.price, 25.0)
        self.double_shift = (self.sites["服务时段"] == "24小时").to_numpy()
        energy_kwh = np.where(self.double_shift, 2.2, 1.1) * 365.0
        self.energy_year = energy_kwh[:, None] * 0.75 / 10000.0 * np.ones((1, n_p))
        self.first_om = 0.5 * self.om[None, :] + self.energy_year
        years = np.arange(6)
        factors = (1.03 ** years) / (1.05 ** years)
        om_factors = np.where(years[None, :] < self.warranty[:, None], 0.5, 1.0) @ factors
        self.om_pv = self.om * om_factors
        self.energy_pv = self.energy_year * float(np.sum(factors))
        self.residual_pv = 0.10 * self.price / (1.05 ** 6)
        self.tco_unit = self.net_price[None, :] + self.om_pv[None, :] + self.energy_pv - self.residual_pv[None, :]

        self.arc_records = self._build_arc_records()
        self.feasible_matrix = self.arc_records["feasible"].to_numpy(bool).reshape(n_s, n_p)
        ii, jj = np.nonzero(self.feasible_matrix)
        self.arcs = list(zip(ii.tolist(), jj.tolist()))
        self.arc_i = ii.astype(int)
        self.arc_j = jj.astype(int)
        self.arc_index = {a: k for k, a in enumerate(self.arcs)}
        self.arc_ub = np.array(
            [min(int(self.U[i]), int(math.ceil(self.D[i] / self.q[j]))) for i, j in self.arcs],
            dtype=int,
        )
        site_arcs: dict[int, list[int]] = {i: [] for i in range(n_s)}
        for k, (i, _) in enumerate(self.arcs):
            site_arcs[i].append(k)
        self.site_arcs = site_arcs

    def _build_arc_records(self) -> pd.DataFrame:
        n_s, n_p = len(self.sids), len(self.pids)
        fit_mat = self.matrix.loc[self.sids, self.pids].to_numpy(float)

        site_risk_levels = self.sites["危险等级"].to_numpy()
        req_ip = (
            self.danger.loc[site_risk_levels, "最低防护等级"]
            .astype(str)
            .str.replace("IP", "", regex=False)
            .to_numpy(int)[:, None]
        )
        req_trl = self.danger.loc[site_risk_levels, "最低TRL"].to_numpy(int)[:, None]
        is_r5 = (site_risk_levels == "R5")[:, None]

        prod_cats = self.products["机型类别"].to_numpy()
        accepted_sets = [set(str(v).split(";")) for v in self.sites["可接受机型"]]
        accepted_mat = np.array(
            [[cat in aset for cat in prod_cats] for aset in accepted_sets],
            dtype=bool,
        )

        prod_ip = (
            self.products["防护等级"]
            .astype(str)
            .str.replace("IP", "", regex=False)
            .to_numpy(int)[None, :]
        )
        prod_exp = (self.products["防爆认证"].to_numpy() == "是")[None, :]
        prod_trl = self.products["TRL成熟度"].to_numpy(int)[None, :]
        prod_load = self.products["额定负载(kg)"].to_numpy(float)[None, :]
        prod_dof = self.products["自由度(DOF)"].to_numpy(float)[None, :]
        prod_bat = self.products["续航(h)"].to_numpy(float)[None, :]
        prod_prec = self.products["重复定位精度(mm)"].to_numpy(float)[None, :]
        prod_gen = self.products["智能泛化评分(0-100)"].to_numpy(float)[None, :]
        not_removed = np.array([pid not in self.removed_products for pid in self.pids], dtype=bool)[None, :]

        load_req = self.sites["最低负载(kg)"].to_numpy(float)[:, None] * self.load_requirement_scale
        fit_thresh = (self.sites["适配分阈值"].to_numpy(float) * self.fit_requirement_scale)[:, None]
        dof_req = self.sites["最低自由度"].to_numpy(float)[:, None]
        bat_req = (self.sites["最低续航(h)"].to_numpy(float) * self.battery_requirement_scale)[:, None]
        prec_req = (self.sites["最高定位精度(mm)"].to_numpy(float) * self.precision_requirement_scale)[:, None]
        gen_req = (self.sites["最低智能泛化分"].to_numpy(float) * self.generalization_requirement_scale)[:, None]

        small_area_ok = ~((self.sites["站点面积(m²)"].to_numpy(float)[:, None] < 500.0) & (prod_cats == "履带特种")[None, :])
        if self.upgrade_all_performance:
            always_true = np.ones((n_s, n_p), dtype=bool)
            checks = {
                "matrix_nonnegative": fit_mat >= 0,
                "accepted_type": accepted_mat,
                "ip": prod_ip >= req_ip,
                "explosion": (~is_r5) | prod_exp,
                "trl": prod_trl >= req_trl,
                "small_area_tracked": small_area_ok,
                "fit": always_true.copy(),
                "load": always_true.copy(),
                "dof": always_true.copy(),
                "battery": always_true.copy(),
                "precision": always_true.copy(),
                "generalization": always_true.copy(),
                "not_removed": np.broadcast_to(not_removed, (n_s, n_p)).copy(),
            }
        else:
            checks = {
                "matrix_nonnegative": fit_mat >= 0,
                "accepted_type": accepted_mat,
                "ip": prod_ip >= req_ip,
                "explosion": (~is_r5) | prod_exp,
                "trl": prod_trl >= req_trl,
                "small_area_tracked": small_area_ok,
                "fit": fit_mat >= fit_thresh,
                "load": prod_load >= load_req,
                "dof": prod_dof >= dof_req,
                "battery": prod_bat >= bat_req,
                "precision": prod_prec <= prec_req,
                "generalization": prod_gen >= gen_req,
                "not_removed": np.broadcast_to(not_removed, (n_s, n_p)).copy(),
            }
        check_names = list(checks.keys())
        stacked = np.stack([checks[k] for k in check_names], axis=0)
        feasible_mat = np.all(stacked, axis=0)

        # Build failure strings only for infeasible cells
        flat_stacked = stacked.reshape(len(check_names), -1)
        flat_feasible = feasible_mat.ravel()
        fail_strs = [""] * (n_s * n_p)
        for idx in np.flatnonzero(~flat_feasible):
            fail_strs[idx] = ";".join(
                name for k, name in enumerate(check_names) if not flat_stacked[k, idx]
            )

        ii, jj = np.meshgrid(np.arange(n_s), np.arange(n_p), indexing="ij")
        data = {
            "i": ii.ravel(),
            "j": jj.ravel(),
            "站点编号": np.repeat(np.asarray(self.sids, dtype=object), n_p),
            "产品编号": np.tile(np.asarray(self.pids, dtype=object), n_s),
            "适配分": fit_mat.ravel(),
            "负载门槛(kg)": np.broadcast_to(load_req, (n_s, n_p)).ravel(),
        }
        for name in check_names:
            data[name] = checks[name].ravel()
        data["feasible"] = flat_feasible
        data["失败原因"] = fail_strs
        return pd.DataFrame(data).set_index(["i", "j"], drop=False)

    def with_overrides(self, **kwargs) -> "Instance":
        params = {
            "load_requirement_scale": kwargs.get("load_requirement_scale", self.load_requirement_scale),
            "removed_products": set(kwargs.get("removed_products", self.removed_products)),
            "price_multipliers": dict(kwargs.get("price_multipliers", self.price_multipliers)),
            "precision_requirement_scale": kwargs.get("precision_requirement_scale", self.precision_requirement_scale),
            "battery_requirement_scale": kwargs.get("battery_requirement_scale", self.battery_requirement_scale),
            "generalization_requirement_scale": kwargs.get("generalization_requirement_scale", self.generalization_requirement_scale),
            "fit_requirement_scale": kwargs.get("fit_requirement_scale", self.fit_requirement_scale),
            "upgrade_all_performance": kwargs.get("upgrade_all_performance", self.upgrade_all_performance),
        }
        return Instance(self.products, self.sites, self.matrix, self.danger, self.policy, **params)

    @classmethod
    def from_excel(cls, **kwargs) -> "Instance":
        products, sites, matrix, danger, policy = _load_excel_tables(DATA)
        return cls(products, sites, matrix, danger, policy, **kwargs)


@dataclass
class SolveConfig:
    annual_budget: float = 4000.0
    procurement_cap: float = 3400.0
    om_cap: float = 900.0
    charger_cost: float = 6.0
    station_cost: float = 8.0
    charger_ratio: int = 3
    site_cap_multiplier: float = 1.0
    coverage_target: float = 0.0
    objective: str = "weighted"
    weights: dict[str, float] = field(default_factory=dict)
    priority: np.ndarray | None = None
    coverage_scale: float = 1.0
    labor_scale: float = 1.0
    risk_scale: float = 1.0
    priority_scale: float = 1.0
    time_limit: float = 60.0


class LinearMILP:
    def __init__(self):
        self.names: list[str] = []
        self.lb: list[float] = []
        self.ub: list[float] = []
        self.integrality: list[int] = []
        self.rows: list[dict[int, float]] = []
        self.row_lb: list[float] = []
        self.row_ub: list[float] = []

    def var(self, name, lb=0.0, ub=np.inf, integer=False):
        k = len(self.names)
        self.names.append(name)
        self.lb.append(lb)
        self.ub.append(ub)
        self.integrality.append(int(integer))
        return k

    def con(self, coefficients, lb=-np.inf, ub=np.inf):
        self.rows.append(dict(coefficients))
        self.row_lb.append(lb)
        self.row_ub.append(ub)

    def solve(self, c, time_limit=60, extra_cons: list[tuple[dict[int, float], float, float]] | None = None):
        rows = self.rows if not extra_cons else (self.rows + [r for r, _, _ in extra_cons])
        row_lb = self.row_lb if not extra_cons else (self.row_lb + [lb for _, lb, _ in extra_cons])
        row_ub = self.row_ub if not extra_cons else (self.row_ub + [ub for _, _, ub in extra_cons])
        rr, cc, vv = [], [], []
        for i, row in enumerate(rows):
            for j, value in row.items():
                rr.append(i)
                cc.append(j)
                vv.append(value)
        a = coo_matrix((vv, (rr, cc)), shape=(len(rows), len(self.names))).tocsr()
        start = time.perf_counter()
        result = milp(
            np.asarray(c, dtype=float),
            integrality=np.asarray(self.integrality),
            bounds=Bounds(np.asarray(self.lb), np.asarray(self.ub)),
            constraints=LinearConstraint(a, np.asarray(row_lb), np.asarray(row_ub)),
            options={"time_limit": time_limit, "mip_rel_gap": 1e-9, "presolve": True},
        )
        elapsed = time.perf_counter() - start
        return result, elapsed


class BaselineModel:
    def __init__(self, instance: Instance, config: SolveConfig):
        self.ins = instance
        self.cfg = config
        self.m = LinearMILP()
        n_s = len(instance.sids)
        self.x = [
            self.m.var(
                f"x_{instance.sids[i]}_{instance.pids[j]}",
                ub=min(
                    int(math.floor(instance.U[i] * config.site_cap_multiplier + 1e-9)),
                    int(math.ceil(instance.D[i] / instance.q[j])),
                ),
                integer=True,
            )
            for _, (i, j) in enumerate(instance.arcs)
        ]
        self.y = [self.m.var(f"y_{sid}", ub=1, integer=True) for sid in instance.sids]
        self.z = [
            self.m.var(
                f"z_{sid}",
                ub=math.ceil(instance.U[i] * config.site_cap_multiplier / config.charger_ratio),
                integer=True,
            )
            for i, sid in enumerate(instance.sids)
        ]
        self.h = [self.m.var(f"h_{sid}", ub=instance.D[i]) for i, sid in enumerate(instance.sids)]
        self.short = {
            scene: self.m.var(f"short_{scene}", ub=0.85 * instance.D[instance.sites["场景类别"] == scene].sum())
            for scene in instance.scenes
        }
        for i in range(n_s):
            arc_ids = instance.site_arcs[i]
            self.m.con({self.x[k]: 1 for k in arc_ids} | {self.y[i]: -instance.U[i] * config.site_cap_multiplier}, ub=0)
            self.m.con({self.y[i]: 1} | {self.x[k]: -1 for k in arc_ids}, ub=0)
            self.m.con({self.x[k]: 1 for k in arc_ids} | {self.z[i]: -config.charger_ratio}, ub=0)
            self.m.con({self.h[i]: 1} | {self.x[k]: -instance.q[instance.arcs[k][1]] for k in arc_ids}, ub=0)
        purchase = {}
        operating = {}
        for k, (i, j) in enumerate(instance.arcs):
            purchase[self.x[k]] = instance.net_price[j]
            operating[self.x[k]] = instance.first_om[i, j]
        annual = dict(purchase)
        for k, (i, j) in enumerate(instance.arcs):
            annual[self.x[k]] = annual.get(self.x[k], 0.0) + instance.first_om[i, j]
        for i in range(n_s):
            annual[self.z[i]] = config.charger_cost
            annual[self.y[i]] = config.station_cost
        self.m.con(annual, ub=config.annual_budget)
        self.m.con(purchase, ub=config.procurement_cap)
        self.m.con(operating, ub=config.om_cap)
        if config.coverage_target > 0:
            self.m.con({self.h[i]: 1 for i in range(n_s)}, lb=config.coverage_target)
        for scene, var in self.short.items():
            ids = np.flatnonzero(instance.scene_index == instance.scenes.index(scene)).tolist()
            self.m.con({var: 1} | {self.h[i]: 1 for i in ids}, lb=0.85 * instance.D[ids].sum())
        self.annual_coefficients = annual

    def objective_vector(self):
        ins, cfg = self.ins, self.cfg
        c = np.zeros(len(self.m.names))
        if cfg.objective == "cost":
            for k, value in self.annual_coefficients.items():
                c[k] = value
            return c
        if cfg.objective == "coverage":
            for i in range(len(ins.sids)):
                c[self.h[i]] = -1.0
            return c
        if cfg.objective == "labor":
            for i in range(len(ins.sids)):
                c[self.h[i]] = -ins.H[i] / ins.D[i] if ins.D[i] > 0 else 0.0
            return c
        if cfg.objective == "risk":
            for i in range(len(ins.sids)):
                c[self.h[i]] = -float(ins.risk[i])
            return c
        w = cfg.weights
        for k, value in self.annual_coefficients.items():
            c[k] = w.get("cost", 0.0) * value / max(cfg.annual_budget, 1e-9)
        priority = cfg.priority if cfg.priority is not None else np.ones(len(ins.sids))
        for i in range(len(ins.sids)):
            ratio_hd = (ins.H[i] / ins.D[i]) if ins.D[i] > 0 else 0.0
            c[self.h[i]] = (
                -w.get("coverage", 0.0) / max(cfg.coverage_scale, 1e-9)
                - w.get("labor", 0.0) * ratio_hd / max(cfg.labor_scale, 1e-9)
                - w.get("risk", 0.0) * ins.risk[i] / max(cfg.risk_scale, 1e-9)
                - w.get("priority", 0.0) * priority[i] / max(cfg.priority_scale, 1e-9)
            )
        for scene, var in self.short.items():
            demand = ins.D[ins.sites["场景类别"] == scene].sum()
            c[var] = w.get("balance", 0.0) / (len(ins.scenes) * demand) if demand > 0 else 0.0
        return c

    def solve(self):
        c = self.objective_vector()
        result, elapsed = self.m.solve(c, self.cfg.time_limit)
        stage1_obj = float(-result.fun) if result.fun is not None else np.nan
        # Strict two-stage lexicographic tie-breaking for single primary objectives:
        # stage 1 maximizes primary objective; stage 2 minimizes annual cost at primary >= Z* - max(1e-6, 1e-8*|Z*|).
        if result.x is not None and self.cfg.objective in ("coverage", "labor", "risk"):
            primary_row = {idx: float(-c[idx]) for idx in np.flatnonzero(c != 0)}
            c_cost = np.zeros(len(self.m.names))
            for k, value in self.annual_coefficients.items():
                c_cost[k] = value
            rem_time = max(1.0, self.cfg.time_limit - elapsed)
            lex_tol = max(1e-6, 1e-8 * abs(stage1_obj))
            res2, elapsed2 = self.m.solve(
                c_cost,
                rem_time,
                extra_cons=[(primary_row, stage1_obj - lex_tol, np.inf)],
            )
            elapsed += elapsed2
            if res2.x is not None:
                result = res2

        record = {
            "status": int(result.status),
            "message": str(result.message),
            "success": bool(result.success),
            "objective": float(result.fun) if result.fun is not None else np.nan,
            "stage1_objective": stage1_obj,
            "mip_gap": float(result.mip_gap) if getattr(result, "mip_gap", None) is not None else np.nan,
            "mip_node_count": int(result.mip_node_count) if getattr(result, "mip_node_count", None) is not None else -1,
            "seconds": elapsed,
        }
        if result.x is None:
            return None, record
        x = np.array([max(0, int(round(result.x[k]))) for k in self.x], dtype=int)
        y = np.array([max(0, int(round(result.x[k]))) for k in self.y], dtype=int)
        z = np.array([max(0, int(round(result.x[k]))) for k in self.z], dtype=int)
        solution = evaluate_solution(self.ins, x, self.cfg, y_solver=y, z_solver=z)
        solution.update({"y": y, "z_solver": z, "solver_objective": record["objective"]})
        return solution, record


def evaluate_solution(
    ins: Instance,
    x: np.ndarray,
    cfg: SolveConfig,
    y_solver: np.ndarray | None = None,
    z_solver: np.ndarray | None = None,
) -> dict:
    n_s, n_p = len(ins.sids), len(ins.pids)
    x_arr = np.asarray(x, dtype=int)
    units = np.zeros((n_s, n_p), dtype=int)
    if len(ins.arc_i):
        units[ins.arc_i, ins.arc_j] = x_arr
    site_units = units.sum(axis=1)
    capacity = units @ ins.q
    covered = np.minimum(ins.D, capacity)
    gap = ins.D - covered
    ratio = np.divide(covered, ins.D, out=np.zeros(n_s), where=ins.D > 0)
    labor = ins.H * ratio
    high_risk = float(covered[ins.risk >= 4].sum())
    risk_weighted = float(np.dot(ins.risk, covered))
    gross_purchase = float(np.sum(units * ins.price[None, :]))
    net_purchase = float(np.sum(units * ins.net_price[None, :]))
    subsidy = gross_purchase - net_purchase
    chargers = np.ceil(site_units / cfg.charger_ratio).astype(int)
    active = (site_units > 0).astype(int)
    charger_cost = float(chargers.sum() * cfg.charger_cost)
    station_cost = float(active.sum() * cfg.station_cost)
    first_om = float(np.sum(units * ins.first_om))
    annual = net_purchase + charger_cost + station_cost + first_om
    tco = float(np.sum(units * ins.tco_unit)) + charger_cost + station_cost

    n_sc = len(ins.scenes)
    scene_cov_num = np.bincount(ins.scene_index, weights=covered, minlength=n_sc)
    scene_cov_den = np.bincount(ins.scene_index, weights=ins.D, minlength=n_sc)
    scene_ratios = np.divide(scene_cov_num, scene_cov_den, out=np.zeros(n_sc), where=scene_cov_den > 0)
    scene_coverage = {scene: float(scene_ratios[idx]) for idx, scene in enumerate(ins.scenes)}
    shortfall = float(np.maximum(0.0, 0.85 - scene_ratios).sum() / n_sc)

    priority = cfg.priority if cfg.priority is not None else np.ones(n_s)
    weighted_objective = float(
        cfg.weights.get("cost", 0.0) * annual / max(cfg.annual_budget, 1e-9)
        - cfg.weights.get("coverage", 0.0) * covered.sum() / max(cfg.coverage_scale, 1e-9)
        - cfg.weights.get("labor", 0.0) * labor.sum() / max(cfg.labor_scale, 1e-9)
        - cfg.weights.get("risk", 0.0) * risk_weighted / max(cfg.risk_scale, 1e-9)
        - cfg.weights.get("priority", 0.0) * np.dot(priority, covered) / max(cfg.priority_scale, 1e-9)
        + cfg.weights.get("balance", 0.0) * shortfall
    )

    if y_solver is not None:
        activation_err = int(np.any(np.asarray(y_solver, dtype=int) != active))
    else:
        activation_err = 0

    if z_solver is not None:
        z_arr = np.asarray(z_solver, dtype=int)
        charging_err = int(np.any(z_arr < chargers))
        if cfg.charger_cost > 0:
            charging_err = max(charging_err, int(np.any(z_arr != chargers)))
        charger_slack = int(np.maximum(z_arr - chargers, 0).sum())
    else:
        charging_err = 0
        charger_slack = 0

    violations = {
        "annual_budget": max(0.0, annual - cfg.annual_budget),
        "procurement_cap": max(0.0, net_purchase - cfg.procurement_cap),
        "om_cap": max(0.0, first_om - cfg.om_cap),
        "site_cap": float(np.maximum(site_units - np.floor(ins.U * cfg.site_cap_multiplier + 1e-9), 0).sum()),
        "charger": float(np.maximum(site_units - cfg.charger_ratio * chargers, 0).sum()),
        "coverage_target": max(0.0, cfg.coverage_target - float(covered.sum())),
        "invalid_allocation": int(((units > 0) & ~ins.feasible_matrix).sum()),
        "activation": activation_err,
        "charging_identity": charging_err,
    }
    product_units = units.sum(axis=0)
    manufacturer_units = np.bincount(
        ins.manufacturer_index, weights=product_units, minlength=len(ins.manufacturer_levels)
    ).astype(float)
    positive_products = product_units[product_units > 0]
    hhi_product = float(np.sum((positive_products / positive_products.sum()) ** 2)) if positive_products.size else 0.0
    hhi_manufacturer = (
        float(np.sum((manufacturer_units / manufacturer_units.sum()) ** 2)) if manufacturer_units.sum() else 0.0
    )
    return {
        "x": x_arr,
        "units": units,
        "site_units": site_units,
        "capacity": capacity,
        "covered": covered,
        "gap": gap,
        "coverage_ratio": ratio,
        "labor": labor,
        "chargers": chargers,
        "charger_slack": charger_slack,
        "active": active,
        "total_units": int(site_units.sum()),
        "active_sites": int(active.sum()),
        "total_chargers": int(chargers.sum()),
        "gross_purchase": gross_purchase,
        "subsidy": subsidy,
        "net_purchase": net_purchase,
        "charger_cost": charger_cost,
        "station_cost": station_cost,
        "first_om": first_om,
        "annual_cost": annual,
        "tco6": tco,
        "covered_tasks": float(covered.sum()),
        "coverage_rate": float(covered.sum() / ins.D.sum()) if ins.D.sum() > 0 else 0.0,
        "labor_equiv": float(labor.sum()),
        "high_risk_covered": high_risk,
        "risk_weighted": risk_weighted,
        "scene_coverage": scene_coverage,
        "scene_shortfall": shortfall,
        "coverage_gini_sites": gini(ratio),
        "coverage_gini_scenes": gini(scene_ratios),
        "coverage_cv_scenes": float(np.std(scene_ratios) / max(np.mean(scene_ratios), 1e-9)),
        "hhi_product": hhi_product,
        "hhi_manufacturer": hhi_manufacturer,
        "weighted_objective": weighted_objective,
        "violations": violations,
        "max_violation": max(violations.values()),
        "feasible": max(violations.values()) <= 1e-6,
    }


def solve_objective(ins: Instance, objective="coverage", weights=None, priority=None, scales=None, **kwargs):
    scales = scales or {}
    cfg = SolveConfig(
        objective=objective,
        weights=weights or {},
        priority=priority,
        coverage_scale=scales.get("coverage", 1),
        labor_scale=scales.get("labor", 1),
        risk_scale=scales.get("risk", 1),
        priority_scale=scales.get("priority", 1),
        **kwargs,
    )
    return BaselineModel(ins, cfg).solve()


def flat_metrics(sol: dict) -> dict:
    keys = [
        "total_units", "active_sites", "total_chargers", "gross_purchase", "subsidy", "net_purchase",
        "charger_cost", "station_cost", "first_om", "annual_cost", "tco6", "covered_tasks", "coverage_rate",
        "labor_equiv", "high_risk_covered", "risk_weighted", "scene_shortfall", "coverage_gini_sites",
        "coverage_gini_scenes", "coverage_cv_scenes", "hhi_product", "hhi_manufacturer", "weighted_objective",
        "max_violation", "feasible",
    ]
    out = {k: sol[k] for k in keys}
    out.update({f"scene_coverage_{k}": v for k, v in sol["scene_coverage"].items()})
    return out


def get_scales(ins: Instance):
    cov, covlog = solve_objective(ins, "coverage")
    lab, lablog = solve_objective(ins, "labor")
    risk, risklog = solve_objective(ins, "risk")
    assert cov and lab and risk
    return {"coverage": cov["covered_tasks"], "labor": lab["labor_equiv"], "risk": risk["risk_weighted"]}, {
        "coverage": (cov, covlog), "labor": (lab, lablog), "risk": (risk, risklog)
    }


def priority_vector(ins: Instance, kind: str, baseline_max_capacity=None):
    if kind == "task":
        value = ins.D.copy()
    elif kind == "danger":
        value = ins.risk.astype(float) ** 2
    elif kind == "labor_cost":
        value = ins.sites["现有人工成本(万元/年)"].to_numpy(float)
    elif kind == "human":
        value = ins.H.copy()
    elif kind == "gap":
        value = np.array([ins.D[i] / len(ins.site_arcs[i]) if ins.site_arcs[i] else 0.0 for i in range(len(ins.sids))], dtype=float)
    elif kind == "combined":
        supply_tight = np.array([ins.D[i] / len(ins.site_arcs[i]) if ins.site_arcs[i] else 0.0 for i in range(len(ins.sids))], dtype=float)
        components = []
        for v in (
            ins.D,
            ins.risk.astype(float) ** 2,
            ins.H,
            ins.sites["现有人工成本(万元/年)"].to_numpy(float),
            supply_tight,
        ):
            components.append(v / max(v.sum(), 1e-9))
        value = (
            0.25 * components[0]
            + 0.25 * components[1]
            + 0.15 * components[2]
            + 0.15 * components[3]
            + 0.20 * components[4]
        )
    else:
        raise ValueError(kind)
    return value / max(value.max(), 1e-9)


def save_solution_files(ins: Instance, name: str, sol: dict, assumption="基准软覆盖", risk_label="仅部分站点无可行产品"):
    folder = RESULT / "representative_solutions"
    folder.mkdir(exist_ok=True)
    rows = []
    nz_i, nz_j = np.nonzero(sol["units"] > 0)
    for i, j in zip(nz_i.tolist(), nz_j.tolist()):
        sid, pid = ins.sids[i], ins.pids[j]
        n = int(sol["units"][i, j])
        rows.append({
            "方案ID": name, "假设": assumption, "风险标签": risk_label, "站点编号": sid,
            "站点名称": ins.sites.loc[sid, "站点名称"], "场景类别": ins.sites.loc[sid, "场景类别"],
            "危险等级": ins.sites.loc[sid, "危险等级"], "产品编号": pid, "产品型号": ins.products.loc[pid, "产品型号"],
            "机型类别": ins.products.loc[pid, "机型类别"], "厂商代号": ins.products.loc[pid, "厂商代号"],
            "采购台数": n, "单台有效产能": ins.q[j], "站点任务量": ins.D[i], "站点总产能": sol["capacity"][i],
            "站点覆盖任务量": sol["covered"][i], "站点缺口": sol["gap"][i], "站点覆盖率": sol["coverage_ratio"][i],
            "替代人力当量": sol["labor"][i], "充电桩数": sol["chargers"][i], "原始采购价": n * ins.price[j],
            "补贴": n * (ins.price[j] - ins.net_price[j]), "补贴后采购支出": n * ins.net_price[j],
            "首年运维与电费": n * ins.first_om[i, j], "六年TCO_不含站点充电分摊": n * ins.tco_unit[i, j],
        })
    allocation = pd.DataFrame(rows)
    allocation.to_csv(folder / f"{name}_采购分配明细.csv", index=False, encoding="utf-8-sig")
    site = pd.DataFrame({
        "方案ID": [name] * len(ins.sids), "站点编号": ins.sids, "场景类别": ins.sites["场景类别"].to_numpy(),
        "危险等级": ins.sites["危险等级"].to_numpy(), "任务量": ins.D, "采购台数": sol["site_units"],
        "有效产能": sol["capacity"], "覆盖任务量": sol["covered"], "缺口": sol["gap"],
        "覆盖率": sol["coverage_ratio"], "替代人力当量": sol["labor"], "充电桩": sol["chargers"],
        "是否启用": sol["active"],
    })
    site.to_csv(folder / f"{name}_站点覆盖明细.csv", index=False, encoding="utf-8-sig")
    summary = pd.DataFrame([{"方案ID": name, "假设": assumption, "风险标签": risk_label, **flat_metrics(sol)}])
    summary.to_csv(folder / f"{name}_成本覆盖摘要.csv", index=False, encoding="utf-8-sig")
    purchase = (
        allocation.groupby(["产品编号", "产品型号", "机型类别", "厂商代号"], as_index=False).agg(
            采购台数=("采购台数", "sum"), 补贴后采购支出=("补贴后采购支出", "sum"), 首年运维与电费=("首年运维与电费", "sum")
        )
        if not allocation.empty
        else pd.DataFrame(columns=["产品编号", "产品型号", "机型类别", "厂商代号", "采购台数", "补贴后采购支出", "首年运维与电费"])
    )
    purchase.to_csv(folder / f"{name}_采购汇总.csv", index=False, encoding="utf-8-sig")
    return allocation, site, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="减少算法多种子运行，仅用于开发检查")
    parser.add_argument("--skip-paper", action="store_true", help="仅求解并写入 02 结果/，跳过论文中文图表生成")
    args = parser.parse_args()
    start = time.perf_counter()
    ins = Instance.from_excel()
    logger.info("读取数据：%d产品，%d站点，%d可行分配弧", len(ins.pids), len(ins.sids), len(ins.arcs))
    metadata = {
        "task_id": "MATHWEEKLY-SOLVE-20261127-01",
        "raw_data_file": RAW_DATA.name,
        "raw_data_sha256": hashlib.sha256(RAW_DATA.read_bytes()).hexdigest(),
        "data_file": DATA.name,
        "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy_version,
        "static_year": 2027,
        "annual_budget": 4000,
        "procurement_cap": 3400,
        "coverage_factor": 0.92,
        "fit_rule": "matrix >= tau (cleaned headers, 0-100 scale)",
        "currency": "万元",
    }
    (RESULT / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    ins.policy.to_csv(RESULT / "policy_parameters_full.csv", index=False, encoding="utf-8-sig")
    ins.arc_records.drop(columns=["i", "j"]).to_csv(
        RESULT / "allocation_feasibility_1728.csv", index=False, encoding="utf-8-sig"
    )
    site_rows = []
    reason_keys = ["matrix_nonnegative", "fit", "load", "dof", "battery", "precision", "generalization"]
    for i, sid in enumerate(ins.sids):
        arcs = ins.site_arcs[i]
        maxcap = ins.U[i] * max([ins.q[ins.arcs[k][1]] for k in arcs] or [0.0])
        reasons = ins.arc_records[(ins.arc_records["i"] == i) & (~ins.arc_records["feasible"])]
        reason_counts = {key: int((~reasons[key]).sum()) for key in reason_keys}
        site_rows.append({
            "站点编号": sid,
            "场景类别": ins.sites.loc[sid, "场景类别"],
            "任务量": ins.D[i],
            "可行产品数": len(arcs),
            "满配最大有效产能": maxcap,
            "最大可覆盖任务量": min(ins.D[i], maxcap),
            "硬覆盖可行": maxcap >= ins.D[i],
            "硬覆盖不可行直接证据": "无可行产品" if not arcs else ("满配产能不足" if maxcap < ins.D[i] else ""),
            **{f"失败数_{k}": v for k, v in reason_counts.items()},
        })
    site_feasibility = pd.DataFrame(site_rows)
    site_feasibility.to_csv(RESULT / "hard_coverage_site_evidence.csv", index=False, encoding="utf-8-sig")

    hard_model = BaselineModel(ins, SolveConfig())
    for i in range(len(ins.sids)):
        hard_model.m.con({hard_model.h[i]: 1}, lb=ins.D[i])
    hard_result, hard_seconds = hard_model.m.solve(np.zeros(len(hard_model.m.names)), 60)
    empty_sids = site_feasibility.loc[site_feasibility["可行产品数"] == 0, "站点编号"].tolist()
    hard_log = pd.DataFrame([{
        "model": "清洗版数据硬全覆盖",
        "status": hard_result.status,
        "message": hard_result.message,
        "seconds": hard_seconds,
        "empty_sites": len(empty_sids),
        "empty_site_ids": "、".join(empty_sids),
        "certificate": f"{len(empty_sids)}站（{'、'.join(empty_sids)}）各自的所有产品组合均禁配，故对应站h_i=0<D_i；求解器状态仅作独立复核",
    }])
    hard_log.to_csv(RESULT / "hard_coverage_infeasibility.csv", index=False, encoding="utf-8-sig")
    logger.info("硬全覆盖：status=%s，无可行产品站点=%d", hard_result.status, (site_feasibility["可行产品数"] == 0).sum())

    scales, singles = get_scales(ins)
    single_rows = []
    single_solutions = {}
    for objective, (sol, log) in singles.items():
        single_solutions[objective] = sol
        single_rows.append({"目标": objective, **flat_metrics(sol), **{f"solver_{k}": v for k, v in log.items()}})
        save_solution_files(ins, f"single_{objective}", sol)
    cost_sol, cost_log = solve_objective(ins, "cost", coverage_target=scales["coverage"] - 1e-7)
    assert cost_sol and cost_sol["feasible"]
    single_solutions["cost_at_max_coverage"] = cost_sol
    single_rows.append({"目标": "cost_at_max_coverage", **flat_metrics(cost_sol), **{f"solver_{k}": v for k, v in cost_log.items()}})
    save_solution_files(ins, "single_cost_at_max_coverage", cost_sol)
    pd.DataFrame(single_rows).to_csv(RESULT / "single_objective_boundaries.csv", index=False, encoding="utf-8-sig")
    logger.info(
        "单目标：最大覆盖=%.3f，最大替代人力=%.3f，最大风险加权=%.3f，满覆盖最低年成本=%.3f",
        scales["coverage"], scales["labor"], scales["risk"], cost_sol["annual_cost"],
    )
    (RESULT / "baseline_scales.json").write_text(json.dumps(scales, indent=2), encoding="utf-8")
    logger.info("基础实验完成，耗时 %.2fs", time.perf_counter() - start)
    from experiments import run_all
    run_all(ins, scales, single_solutions, quick=args.quick)
    if not args.skip_paper:
        from q3_paper_assets import build_all as build_paper_assets
        build_paper_assets()
        logger.info("论文中文图表导出完成")
    logger.info("问题三完整流程完成，总耗时 %.2fs", time.perf_counter() - start)


if __name__ == "__main__":
    main()
