"""问题一 C：需求结构、基准可行性、供给缺口、瓶颈与反事实。

运行：在仓库根目录执行 python3 "03 问题一/01 代码/q1_demand_gap.py"
依赖：Python 3.11+、pandas 3.x、numpy、openpyxl；不依赖随机过程。
输入：01 数据/cleaned/附件1-4数据_清洗版.xlsx（由 clean_data.py 生成，原始 Excel 只读不改）
输出：03 问题一/02 结果/ 下以 q1_demand_、q1_gap_、q1_bottleneck_、
      q1_counterfactual_ 开头的 CSV 与 JSON 文件。
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
from pathlib import Path

import numpy as np
import pandas as pd

from clean_data import RAW_DATA, ensure_clean_data

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ensure_clean_data()
OUTPUT_DIR = ROOT / "03 问题一" / "02 结果"
CODE_VERSION = "q1-demand-gap-v2.0"
CAPACITY_FALLBACK = 0.92

SITE_RENAME = {
    "站点编号": "site_id",
    "场景类别": "scene",
    "站点名称": "site_name",
    "所在区域": "region",
    "经度(°E)": "longitude",
    "纬度(°N)": "latitude",
    "站点面积(m²)": "area",
    "日均任务量(单/日)": "demand",
    "可替代人力(人)": "labor",
    "危险等级": "hazard",
    "最低负载(kg)": "min_load",
    "服务时段": "service",
    "最低续航(h)": "min_endurance",
    "最高定位精度(mm)": "max_precision",
    "最低智能泛化分": "min_generalization",
    "最低自由度": "min_dof",
    "适配分阈值": "tau",
    "现有人工成本(万元/年)": "labor_cost",
    "单站点采购台数上限": "max_units",
    "可接受机型": "accepted_types",
}

PRODUCT_RENAME = {
    "产品编号": "product_id",
    "产品型号": "model",
    "机型类别": "category",
    "厂商代号": "manufacturer",
    "自由度(DOF)": "dof",
    "额定负载(kg)": "load",
    "移动速度(m/s)": "speed",
    "续航(h)": "endurance",
    "重复定位精度(mm)": "precision",
    "智能泛化评分(0-100)": "generalization",
    "防护等级": "ip",
    "防爆认证": "explosion",
    "单价(万元/台)": "price",
    "年运维(万元/台·年)": "maintenance",
    "质保(年)": "warranty",
    "TRL成熟度": "trl",
    "单台日均产能(单/日)": "nominal_capacity",
}

CONSTRAINTS = [
    ("ok_type", "可接受机型", "gap_type", "0/1"),
    ("ok_matrix", "附件3非-1", "gap_matrix", "0/1"),
    ("ok_score", "适配分≥阈值", "gap_score", "分"),
    ("ok_load", "额定负载", "gap_load", "kg"),
    ("ok_endurance", "续航", "gap_endurance", "h"),
    ("ok_precision", "重复定位精度", "gap_precision", "mm"),
    ("ok_generalization", "智能泛化", "gap_generalization", "分"),
    ("ok_dof", "自由度", "gap_dof", "个"),
    ("ok_ip", "防护等级", "gap_ip", "IP数值级差"),
    ("ok_explosion", "防爆认证", "gap_explosion", "0/1"),
    ("ok_trl", "TRL成熟度", "gap_trl", "级"),
    ("ok_area", "小面积站点履带限制", "gap_area", "0/1"),
    ("ok_r2_speed", "R2运行限速", "gap_r2_speed", "0/1"),
]

SITE_OUTPUT = {
    "site_id": "站点编号",
    "scene": "场景类别",
    "site_name": "站点名称",
    "region": "所在区域",
    "longitude": "经度(°E)",
    "latitude": "纬度(°N)",
    "area": "站点面积(m²)",
    "demand": "日均任务量(单/日)",
    "labor": "可替代人力(人)",
    "hazard": "危险等级",
    "min_load": "最低负载(kg)",
    "service": "服务时段",
    "min_endurance": "最低续航(h)",
    "max_precision": "最高定位精度(mm)",
    "min_generalization": "最低智能泛化分",
    "min_dof": "最低自由度",
    "tau": "适配分阈值(分)",
    "labor_cost": "现有人工成本(万元/年)",
    "max_units": "单站点采购台数上限(台)",
    "accepted_types": "可接受机型",
}

GAP_OUTPUT = {
    **SITE_OUTPUT,
    "score_threshold": "适配分合格线(分)",
    "demand_rank": "需求降序排名",
    "high_demand": "是否高需求站点",
    "matrix_candidate_count": "附件3非-1产品数",
    "feasible_count": "可行产品数|F_i|",
    "feasible_products": "可行产品集F_i",
    "best_products": "最高有效产能可行产品",
    "best_effective_capacity": "可行产品最高单台有效产能(单/日)",
    "min_required_units": "满足需求最低台数(台)",
    "full_supply": "满配有效供给U_i×0.92Cmax(单/日)",
    "covered_demand": "满配可覆盖任务量(单/日)",
    "task_gap": "任务缺口G_i(单/日)",
    "unit_gap": "产能不足台数缺口(台)",
    "coverage_rate": "满配任务覆盖率",
    "gap_type": "缺口类型",
}

written_files: list[str] = []


def clean_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result.columns = [str(column).replace("\n", "").strip() for column in result.columns]
    return result


def read_sheet(name: str) -> pd.DataFrame:
    return clean_columns(pd.read_excel(DATA_PATH, sheet_name=name, header=1))


def service_hours(value: str) -> float:
    if value == "24小时":
        return 24.0
    start, end = value.split("-")
    sh, sm = map(int, start.split(":"))
    eh, em = map(int, end.split(":"))
    return ((eh * 60 + em) - (sh * 60 + sm)) % (24 * 60) / 60.0


def join_ids(values) -> str:
    return ";".join(sorted(str(value) for value in values))


def write_csv(frame: pd.DataFrame, filename: str) -> None:
    path = OUTPUT_DIR / filename
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.6f", na_rep="")
    written_files.append(filename)


def load_data():
    products = read_sheet("01-附件1产品库").rename(columns=PRODUCT_RENAME)
    sites = read_sheet("02-附件2站点需求").rename(columns=SITE_RENAME)
    scores_wide = read_sheet("03-附件3适配矩阵")
    hazards = read_sheet("04-附件3b危险约束")
    policies = read_sheet("05-附件4政策参数")

    assert len(products) == 48 and products["product_id"].is_unique
    assert len(sites) == 36 and sites["site_id"].is_unique
    assert products["product_id"].tolist() == [f"R{i:03d}" for i in range(1, 49)]
    assert sites["site_id"].tolist() == [f"S{i:03d}" for i in range(1, 37)]
    assert set(scores_wide.columns[2:]) == set(products["product_id"])
    assert not sites[["site_id", "demand", "max_units", "accepted_types"]].isna().any().any()
    assert not products[["product_id", "category", "nominal_capacity"]].isna().any().any()

    products["ip_value"] = products["ip"].str.extract(r"(\d+)").astype(int)
    sites["accepted_set"] = sites["accepted_types"].map(lambda value: frozenset(value.split(";")))
    sites["score_threshold"] = sites["tau"].astype(float)
    sites["service_hours"] = sites["service"].map(service_hours)
    sites["is_24h"] = (sites["service"] == "24小时").astype(int)
    sites["demand_rank"] = sites["demand"].rank(method="min", ascending=False).astype(int)
    high_threshold = float(sites["demand"].quantile(0.75))
    sites["high_demand"] = (sites["demand"] >= high_threshold).astype(int)

    hazards = hazards[["危险等级", "最低防护等级", "是否强制防爆认证", "最低TRL"]].copy()
    hazards["min_ip"] = hazards["最低防护等级"].str.extract(r"(\d+)").astype(int)
    hazards["min_trl"] = hazards["最低TRL"].astype(int)
    hazards["explosion_required"] = hazards["危险等级"].eq("R5")
    sites = sites.merge(
        hazards[["危险等级", "min_ip", "min_trl", "explosion_required"]],
        left_on="hazard",
        right_on="危险等级",
        how="left",
        validate="many_to_one",
    ).drop(columns="危险等级")
    assert sites[["min_ip", "min_trl"]].notna().all().all()

    capacity_rows = policies.loc[policies["参数名称"] == "单台日均产能折算系数", "取值"]
    assert len(capacity_rows) == 1
    capacity_factor = float(capacity_rows.iloc[0])
    assert math.isclose(capacity_factor, CAPACITY_FALLBACK)

    scores = scores_wide.melt(
        id_vars=["站点编号"],
        value_vars=products["product_id"].tolist(),
        var_name="product_id",
        value_name="score",
    ).rename(columns={"站点编号": "site_id"})
    scores["score"] = pd.to_numeric(scores["score"], errors="raise")
    assert len(scores) == 1728
    assert set(scores["score"]).issubset({-1, *range(0, 101)})

    pairs = sites.assign(_key=1).merge(products.assign(_key=1), on="_key").drop(columns="_key")
    pairs = pairs.merge(scores, on=["site_id", "product_id"], how="left", validate="one_to_one")
    pairs = pairs.sort_values(["site_id", "product_id"]).reset_index(drop=True)
    assert len(pairs) == 1728 and pairs["score"].notna().all()
    return products, sites, pairs, capacity_factor, high_threshold


def evaluate(pairs: pd.DataFrame, capacity_factor: float) -> pd.DataFrame:
    result = pairs.copy()
    result["ok_type"] = [category in accepted for category, accepted in zip(result["category"], result["accepted_set"])]
    result["ok_matrix"] = result["score"] >= 0
    result["ok_score"] = result["score"] >= result["score_threshold"]
    result["ok_load"] = result["load"] >= result["min_load"]
    result["ok_endurance"] = result["endurance"] >= result["min_endurance"]
    result["ok_precision"] = result["precision"] <= result["max_precision"]
    result["ok_generalization"] = result["generalization"] >= result["min_generalization"]
    result["ok_dof"] = result["dof"] >= result["min_dof"]
    result["ok_ip"] = result["ip_value"] >= result["min_ip"]
    result["ok_explosion"] = ~result["explosion_required"] | result["explosion"].eq("是")
    result["ok_trl"] = result["trl"] >= result["min_trl"]
    result["ok_area"] = ~((result["area"] < 500) & result["category"].eq("履带特种"))
    result["r2_speed_cap"] = np.where(result["hazard"].eq("R2"), 1.0, np.nan)
    result["regulated_speed"] = np.where(
        result["hazard"].eq("R2"), np.minimum(result["speed"], 1.0), result["speed"]
    )
    result["ok_r2_speed"] = result["regulated_speed"] > 0

    result["gap_type"] = (~result["ok_type"]).astype(int)
    result["gap_matrix"] = (~result["ok_matrix"]).astype(int)
    result["gap_score"] = np.where(
        result["ok_matrix"], np.maximum(result["score_threshold"] - result["score"], 0), np.inf
    )
    result["gap_load"] = np.maximum(result["min_load"] - result["load"], 0)
    result["gap_endurance"] = np.maximum(result["min_endurance"] - result["endurance"], 0)
    result["gap_precision"] = np.maximum(result["precision"] - result["max_precision"], 0)
    result["gap_generalization"] = np.maximum(result["min_generalization"] - result["generalization"], 0)
    result["gap_dof"] = np.maximum(result["min_dof"] - result["dof"], 0)
    result["gap_ip"] = np.maximum(result["min_ip"] - result["ip_value"], 0)
    result["gap_explosion"] = (~result["ok_explosion"]).astype(int)
    result["gap_trl"] = np.maximum(result["min_trl"] - result["trl"], 0)
    result["gap_area"] = (~result["ok_area"]).astype(int)
    result["gap_r2_speed"] = (~result["ok_r2_speed"]).astype(int)

    nonredundant_items = [item for item in CONSTRAINTS if item[0] != "ok_matrix"]
    eval_pass = {
        key: ((~result["ok_matrix"]) | result["ok_score"] if key == "ok_score" else result[key])
        for key, _, _, _ in nonredundant_items
    }
    eval_df = pd.DataFrame(eval_pass, index=result.index)
    nr_keys = [item[0] for item in nonredundant_items]
    nr_labels = [item[1] for item in nonredundant_items]
    result["failed_count"] = len(nr_keys) - eval_df[nr_keys].sum(axis=1)
    result["failed_constraints"] = [
        ";".join(label for key, label in zip(nr_keys, nr_labels) if not bool(row[key]))
        for _, row in eval_df.iterrows()
    ]
    result["feasible"] = result[[item[0] for item in CONSTRAINTS]].all(axis=1)
    result["effective_capacity"] = capacity_factor * result["nominal_capacity"]
    result["required_units"] = np.where(
        result["feasible"], np.ceil(result["demand"] / result["effective_capacity"]), np.nan
    )
    return result


def summarise_sites(matrix: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, site in sites.iterrows():
        group = matrix.loc[matrix["site_id"] == site["site_id"]]
        feasible = group.loc[group["feasible"]]
        count = len(feasible)
        if count:
            best_capacity = float(feasible["effective_capacity"].max())
            best_products = feasible.loc[
                np.isclose(feasible["effective_capacity"], best_capacity), "product_id"
            ].tolist()
            min_units = int(math.ceil(site["demand"] / best_capacity))
            full_supply = float(site["max_units"] * best_capacity)
            task_gap = max(0.0, float(site["demand"] - full_supply))
            unit_gap = max(0, min_units - int(site["max_units"]))
            gap_type = "满配产能不足" if task_gap > 1e-9 else "无任务缺口"
        else:
            best_capacity = 0.0
            best_products = []
            min_units = pd.NA
            full_supply = 0.0
            task_gap = float(site["demand"])
            unit_gap = pd.NA
            gap_type = "无可行产品"
        record = site.drop(labels=["accepted_set", "min_ip", "min_trl", "explosion_required"]).to_dict()
        record.update(
            {
                "matrix_candidate_count": int(group["ok_matrix"].sum()),
                "feasible_count": count,
                "feasible_products": join_ids(feasible["product_id"]),
                "best_products": join_ids(best_products),
                "best_effective_capacity": best_capacity,
                "min_required_units": min_units,
                "full_supply": full_supply,
                "covered_demand": float(site["demand"] - task_gap),
                "task_gap": task_gap,
                "unit_gap": unit_gap,
                "coverage_rate": float((site["demand"] - task_gap) / site["demand"]),
                "gap_type": gap_type,
            }
        )
        records.append(record)
    return pd.DataFrame(records)


def make_demand_outputs(sites: pd.DataFrame, high_threshold: float):
    notes = pd.read_excel(DATA_PATH, sheet_name="00-说明", header=None)
    note_row = notes.loc[notes[0] == "日均任务量合计"].iloc[0]
    note_text = f"{note_row[1]} {note_row[2]}"
    note_labor = float(re.search(r"可替代人力合计\s*(\d+(?:\.\d+)?)", note_text).group(1))
    note_cost = float(re.search(r"人工成本合计\s*(\d+(?:\.\d+)?)", note_text).group(1))
    crosscheck = pd.DataFrame(
        [
            {"指标": "日均任务量合计", "说明页数值": 2467.0, "明细重算数值": sites["demand"].sum(), "单位": "单/日"},
            {"指标": "可替代人力合计", "说明页数值": note_labor, "明细重算数值": sites["labor"].sum(), "单位": "人"},
            {"指标": "现有人工成本合计", "说明页数值": note_cost, "明细重算数值": sites["labor_cost"].sum(), "单位": "万元/年"},
        ]
    )
    crosscheck["明细减说明页"] = crosscheck["明细重算数值"] - crosscheck["说明页数值"]
    crosscheck["采用口径"] = "清洗版36站明细重算（表头归位后人工成本与说明页2498一致）"
    write_csv(crosscheck, "q1_demand_source_crosscheck.csv")

    detail = sites.copy()
    detail["适配分合格线(分)"] = detail["score_threshold"]
    detail["需求占比"] = detail["demand"] / detail["demand"].sum()
    detail = detail.sort_values(["demand", "site_id"], ascending=[False, True])
    detail["需求累计占比"] = detail["需求占比"].cumsum()
    detail["是否高需求站点"] = detail["high_demand"]
    detail["服务时长(h)"] = detail["service_hours"]
    detail["是否24小时双班"] = detail["is_24h"]
    detail["单位面积任务量(单/日·百m²)"] = 100 * detail["demand"] / detail["area"]
    detail["人均日任务量(单/人·日)"] = detail["demand"] / detail["labor"]
    detail["单任务人工成本(元/单)"] = 10000 * detail["labor_cost"] / (365 * detail["demand"])
    columns = [
        "site_id", "scene", "site_name", "region", "longitude", "latitude", "area", "demand",
        "demand_rank", "需求占比", "需求累计占比", "是否高需求站点", "labor", "labor_cost",
        "人均日任务量(单/人·日)", "单任务人工成本(元/单)", "hazard", "service", "服务时长(h)",
        "是否24小时双班", "单位面积任务量(单/日·百m²)", "min_load", "min_endurance",
        "max_precision", "min_generalization", "min_dof", "tau", "适配分合格线(分)",
        "max_units", "accepted_types",
    ]
    output = detail[columns].rename(columns=SITE_OUTPUT).sort_values("站点编号")
    write_csv(output, "q1_demand_station_detail.csv")

    group_records = []
    dimensions = [("场景类别", "scene"), ("所在区域", "region"), ("危险等级", "hazard"), ("服务时段", "service")]
    for dimension, key in dimensions:
        for group_name, group in sites.groupby(key, sort=True):
            group_records.append(
                {
                    "分析维度": dimension,
                    "分组": group_name,
                    "站点数": len(group),
                    "日均任务量合计(单/日)": group["demand"].sum(),
                    "任务量占比": group["demand"].sum() / sites["demand"].sum(),
                    "站点任务量均值(单/日)": group["demand"].mean(),
                    "站点任务量中位数(单/日)": group["demand"].median(),
                    "站点任务量最大值(单/日)": group["demand"].max(),
                    "可替代人力合计(人)": group["labor"].sum(),
                    "人工成本合计(万元/年)": group["labor_cost"].sum(),
                    "面积合计(m²)": group["area"].sum(),
                    "最低负载均值(kg)": group["min_load"].mean(),
                    "最低续航均值(h)": group["min_endurance"].mean(),
                    "最高定位精度上限均值(mm)": group["max_precision"].mean(),
                    "最低泛化分均值": group["min_generalization"].mean(),
                    "最低自由度数均值": group["min_dof"].mean(),
                    "适配合格线均值(分)": group["score_threshold"].mean(),
                    "24小时站点数": group["is_24h"].sum(),
                    "高需求站点数": group["high_demand"].sum(),
                }
            )
    groups = pd.DataFrame(group_records)
    write_csv(groups, "q1_demand_structure_summary.csv")
    write_csv(groups.loc[groups["分析维度"] == "场景类别"].drop(columns="分析维度"), "q1_demand_scenario_summary.csv")

    shares = sites["demand"] / sites["demand"].sum()
    scene_shares = sites.groupby("scene")["demand"].sum() / sites["demand"].sum()
    sorted_shares = shares.sort_values(ascending=False)
    gini = (2 * sum((i + 1) * value for i, value in enumerate(sorted(shares))) / len(shares) - (len(shares) + 1) / len(shares))
    concentration = pd.DataFrame(
        [
            ("高需求判定阈值", "36站日均任务量第75百分位（线性插值）", high_threshold, "单/日"),
            ("高需求站点数", "日均任务量≥第75百分位", int(sites["high_demand"].sum()), "站"),
            ("站点需求HHI", "各站任务量占比平方和", float((shares**2).sum()), "无量纲"),
            ("场景需求HHI", "各场景任务量占比平方和", float((scene_shares**2).sum()), "无量纲"),
            ("站点需求CR4", "任务量最高4站的需求占比", float(sorted_shares.head(4).sum()), "比例"),
            ("站点需求Gini", "36站任务量Gini系数", float(gini), "无量纲"),
            ("总日均任务量", "36站合计", float(sites["demand"].sum()), "单/日"),
            ("总可替代人力", "36站合计", float(sites["labor"].sum()), "人"),
            ("总人工成本", "36站合计", float(sites["labor_cost"].sum()), "万元/年"),
        ],
        columns=["指标", "口径", "数值", "单位"],
    )
    write_csv(concentration, "q1_demand_concentration.csv")

    corr_records = []
    variables = {"demand": "日均任务量", "labor": "可替代人力", "labor_cost": "人工成本", "area": "站点面积", "min_load": "最低负载"}
    for method in ["pearson", "spearman"]:
        for left_key, left_name in variables.items():
            for right_key, right_name in variables.items():
                if left_key >= right_key:
                    continue
                corr_records.append(
                    {
                        "相关方法": method,
                        "变量1": left_name,
                        "变量2": right_name,
                        "样本数": len(sites),
                        "相关系数": sites[left_key].corr(sites[right_key], method=method),
                    }
                )
    write_csv(pd.DataFrame(corr_records), "q1_demand_correlations.csv")


def make_gap_outputs(summary: pd.DataFrame, high_threshold: float):
    columns = list(GAP_OUTPUT)
    station = summary[columns].rename(columns=GAP_OUTPUT).sort_values("站点编号")
    write_csv(station, "q1_gap_station_detail.csv")

    records = []
    for scene, group in summary.groupby("scene", sort=True):
        uniq_prods = set()
        for s in group["feasible_products"]:
            if s:
                uniq_prods.update(str(s).split(";"))
        mean_feas = float(group["feasible_count"].mean())
        scene_dem = float(group["demand"].sum())
        records.append(
            {
                "场景类别": scene,
                "站点数": len(group),
                "日均任务量(单/日)": scene_dem,
                "需求占比": scene_dem / summary["demand"].sum(),
                "高需求站点数": group["high_demand"].sum(),
                "无可行产品站点数": int((group["feasible_count"] == 0).sum()),
                "满配产能不足站点数": int((group["gap_type"] == "满配产能不足").sum()),
                "无任务缺口站点数": int((group["gap_type"] == "无任务缺口").sum()),
                "可行产品数均值": mean_feas,
                "场景可行产品种数": len(uniq_prods),
                "供给紧张度(任务/可行弧)": scene_dem / max(float(group["feasible_count"].sum()), 1.0),
                "供给紧张度(任务/均值可行)": scene_dem / mean_feas if mean_feas > 0 else np.nan,
                "可行产品数最小值": group["feasible_count"].min(),
                "可行产品数最大值": group["feasible_count"].max(),
                "满配有效供给(单/日)": group["full_supply"].sum(),
                "满配可覆盖任务量(单/日)": group["covered_demand"].sum(),
                "任务缺口合计(单/日)": group["task_gap"].sum(),
                "任务缺口率": group["task_gap"].sum() / scene_dem,
                "满配任务覆盖率": group["covered_demand"].sum() / scene_dem,
                "产能不足台数缺口合计(台)": group["unit_gap"].dropna().sum(),
            }
        )
    scenario_summary = pd.DataFrame(records)
    write_csv(scenario_summary, "q1_gap_scenario_summary.csv")

    high = station.loc[(station["是否高需求站点"] == 1) & (station["任务缺口G_i(单/日)"] > 0)].copy()
    high["高需求阈值(单/日)"] = high_threshold
    high["任务缺口率"] = high["任务缺口G_i(单/日)"] / high["日均任务量(单/日)"]
    high = high.sort_values(["任务缺口G_i(单/日)", "站点编号"], ascending=[False, True])
    write_csv(high, "q1_gap_high_demand_shortage.csv")
    return station, scenario_summary, high


def make_bottleneck_outputs(matrix: pd.DataFrame):
    output_columns = [
        "site_id", "scene", "hazard", "demand", "score_threshold", "product_id", "model", "category",
        "score", "load", "min_load", "endurance", "min_endurance", "precision", "max_precision",
        "generalization", "min_generalization", "dof", "min_dof", "ip", "min_ip", "explosion",
        "explosion_required", "trl", "min_trl", "speed", "r2_speed_cap", "regulated_speed", "area",
        "nominal_capacity", "effective_capacity",
    ] + [item[0] for item in CONSTRAINTS] + [
        "failed_count", "failed_constraints", "feasible", "required_units"
    ]
    matrix_output = matrix[output_columns].copy()
    bool_columns = [item[0] for item in CONSTRAINTS] + ["explosion_required", "feasible"]
    matrix_output[bool_columns] = matrix_output[bool_columns].astype(int)
    matrix_output = matrix_output.rename(
        columns={
            "site_id": "站点编号", "scene": "场景类别", "hazard": "危险等级", "demand": "日均任务量(单/日)",
            "score_threshold": "适配分合格线", "product_id": "产品编号", "model": "产品型号",
            "category": "机型类别", "score": "附件3适配分", "load": "额定负载(kg)",
            "min_load": "最低负载(kg)", "endurance": "续航(h)", "min_endurance": "最低续航(h)",
            "precision": "重复定位精度(mm)", "max_precision": "最高定位精度(mm)",
            "generalization": "智能泛化评分", "min_generalization": "最低智能泛化分", "dof": "自由度",
            "min_dof": "最低自由度", "ip": "防护等级", "min_ip": "最低IP数值", "explosion": "防爆认证",
            "explosion_required": "是否强制防爆", "trl": "TRL成熟度", "min_trl": "最低TRL",
            "speed": "产品最大速度(m/s)", "r2_speed_cap": "R2运行速度上限(m/s)",
            "regulated_speed": "核定运行速度(m/s)", "area": "站点面积(m²)",
            "nominal_capacity": "标称单台日均产能(单/日)", "effective_capacity": "有效单台日均产能(单/日)",
            "failed_count": "失败约束数", "failed_constraints": "失败约束清单", "feasible": "基准可行",
            "required_units": "该产品满足需求最低台数(台)",
            **{key: f"通过_{label}" for key, label, _, _ in CONSTRAINTS},
        }
    )
    write_csv(matrix_output, "q1_bottleneck_constraint_matrix.csv")

    stats = []
    for key, label, _, unit in CONSTRAINTS:
        if key == "ok_score":
            failed = matrix["ok_matrix"] & (~matrix[key])
            denom = max(int(matrix["ok_matrix"].sum()), 1)
            rate = float(failed.sum() / denom)
        else:
            failed = ~matrix[key]
            rate = float(failed.mean())
        single_mask = pd.Series(False, index=matrix.index) if key == "ok_matrix" else (failed & matrix["failed_count"].eq(1))
        joint_mask = (~failed & False) if key == "ok_matrix" else (failed & matrix["failed_count"].ge(2))
        if key == "ok_matrix":
            joint_mask = failed
        stats.append(
            {
                "约束": label,
                "差距单位": unit,
                "失败组合数": int(failed.sum()),
                "失败率": rate,
                "单项失败组合数": int(single_mask.sum()),
                "联合失败组合数": int(joint_mask.sum()),
                "失败涉及站点数": int(matrix.loc[failed, "site_id"].nunique()),
                "唯一失败后解锁组合数": int(single_mask.sum()),
                "唯一失败涉及站点数": int(matrix.loc[single_mask, "site_id"].nunique()),
            }
        )
    write_csv(pd.DataFrame(stats), "q1_bottleneck_constraint_stats.csv")

    patterns = matrix.copy()
    patterns["失败模式"] = patterns["failed_constraints"].replace("", "无失败（基准可行）")
    pattern_output = patterns.groupby("失败模式", as_index=False).agg(
        产品组合数=("product_id", "size"), 涉及站点数=("site_id", "nunique")
    )
    pattern_output["组合占比"] = pattern_output["产品组合数"] / len(matrix)
    pattern_output = pattern_output.sort_values(["产品组合数", "失败模式"], ascending=[False, True])
    write_csv(pattern_output, "q1_bottleneck_failure_patterns.csv")

    site_records = []
    nr_constraints = [item for item in CONSTRAINTS if item[0] != "ok_matrix"]
    for site_id, group in matrix.groupby("site_id", sort=True):
        failure_counts = {
            label: int((group["ok_matrix"] & ~group[key]).sum() if key == "ok_score" else (~group[key]).sum())
            for key, label, _, _ in nr_constraints
        }
        ranked = sorted(failure_counts, key=lambda label: (-failure_counts[label], label))
        top_all_label = ranked[0] if failure_counts[ranked[0]] > 0 else "无瓶颈（全通过）"
        nonnegative = group.loc[group["ok_matrix"]]
        nonnegative_counts = {label: int((~nonnegative[key]).sum()) for key, label, _, _ in nr_constraints}
        nonnegative_ranked = sorted(nonnegative_counts, key=lambda label: (-nonnegative_counts[label], label))
        top_nn_label = nonnegative_ranked[0] if nonnegative_counts[nonnegative_ranked[0]] > 0 else "无瓶颈（非-1候选全通过）"
        one_failure = group.loc[group["failed_count"] == 1]
        site_records.append(
            {
                "站点编号": site_id,
                "场景类别": group["scene"].iloc[0],
                "可行产品数": int(group["feasible"].sum()),
                "单项失败组合数": int(group["failed_count"].eq(1).sum()),
                "联合失败组合数": int(group["failed_count"].ge(2).sum()),
                "首要瓶颈_全部48款": top_all_label,
                "首要瓶颈失败产品数_全部48款": failure_counts[ranked[0]],
                "首要瓶颈_附件3非-1候选": top_nn_label,
                "首要瓶颈失败产品数_附件3非-1候选": nonnegative_counts[nonnegative_ranked[0]],
                "仅差一项约束的失败分布": ";".join(
                    f"{label}:{int(((one_failure['ok_matrix'] & ~one_failure[key]) if key == 'ok_score' else (~one_failure[key])).sum())}"
                    for key, label, _, _ in nr_constraints
                    if ((one_failure["ok_matrix"] & ~one_failure[key]) if key == "ok_score" else (~one_failure[key])).any()
                ),
            }
        )
    write_csv(pd.DataFrame(site_records), "q1_bottleneck_site_summary.csv")

    minimum_records = []
    nr_keys = [item[0] for item in nr_constraints]
    for site_id, group in matrix.groupby("site_id", sort=True):
        for key, label, gap_key, unit in nr_constraints:
            other_keys = [other for other in nr_keys if other != key]
            other_ok = pd.DataFrame(
                {ok: ((~group["ok_matrix"]) | group["ok_score"]) if ok == "ok_score" else group[ok] for ok in other_keys},
                index=group.index,
            ).all(axis=1)
            if key == "ok_score":
                other_ok = other_ok & group["ok_matrix"]
            candidates = group.loc[other_ok]
            finite = candidates.loc[np.isfinite(candidates[gap_key])]
            if finite.empty:
                minimum = np.nan
                closest = ""
            else:
                minimum = float(finite[gap_key].min())
                closest = join_ids(finite.loc[np.isclose(finite[gap_key], minimum), "product_id"])
            minimum_records.append(
                {
                    "站点编号": site_id,
                    "场景类别": group["scene"].iloc[0],
                    "约束": label,
                    "单位": unit,
                    "通过其余全部约束的候选数": len(candidates),
                    "最小剩余差距": minimum,
                    "最小差距产品": closest,
                    "解释": "0表示存在仅通过其余约束且本约束也通过的产品；空值表示无其余约束全通过且差距可量化的产品",
                }
            )
    write_csv(pd.DataFrame(minimum_records), "q1_bottleneck_min_gaps.csv")


def counterfactual_matrices(base_pairs: pd.DataFrame):
    scenarios = {}

    load = base_pairs.copy()
    load["load"] = np.maximum(load["load"], load["min_load"])
    scenarios["CF1_仅负载提升至站点门槛"] = load

    precision = base_pairs.copy()
    precision["precision"] = np.minimum(precision["precision"], precision["max_precision"])
    scenarios["CF2_仅定位精度提升至站点门槛"] = precision

    endurance = base_pairs.copy()
    endurance["endurance"] = np.maximum(endurance["endurance"], endurance["min_endurance"])
    scenarios["CF3_仅续航提升至站点门槛"] = endurance

    gen = base_pairs.copy()
    gen["generalization"] = np.maximum(gen["generalization"], gen["min_generalization"])
    scenarios["CF4_仅智能泛化提升至站点门槛"] = gen

    score = base_pairs.copy()
    score["score"] = np.where(
        score["score"] >= 0, np.maximum(score["score"], score["score_threshold"]), score["score"]
    )
    scenarios["CF5_仅非-1适配分提升至站点阈值"] = score

    safety = base_pairs.copy()
    safety["trl"] = np.maximum(safety["trl"], safety["min_trl"])
    safety["ip_value"] = np.maximum(safety["ip_value"], safety["min_ip"])
    rule_ok = (
        np.array([cat in acc for cat, acc in zip(safety["category"], safety["accepted_set"])], dtype=bool)
        & (~safety["explosion_required"] | safety["explosion"].eq("是")).to_numpy(bool)
        & (safety["ip_value"] >= safety["min_ip"]).to_numpy(bool)
        & (safety["trl"] >= safety["min_trl"]).to_numpy(bool)
    )
    safety["score"] = np.where(
        safety["score"] >= 0, safety["score"], np.where(rule_ok, safety["score_threshold"], -1.0)
    )
    scenarios["CF6_仅TRL与防护提升至危险等级门槛"] = safety

    combined = load.copy()
    combined["dof"] = np.maximum(combined["dof"], combined["min_dof"])
    combined["endurance"] = np.maximum(combined["endurance"], combined["min_endurance"])
    combined["precision"] = np.minimum(combined["precision"], combined["max_precision"])
    combined["generalization"] = np.maximum(combined["generalization"], combined["min_generalization"])
    combined["score"] = np.where(
        combined["score"] >= 0, np.maximum(combined["score"], combined["score_threshold"]), combined["score"]
    )
    scenarios["CF7_非安全性能门槛组合提升"] = combined
    return scenarios


def make_counterfactual_outputs(base_pairs, base_matrix, base_summary, sites, capacity_factor):
    detail_records = []
    summary_records = []
    unlocked_records = []
    scenario_matrices = {}
    base_feasible_keys = set(
        zip(base_matrix.loc[base_matrix["feasible"], "site_id"], base_matrix.loc[base_matrix["feasible"], "product_id"])
    )
    base_index = base_summary.set_index("site_id")
    total_demand = float(sites["demand"].sum())
    total_baseline_gap = float(base_summary["task_gap"].sum())

    for scenario, modified_pairs in counterfactual_matrices(base_pairs).items():
        matrix = evaluate(modified_pairs, capacity_factor)
        summary = summarise_sites(matrix, sites)
        scenario_matrices[scenario] = (matrix, summary)
        cf_index = summary.set_index("site_id")
        new_pairs = matrix.loc[matrix["feasible"] & ~matrix.apply(
            lambda row: (row["site_id"], row["product_id"]) in base_feasible_keys, axis=1
        )]
        for _, row in new_pairs.iterrows():
            unlocked_records.append(
                {
                    "反事实情景": scenario, "站点编号": row["site_id"], "场景类别": row["scene"],
                    "产品编号": row["product_id"], "产品型号": row["model"], "机型类别": row["category"],
                    "基准失败约束": base_matrix.loc[
                        base_matrix["site_id"].eq(row["site_id"]) & base_matrix["product_id"].eq(row["product_id"]),
                        "failed_constraints",
                    ].iloc[0],
                    "反事实有效产能(单/日)": row["effective_capacity"],
                }
            )
        for site_id in sites["site_id"]:
            base = base_index.loc[site_id]
            cf = cf_index.loc[site_id]
            base_products = set(base["feasible_products"].split(";")) if base["feasible_products"] else set()
            cf_products = set(cf["feasible_products"].split(";")) if cf["feasible_products"] else set()
            new_products = sorted(cf_products - base_products)
            both_nonempty = base["feasible_count"] > 0 and cf["feasible_count"] > 0
            detail_records.append(
                {
                    "反事实情景": scenario, "站点编号": site_id, "场景类别": base["scene"],
                    "基准可行产品数": base["feasible_count"], "反事实可行产品数": cf["feasible_count"],
                    "新增可行产品数": len(new_products), "新增可行产品": join_ids(new_products),
                    "空集解锁": int(base["feasible_count"] == 0 and cf["feasible_count"] > 0),
                    "基准满配供给(单/日)": base["full_supply"], "反事实满配供给(单/日)": cf["full_supply"],
                    "基准任务缺口(单/日)": base["task_gap"], "反事实任务缺口(单/日)": cf["task_gap"],
                    "恢复任务量(单/日)": base["task_gap"] - cf["task_gap"],
                    "基准产能不足台数缺口(台)": base["unit_gap"], "反事实产能不足台数缺口(台)": cf["unit_gap"],
                    "台数缺口减少(台)": (base["unit_gap"] - cf["unit_gap"]) if both_nonempty else pd.NA,
                    "任务缺口完全消除": int(base["task_gap"] > 0 and cf["task_gap"] <= 1e-9),
                }
            )
        summary_records.append(
            {
                "反事实情景": scenario,
                "调整内容": scenario.split("_", 1)[1],
                "其他约束": "保持基准不变；附件3的-1始终保持不可行",
                "基准任务缺口(单/日)": total_baseline_gap,
                "反事实任务缺口(单/日)": summary["task_gap"].sum(),
                "恢复任务量(单/日)": total_baseline_gap - summary["task_gap"].sum(),
                "恢复任务量占总需求比例": (total_baseline_gap - summary["task_gap"].sum()) / total_demand,
                "新增可行产品组合数": len(new_pairs),
                "空集解锁站点数": int(((base_summary["feasible_count"] == 0) & (summary["feasible_count"] > 0)).sum()),
                "任务缺口完全消除站点数": int(((base_summary["task_gap"] > 0) & (summary["task_gap"] <= 1e-9)).sum()),
                "反事实无可行产品站点数": int((summary["feasible_count"] == 0).sum()),
                "反事实满配产能不足站点数": int((summary["gap_type"] == "满配产能不足").sum()),
            }
        )
    detail = pd.DataFrame(detail_records)
    cf_summary = pd.DataFrame(summary_records)
    write_csv(cf_summary, "q1_counterfactual_summary.csv")
    write_csv(detail, "q1_counterfactual_station_detail.csv")
    write_csv(pd.DataFrame(unlocked_records), "q1_counterfactual_unlocked_products.csv")
    return detail, cf_summary, scenario_matrices


def make_removal_outputs(base_pairs, base_matrix, base_summary, sites, capacity_factor):
    base_index = base_summary.set_index("site_id")
    detail_records = []
    product_records = []
    for product_id in base_pairs["product_id"].drop_duplicates().sort_values():
        reduced_pairs = base_pairs.loc[base_pairs["product_id"] != product_id].copy()
        matrix = evaluate(reduced_pairs, capacity_factor)
        summary = summarise_sites(matrix, sites)
        removed_index = summary.set_index("site_id")
        new_empty = 0
        new_shortage = 0
        affected_sites = 0
        incremental_gap = 0.0
        incremental_units = 0.0
        maximum_site_gap = 0.0
        for site_id in sites["site_id"]:
            base = base_index.loc[site_id]
            removed = removed_index.loc[site_id]
            was_feasible = bool(base_matrix.loc[
                base_matrix["site_id"].eq(site_id) & base_matrix["product_id"].eq(product_id), "feasible"
            ].iloc[0])
            became_empty = base["feasible_count"] > 0 and removed["feasible_count"] == 0
            became_shortage = base["task_gap"] <= 1e-9 and removed["task_gap"] > 1e-9
            gap_increase = float(removed["task_gap"] - base["task_gap"])
            both_nonempty = base["feasible_count"] > 0 and removed["feasible_count"] > 0
            unit_increase = float(removed["unit_gap"] - base["unit_gap"]) if both_nonempty else np.nan
            new_empty += int(became_empty)
            new_shortage += int(became_shortage)
            affected_sites += int(removed["feasible_count"] < base["feasible_count"])
            incremental_gap += gap_increase
            incremental_units += unit_increase if np.isfinite(unit_increase) else 0.0
            maximum_site_gap = max(maximum_site_gap, gap_increase)
            detail_records.append(
                {
                    "移除产品编号": product_id, "站点编号": site_id, "场景类别": base["scene"],
                    "该产品基准可行": int(was_feasible), "基准可行产品数": base["feasible_count"],
                    "移除后可行产品数": removed["feasible_count"], "新增无可行产品站点": int(became_empty),
                    "基准满配供给(单/日)": base["full_supply"], "移除后满配供给(单/日)": removed["full_supply"],
                    "基准任务缺口(单/日)": base["task_gap"], "移除后任务缺口(单/日)": removed["task_gap"],
                    "新增任务缺口(单/日)": gap_increase, "新增产能不足台数缺口(台)": unit_increase,
                }
            )
        if new_empty:
            criticality = "无可行替代风险"
        elif incremental_gap > 1e-9:
            criticality = "产能关键"
        elif affected_sites:
            criticality = "可选性关键"
        else:
            criticality = "可完全替代"
        product_records.append(
            {
                "移除产品编号": product_id,
                "产品型号": base_pairs.loc[base_pairs["product_id"] == product_id, "model"].iloc[0],
                "机型类别": base_pairs.loc[base_pairs["product_id"] == product_id, "category"].iloc[0],
                "基准可行站点数": int(base_matrix.loc[base_matrix["product_id"] == product_id, "feasible"].sum()),
                "受影响站点数": affected_sites,
                "新增无可行产品站点数": new_empty,
                "新增任务缺口站点数": new_shortage,
                "新增任务缺口合计(单/日)": incremental_gap,
                "最大单站新增任务缺口(单/日)": maximum_site_gap,
                "新增产能不足台数缺口合计(台)": incremental_units,
                "移除后总任务缺口(单/日)": summary["task_gap"].sum(),
                "产品关键性类别": criticality,
            }
        )
    detail = pd.DataFrame(detail_records)
    products = pd.DataFrame(product_records).sort_values(
        ["新增无可行产品站点数", "新增任务缺口合计(单/日)", "受影响站点数", "移除产品编号"],
        ascending=[False, False, False, True],
    )
    products["关键性排序"] = range(1, len(products) + 1)
    write_csv(products, "q1_counterfactual_product_removal.csv")
    write_csv(detail, "q1_counterfactual_removal_station_detail.csv")

    type_records = []
    for cat in sorted(base_pairs["category"].unique()):
        reduced_pairs = base_pairs.loc[base_pairs["category"] != cat].copy()
        mat_t = evaluate(reduced_pairs, capacity_factor)
        sum_t = summarise_sites(mat_t, sites)
        new_empty = int(((base_summary["feasible_count"] > 0) & (sum_t["feasible_count"] == 0)).sum())
        gap_inc = float(sum_t["task_gap"].sum() - base_summary["task_gap"].sum())
        aff_sites = int((sum_t["feasible_count"] < base_summary["feasible_count"]).sum())
        zero_feas_cnt = int((base_matrix.loc[base_matrix["category"] == cat].groupby("product_id")["feasible"].sum() == 0).sum())
        type_records.append({
            "移除机型类别": cat,
            "类内产品数": int(base_pairs.loc[base_pairs["category"] == cat, "product_id"].nunique()),
            "基准零可行站点数产品数": zero_feas_cnt,
            "受影响站点数": aff_sites,
            "新增无可行产品站点数": new_empty,
            "新增任务缺口合计(单/日)": gap_inc,
            "移除后总任务缺口(单/日)": float(sum_t["task_gap"].sum()),
        })
    write_csv(pd.DataFrame(type_records).sort_values("新增任务缺口合计(单/日)", ascending=False), "q1_counterfactual_type_removal.csv")
    return products, detail


def make_validation_outputs(
    products, sites, base_pairs, base_matrix, base_summary, gap_station, gap_scenario, high,
    cf_detail, cf_summary, removal_products, removal_detail, high_threshold,
):
    checks = []

    def add(check_id, category, expected, actual, passed, detail=""):
        checks.append(
            {"校验ID": check_id, "类别": category, "预期": expected, "实际": actual,
             "是否通过": int(bool(passed)), "说明": detail}
        )

    add("N01", "数量", "48款唯一产品", products["product_id"].nunique(), len(products) == 48 and products["product_id"].is_unique)
    add("N02", "数量", "36个唯一站点", sites["site_id"].nunique(), len(sites) == 36 and sites["site_id"].is_unique)
    add("N03", "数量", "36×48=1728组合", len(base_pairs), len(base_pairs) == 1728)
    add("N04", "数量", "36站缺口明细", len(gap_station), len(gap_station) == 36)
    add("N05", "原始数据", "表头归位后任务量、人力与人工成本均与说明页一致", f"{sites['demand'].sum()}、{sites['labor'].sum()}、{sites['labor_cost'].sum()}", sites["demand"].sum() == 2467 and sites["labor"].sum() == 240 and sites["labor_cost"].sum() == 2498, "清洗版36站人工成本合计2498万元/年与说明页精确一致")
    feasible = base_matrix.loc[base_matrix["feasible"]]
    add("F01", "硬约束", "所有入选组合附件3非-1", int((feasible["score"] >= 0).sum()), (feasible["score"] >= 0).all(), f"可行组合{len(feasible)}条")
    add("F02", "硬约束", "所有入选组合适配分≥阈值", int((feasible["score"] >= feasible["score_threshold"]).sum()), (feasible["score"] >= feasible["score_threshold"]).all())
    for key, label, _, _ in CONSTRAINTS:
        add(f"F_{key}", "硬约束", f"所有入选组合通过{label}", int(feasible[key].sum()), feasible[key].all())
    add("C01", "有效产能", "有效产能=0.92×标称产能", float(np.max(np.abs(base_matrix["effective_capacity"] - 0.92 * base_matrix["nominal_capacity"]))), np.allclose(base_matrix["effective_capacity"], 0.92 * base_matrix["nominal_capacity"]), "实际列为最大绝对误差")
    feasible_counts = base_matrix.groupby("site_id")["feasible"].sum()
    summary_counts = base_summary.set_index("site_id")["feasible_count"]
    add("C02", "集合守恒", "逐站|F_i|与矩阵一致", int((feasible_counts == summary_counts).sum()), (feasible_counts == summary_counts).all(), "应等于36站")
    empty = base_summary["feasible_count"] == 0
    add("C03", "空集语义", "F_i为空时供给0、G_i=D_i、台数缺口空", int((empty & base_summary["full_supply"].eq(0) & base_summary["task_gap"].eq(base_summary["demand"]) & base_summary["unit_gap"].isna()).sum()), (base_summary.loc[empty, "full_supply"] == 0).all() and (base_summary.loc[empty, "task_gap"] == base_summary.loc[empty, "demand"]).all() and base_summary.loc[empty, "unit_gap"].isna().all(), f"空集{int(empty.sum())}站")
    nonempty = ~empty
    expected_units = np.ceil(base_summary.loc[nonempty, "demand"] / base_summary.loc[nonempty, "best_effective_capacity"])
    add("C04", "台数计算", "最低台数=ceil(D/(0.92Cmax))", float(np.max(np.abs(base_summary.loc[nonempty, "min_required_units"].astype(float) - expected_units))), np.allclose(base_summary.loc[nonempty, "min_required_units"].astype(float), expected_units), "实际列为最大绝对误差")
    expected_unit_gap = np.maximum(expected_units - base_summary.loc[nonempty, "max_units"], 0)
    add("C05", "台数计算", "仅非空集计算产能不足台数缺口", float(np.max(np.abs(base_summary.loc[nonempty, "unit_gap"].astype(float) - expected_unit_gap))), np.allclose(base_summary.loc[nonempty, "unit_gap"].astype(float), expected_unit_gap), "实际列为最大绝对误差")
    conservation = base_summary["covered_demand"] + base_summary["task_gap"] - base_summary["demand"]
    add("C06", "任务守恒", "覆盖任务+任务缺口=需求", float(conservation.abs().max()), np.allclose(conservation, 0), "实际列为最大绝对误差")
    expected_scene = base_summary.groupby("scene")[["demand", "full_supply", "covered_demand", "task_gap"]].sum().sort_index()
    actual_scene = gap_scenario.set_index("场景类别")[["日均任务量(单/日)", "满配有效供给(单/日)", "满配可覆盖任务量(单/日)", "任务缺口合计(单/日)"]].sort_index()
    scene_error = float(np.max(np.abs(expected_scene.to_numpy() - actual_scene.to_numpy())))
    add("C07", "任务守恒", "7场景需求、供给、覆盖、缺口与36站聚合一致且总量守恒", scene_error, np.allclose(expected_scene.to_numpy(), actual_scene.to_numpy()) and math.isclose(gap_scenario["日均任务量(单/日)"].sum(), sites["demand"].sum()) and math.isclose(gap_scenario["任务缺口合计(单/日)"].sum(), base_summary["task_gap"].sum()), "实际列为四类指标最大绝对误差")
    expected_high = int(((base_summary["demand"] >= high_threshold) & (base_summary["task_gap"] > 0)).sum())
    add("H01", "清单数量", "高需求且G_i>0的站点全部入清单", len(high), len(high) == expected_high, f"阈值{high_threshold}单/日")

    add("CF01", "反事实数量", "7个独立情景×36站=252行", len(cf_detail), len(cf_detail) == 252 and cf_detail["反事实情景"].nunique() == 7)
    for scenario, group in cf_detail.groupby("反事实情景"):
        conservation_cf = group["基准任务缺口(单/日)"] - group["反事实任务缺口(单/日)"] - group["恢复任务量(单/日)"]
        add(f"CF_{scenario}", "反事实守恒", "基准缺口-反事实缺口=恢复任务量且恢复量≥0", float(conservation_cf.abs().max()), np.allclose(conservation_cf, 0) and (group["恢复任务量(单/日)"] >= -1e-9).all(), "实际列为最大绝对误差")
    recovered = cf_summary["基准任务缺口(单/日)"] - cf_summary["反事实任务缺口(单/日)"] - cf_summary["恢复任务量(单/日)"]
    add("CF02", "反事实汇总", "7情景汇总恢复量与逐站一致", float(recovered.abs().max()), np.allclose(recovered, 0))

    add("R01", "移除数量", "48款产品×36站=1728行", len(removal_detail), len(removal_detail) == 1728 and removal_detail["移除产品编号"].nunique() == 48)
    add("R02", "移除单调性", "移除产品不减少任务缺口", float(removal_detail["新增任务缺口(单/日)"].min()), (removal_detail["新增任务缺口(单/日)"] >= -1e-9).all(), "实际列为最小新增缺口")
    removal_sum = removal_detail.groupby("移除产品编号")["新增任务缺口(单/日)"].sum().sort_index()
    product_sum = removal_products.set_index("移除产品编号")["新增任务缺口合计(单/日)"].sort_index()
    add("R03", "移除汇总", "48产品新增缺口与逐站明细一致", float((removal_sum - product_sum).abs().max()), np.allclose(removal_sum.to_numpy(), product_sum.to_numpy()), "实际列为最大绝对误差")
    empty_sum = removal_detail.groupby("移除产品编号")["新增无可行产品站点"].sum().sort_index()
    product_empty = removal_products.set_index("移除产品编号")["新增无可行产品站点数"].sort_index()
    add("R04", "移除汇总", "48产品新增空集站点与逐站明细一致", int((empty_sum == product_empty).sum()), (empty_sum == product_empty).all(), "应等于48款")

    validation = pd.DataFrame(checks)
    write_csv(validation, "q1_gap_validation.csv")
    failed = validation.loc[validation["是否通过"] == 0]
    if not failed.empty:
        raise AssertionError("校验失败：\n" + failed.to_string(index=False))
    return validation


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    products, sites, base_pairs, capacity_factor, high_threshold = load_data()
    base_matrix = evaluate(base_pairs, capacity_factor)
    base_summary = summarise_sites(base_matrix, sites)

    make_demand_outputs(sites, high_threshold)
    gap_station, gap_scenario, high = make_gap_outputs(base_summary, high_threshold)
    make_bottleneck_outputs(base_matrix)

    cf_detail, cf_summary, _ = make_counterfactual_outputs(
        base_pairs, base_matrix, base_summary, sites, capacity_factor
    )
    removal_products, removal_detail = make_removal_outputs(
        base_pairs, base_matrix, base_summary, sites, capacity_factor
    )
    validation = make_validation_outputs(
        products, sites, base_pairs, base_matrix, base_summary, gap_station, gap_scenario, high,
        cf_detail, cf_summary, removal_products, removal_detail, high_threshold,
    )

    digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    raw_digest = hashlib.sha256(RAW_DATA.read_bytes()).hexdigest()
    metadata = {
        "实验ID": "MATHWEEKLY-SOLVE-20261127-01-Q1C",
        "代码版本": CODE_VERSION,
        "原始只读输入": str(RAW_DATA.relative_to(ROOT)),
        "原始输入SHA256": raw_digest,
        "输入": str(DATA_PATH.relative_to(ROOT)),
        "输入SHA256": digest,
        "运行环境": {"Python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
        "随机种子": None,
        "基准公式": {
            "适配合格线": "适配分阈值（0—100原量纲）",
            "有效产能": "C_eff=0.92×C_nominal",
            "满配供给": "F_i非空时U_i×max_{r∈F_i}(C_eff)，F_i为空时为0",
            "任务缺口": "F_i为空时G_i=D_i；否则max(0,D_i-U_i×max C_eff)",
            "最低台数": "F_i非空时ceil(D_i/max C_eff)，空集不定义",
            "台数缺口": "F_i非空时max(0,最低台数-U_i)，空集留空",
            "高需求": f"36站日均任务量≥第75百分位，即≥{high_threshold:g}单/日",
        },
        "硬约束口径": [
            "可接受机型、附件3非-1、适配分≥适配分阈值分别判定，-1不以0替代",
            "负载、续航、定位精度、智能泛化、自由度全部同时满足清洗后附件2门槛",
            "防护等级满足附件3b；R5强制防爆；TRL满足危险等级下限",
            "站点面积小于500m²时排除履带特种",
            "R2按字段字典执行运行限速1.0m/s，核定速度=min(产品最大速度,1.0)，不误删可限速产品",
            "R4仅在现场明确涉可燃气体时追加防爆；附件未提供该标记，基准不擅自推断",
        ],
        "边界与待核验": [
            "原始附件2存在8列表头错位，清洗版归位后人工成本合计2498万元/年与说明页精确一致",
            "急停、声光警示、功能安全PL、第三方评估、数据合规等没有产品级结构化字段，不能由现有数据独立验证；部署前必须核验，不以缺失字段虚构通过结论",
            "单台日均产能已是双班标称值，所有站统一乘0.92，不再对24小时站重复乘2",
            "反事实只调整指定能力；附件3的-1始终不可行；不修改原始Excel",
            "任务缺口允许为连续单/日；台数按整数向上取整；预算、采购优化与混配调度不在本实验范围",
        ],
        "结果规模": {
            "站点数": len(sites), "产品数": len(products), "约束矩阵行数": len(base_matrix),
            "基准可行组合数": int(base_matrix["feasible"].sum()),
            "无可行产品站点数": int((base_summary["feasible_count"] == 0).sum()),
            "满配产能不足站点数": int((base_summary["gap_type"] == "满配产能不足").sum()),
            "总任务量(单/日)": float(base_summary["demand"].sum()),
            "总任务缺口(单/日)": float(base_summary["task_gap"].sum()),
            "高需求供给缺口站点数": len(high),
            "反事实情景数": int(cf_summary.shape[0]), "移除产品数": len(removal_products),
        },
        "校验": {"总数": len(validation), "通过数": int(validation["是否通过"].sum()), "全部通过": bool(validation["是否通过"].all())},
        "输出文件": sorted(written_files + ["q1_gap_metadata.json"]),
    }
    with (OUTPUT_DIR / "q1_gap_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    print(f"完成：{len(sites)}站、{len(products)}产品、{len(base_matrix)}个站点—产品组合")
    print(f"基准可行组合：{int(base_matrix['feasible'].sum())}；无可行产品站点：{int((base_summary['feasible_count'] == 0).sum())}")
    print(f"总需求：{base_summary['demand'].sum():g}单/日；总任务缺口：{base_summary['task_gap'].sum():.6f}单/日")
    print(f"高需求—供给缺口站点：{len(high)}；反事实：{len(cf_summary)}；移除实验：{len(removal_products)}")
    print(f"校验：{int(validation['是否通过'].sum())}/{len(validation)}全部通过")
    print(f"结果目录：{OUTPUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
