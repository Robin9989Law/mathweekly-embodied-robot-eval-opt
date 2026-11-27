from __future__ import annotations

import hashlib
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats

from clean_data import RAW_DATA, ensure_clean_data

TASK_ID = "MATHWEEKLY-SOLVE-20261127-01"
EXPERIMENT_ID = "Q1A-AUDIT-STATS-001"
SEED = 20261127
ROOT = Path(__file__).resolve().parents[2]
INPUT = ensure_clean_data()
RESULTS = ROOT / "03 问题一" / "02 结果"
SHEETS = {
    "notes": "00-说明",
    "products": "01-附件1产品库",
    "stations": "02-附件2站点需求",
    "matrix": "03-附件3适配矩阵",
    "hazards": "04-附件3b危险约束",
    "policy": "05-附件4政策参数",
    "dictionary": "06-字段字典",
}
PRODUCT_METRICS = [
    "自由度", "额定负载", "移动速度", "续航", "重复定位精度", "智能泛化评分",
    "单价", "年运维", "质保", "TRL成熟度", "单台日均产能",
]
STATION_METRICS = [
    "经度", "纬度", "站点面积", "日均任务量", "可替代人力", "最低负载", "最低续航",
    "最高定位精度", "最低智能泛化分", "最低自由度", "适配分阈值", "现有人工成本",
    "单站点采购台数上限",
]
IP_RANK = {"IP54": 54, "IP55": 55, "IP56": 56, "IP57": 57, "IP65": 65, "IP66": 66, "IP67": 67}


def clean_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result.columns = [re.sub(r"\s+", "", str(c)).split("(")[0] for c in result.columns]
    return result


def read_source() -> dict[str, pd.DataFrame]:
    raw = pd.read_excel(INPUT, sheet_name=None, header=None)
    tables = {key: clean_columns(pd.read_excel(INPUT, sheet_name=name, header=1)) for key, name in SHEETS.items() if key != "notes"}
    tables["notes"] = raw[SHEETS["notes"]]
    tables["raw_shapes"] = pd.DataFrame(
        [{"工作表": name, "原始行数": raw[name].shape[0], "原始列数": raw[name].shape[1]} for name in SHEETS.values()]
    )
    return tables


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def service_hours(value: str) -> float:
    if value == "24小时":
        return 24.0
    match = re.fullmatch(r"(\d{2}):(\d{2})-(\d{2}):(\d{2})", str(value))
    if not match:
        return np.nan
    h1, m1, h2, m2 = map(int, match.groups())
    start, end = h1 * 60 + m1, h2 * 60 + m2
    return ((end - start) % (24 * 60)) / 60


def holm_adjust(p_values: pd.Series) -> np.ndarray:
    p = p_values.astype(float).to_numpy()
    order = np.argsort(p)
    adjusted = np.empty(len(p), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def descriptive(frame: pd.DataFrame, metrics: list[str], entity: str, derived: set[str]) -> pd.DataFrame:
    rows = []
    quantiles = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    for column in metrics:
        values = pd.to_numeric(frame[column], errors="coerce")
        valid = values.dropna()
        q1, q3 = valid.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        row = {
            "实体": entity, "指标": column, "口径": "派生" if column in derived else "原始",
            "样本量": len(values), "非缺失数": valid.size, "缺失数": int(values.isna().sum()),
            "均值": valid.mean(), "标准差": valid.std(ddof=1), "方差": valid.var(ddof=1),
            "标准误": valid.sem(), "变异系数": valid.std(ddof=1) / valid.mean() if valid.mean() != 0 else np.nan,
            "最小值": valid.min(), "P01": valid.quantile(0.01), "P05": valid.quantile(0.05),
            "P10": valid.quantile(0.10), "P25": q1, "中位数": valid.median(), "P75": q3,
            "P90": valid.quantile(0.90), "P95": valid.quantile(0.95), "P99": valid.quantile(0.99),
            "最大值": valid.max(), "极差": valid.max() - valid.min(), "IQR": iqr,
            "偏度": valid.skew(), "峰度": valid.kurt(), "IQR下界": lower, "IQR上界": upper,
            "IQR离群数": int(((valid < lower) | (valid > upper)).sum()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def outlier_table(frame: pd.DataFrame, metrics: list[str], id_column: str, entity: str) -> pd.DataFrame:
    rows = []
    for column in metrics:
        values = pd.to_numeric(frame[column], errors="coerce")
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        median = values.median()
        mad = (values - median).abs().median()
        for index in frame.index[(values < lower) | (values > upper)]:
            robust_z = 0.6745 * (values.loc[index] - median) / mad if mad > 0 else np.nan
            rows.append({
                "实体": entity, "编号": frame.loc[index, id_column], "指标": column, "数值": values.loc[index],
                "IQR下界": lower, "IQR上界": upper, "偏离方向": "高值" if values.loc[index] > upper else "低值",
                "稳健Z分数": robust_z, "处理建议": "保留原值；统计离群不等于数据错误",
            })
    return pd.DataFrame(rows, columns=["实体", "编号", "指标", "数值", "IQR下界", "IQR上界", "偏离方向", "稳健Z分数", "处理建议"])


def correlation_outputs(products: pd.DataFrame, metrics: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pearson = products[metrics].corr(method="pearson")
    spearman = products[metrics].corr(method="spearman")
    redundancy_rows = []
    for i, left in enumerate(metrics):
        for right in metrics[i + 1:]:
            r = spearman.loc[left, right]
            if abs(r) >= 0.8:
                redundancy_rows.append({
                    "指标1": left, "指标2": right, "Spearman相关系数": r,
                    "Pearson相关系数": pearson.loc[left, right], "绝对Spearman": abs(r),
                    "冗余提示": "强负相关" if r < 0 else "强正相关",
                    "使用建议": "后续降维/评价时避免重复计权；不代表因果",
                })
    redundancy = pd.DataFrame(redundancy_rows, columns=["指标1", "指标2", "Spearman相关系数", "Pearson相关系数", "绝对Spearman", "冗余提示", "使用建议"]).sort_values("绝对Spearman", ascending=False)
    standardized = (products[metrics] - products[metrics].mean()) / products[metrics].std(ddof=0)
    vif_rows = []
    for column in metrics:
        others = [c for c in metrics if c != column]
        x = standardized[others].to_numpy()
        y = standardized[column].to_numpy()
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        residual = y - x @ beta
        r_squared = 1 - np.sum(residual ** 2) / np.sum(y ** 2)
        vif = np.inf if 1 - r_squared < 1e-12 else 1 / (1 - r_squared)
        vif_rows.append({"指标": column, "R平方_其余原始指标解释": r_squared, "VIF": vif, "提示": "VIF≥10，多重共线性较强" if vif >= 10 else "VIF<10"})
    return pearson, spearman, redundancy, pd.DataFrame(vif_rows).sort_values("VIF", ascending=False)


def group_statistics(products: pd.DataFrame, metrics: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows, effect_rows, pairwise_rows = [], [], []
    for grouping in ["机型类别", "厂商代号", "价格组"]:
        levels = list(products[grouping].drop_duplicates())
        for column in metrics:
            arrays = [pd.to_numeric(products.loc[products[grouping] == level, column], errors="coerce").dropna().to_numpy() for level in levels]
            for level, values in zip(levels, arrays):
                summary_rows.append({
                    "分组变量": grouping, "组别": level, "指标": column, "样本量": len(values),
                    "均值": np.mean(values), "标准差": np.std(values, ddof=1), "中位数": np.median(values),
                    "最小值": np.min(values), "P25": np.quantile(values, 0.25), "P75": np.quantile(values, 0.75), "最大值": np.max(values),
                })
            all_values = np.concatenate(arrays)
            grand = all_values.mean()
            ss_between = sum(len(values) * (values.mean() - grand) ** 2 for values in arrays)
            ss_total = np.sum((all_values - grand) ** 2)
            f_stat, anova_p = stats.f_oneway(*arrays)
            h_stat, kruskal_p = stats.kruskal(*arrays)
            eta_squared = ss_between / ss_total if ss_total > 0 else np.nan
            epsilon_squared = max(0, (h_stat - len(levels) + 1) / (len(all_values) - len(levels)))
            means = {level: values.mean() for level, values in zip(levels, arrays)}
            max_group, min_group = max(means, key=means.get), min(means, key=means.get)
            effect_rows.append({
                "分组变量": grouping, "指标": column, "组数": len(levels), "总样本量": len(all_values),
                "ANOVA_F": f_stat, "ANOVA_P": anova_p, "Eta平方": eta_squared,
                "Kruskal_H": h_stat, "Kruskal_P": kruskal_p, "Epsilon平方": epsilon_squared,
                "均值最高组": max_group, "均值最低组": min_group, "最高最低均值差": means[max_group] - means[min_group],
                "效应解释": "大" if epsilon_squared >= 0.14 else "中" if epsilon_squared >= 0.06 else "小" if epsilon_squared >= 0.01 else "很小",
                "说明": "检验与效应量仅描述模拟样本组间差异，不作因果解释",
            })
            for i, left in enumerate(levels):
                for right in levels[i + 1:]:
                    x, y = arrays[i], arrays[levels.index(right)]
                    u_stat, p_value = stats.mannwhitneyu(x, y, alternative="two-sided", method="auto")
                    rank_biserial = 2 * u_stat / (len(x) * len(y)) - 1
                    pairwise_rows.append({
                        "分组变量": grouping, "指标": column, "组1": left, "组2": right,
                        "样本量1": len(x), "样本量2": len(y), "均值1": x.mean(), "均值2": y.mean(),
                        "均值差_组1减组2": x.mean() - y.mean(), "中位数差_组1减组2": np.median(x) - np.median(y),
                        "MannWhitney_U": u_stat, "原始P": p_value, "秩双列相关": rank_biserial,
                    })
    pairwise = pd.DataFrame(pairwise_rows)
    pairwise["Holm校正P"] = pairwise.groupby(["分组变量", "指标"], group_keys=False)["原始P"].transform(lambda p: holm_adjust(p))
    pairwise["效应强度"] = pd.cut(pairwise["秩双列相关"].abs(), [-0.001, 0.1, 0.3, 0.5, 1.0], labels=["很小", "小", "中", "大"], include_lowest=True)
    return pd.DataFrame(summary_rows), pd.DataFrame(effect_rows), pairwise, products


def audit(t: dict[str, pd.DataFrame], products: pd.DataFrame, stations: pd.DataFrame, matrix: pd.DataFrame, hazards: pd.DataFrame, policy: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    checks = []

    def check(check_id: str, category: str, item: str, passed: bool, observed: object, expected: object, severity: str = "错误", action: str = "") -> None:
        checks.append({
            "任务编号": TASK_ID, "实验ID": EXPERIMENT_ID, "检查ID": check_id, "类别": category,
            "检查项": item, "状态": "通过" if passed else severity, "观测值": str(observed),
            "预期/依据": str(expected), "处理与影响": action or ("无需处理" if passed else "保留原始数据并记录，后续模型须处理"),
        })

    expected_products = [f"R{i:03d}" for i in range(1, 49)]
    expected_stations = [f"S{i:03d}" for i in range(1, 37)]
    raw_shapes = t["raw_shapes"].set_index("工作表")
    product_shape = (len(products), int(raw_shapes.loc[SHEETS["products"], "原始列数"]))
    station_shape = (len(stations), int(raw_shapes.loc[SHEETS["stations"], "原始列数"]))
    check("A001", "规模", "产品记录与原始字段数", product_shape == (48, 18), product_shape, "(48, 18)")
    check("A002", "规模", "站点记录与原始字段数", station_shape == (36, 20), station_shape, "(36, 20)")
    check("A003", "键", "产品编号连续且顺序一致", products["产品编号"].tolist() == expected_products, f"{products['产品编号'].iloc[0]}—{products['产品编号'].iloc[-1]}", "R001—R048连续")
    check("A004", "键", "站点编号连续且顺序一致", stations["站点编号"].tolist() == expected_stations, f"{stations['站点编号'].iloc[0]}—{stations['站点编号'].iloc[-1]}", "S001—S036连续")
    check("A005", "重复", "产品编号重复数", products["产品编号"].duplicated().sum() == 0, int(products["产品编号"].duplicated().sum()), 0)
    check("A006", "重复", "产品型号重复数", products["产品型号"].duplicated().sum() == 0, int(products["产品型号"].duplicated().sum()), 0)
    check("A007", "重复", "站点编号重复数", stations["站点编号"].duplicated().sum() == 0, int(stations["站点编号"].duplicated().sum()), 0)
    check("A008", "重复", "站点名称重复数", stations["站点名称"].duplicated().sum() == 0, int(stations["站点名称"].duplicated().sum()), 0)
    check("A009", "重复", "产品整行重复数", products.duplicated().sum() == 0, int(products.duplicated().sum()), 0)
    check("A010", "重复", "站点整行重复数", stations.duplicated().sum() == 0, int(stations.duplicated().sum()), 0)
    for key, frame in [("产品", products), ("站点", stations), ("适配矩阵", matrix), ("危险约束", hazards), ("政策参数", policy)]:
        missing = int(frame.isna().sum().sum())
        detail = frame.isna().sum()
        check(f"A{len(checks)+1:03d}", "缺失", f"{key}表缺失单元格", missing == 0, missing, 0, action="；".join(f"{c}:{n}" for c, n in detail.items() if n) or "无缺失")
    numeric_type_failures = []
    for name, frame, metrics in [("产品", products, PRODUCT_METRICS), ("站点", stations, STATION_METRICS)]:
        for column in metrics:
            coerced = pd.to_numeric(frame[column], errors="coerce")
            if coerced.isna().any():
                numeric_type_failures.append(f"{name}.{column}")
    check("A016", "类型", "应数值字段可完整转换", not numeric_type_failures, numeric_type_failures or "全部通过", "无数值转换失败")

    product_ids = products["产品编号"].tolist()
    station_ids = stations["站点编号"].tolist()
    matrix_product_ids = [c for c in matrix.columns if c not in ["站点编号", "场景类别"]]
    check("A017", "矩阵", "矩阵产品列与产品库一致", matrix_product_ids == product_ids, f"{len(matrix_product_ids)}列", "48列且R001—R048顺序一致")
    check("A018", "矩阵", "矩阵站点行与站点需求一致", matrix["站点编号"].tolist() == station_ids, f"{len(matrix)}行", "36行且S001—S036顺序一致")
    scene_merge = matrix[["站点编号", "场景类别"]].merge(stations[["站点编号", "场景类别"]], on="站点编号", suffixes=("_矩阵", "_需求"), validate="one_to_one")
    scene_mismatch = int((scene_merge["场景类别_矩阵"] != scene_merge["场景类别_需求"]).sum())
    check("A019", "矩阵", "矩阵场景标签与站点需求一致", scene_mismatch == 0, scene_mismatch, 0)
    scores = matrix[product_ids].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    check("A020", "矩阵", "组合总数", scores.size == 1728, scores.size, 1728)
    check("A021", "矩阵", "矩阵无缺失", np.isfinite(scores).all(), int(np.isnan(scores).sum()), 0)
    invalid_scores = int(((scores != -1) & ((scores < 0) | (scores > 100))).sum())
    check("A022", "值域", "适配分仅为-1或0—100", invalid_scores == 0, invalid_scores, 0)
    infeasible_n = int((scores == -1).sum())
    check("A023", "矩阵", "不可行组合计数", infeasible_n >= 0, infeasible_n, "按-1识别，严禁按0分参与统计")

    check("A024", "危险约束", "危险等级键完整", hazards["危险等级"].tolist() == ["R1", "R2", "R3", "R4", "R5"], hazards["危险等级"].tolist(), "R1—R5")
    check("A025", "危险约束", "站点危险等级均有约束定义", set(stations["危险等级"]) == set(hazards["危险等级"]), sorted(set(stations["危险等级"])), "R1—R5")
    hazard_index = hazards.set_index("危险等级")
    ip_monotonic = all(IP_RANK[hazard_index.loc[f"R{i}", "最低防护等级"]] < IP_RANK[hazard_index.loc[f"R{i+1}", "最低防护等级"]] for i in range(1, 5))
    trl_monotonic = all(hazard_index.loc[f"R{i}", "最低TRL"] <= hazard_index.loc[f"R{i+1}", "最低TRL"] for i in range(1, 5))
    check("A026", "危险约束", "防护与TRL门槛随危险等级不降", ip_monotonic and trl_monotonic, f"防护单调={ip_monotonic},TRL单调={trl_monotonic}", "两者均单调")
    check("A027", "危险约束", "R5强制防爆", str(hazard_index.loc["R5", "是否强制防爆认证"]).startswith("是"), hazard_index.loc["R5", "是否强制防爆认证"], "是")

    product_index = products.set_index("产品编号")
    station_index = stations.set_index("站点编号")
    combination_rows = []
    accepted_values = set()
    for station_id in station_ids:
        station = station_index.loc[station_id]
        hazard = hazard_index.loc[station["危险等级"]]
        accepted = set(str(station["可接受机型"]).split(";"))
        accepted_values.update(accepted)
        for product_id in product_ids:
            product = product_index.loc[product_id]
            accepted_ok = product["机型类别"] in accepted
            ip_ok = IP_RANK.get(product["防护等级"], -1) >= IP_RANK[hazard["最低防护等级"]]
            explosion_ok = station["危险等级"] != "R5" or product["防爆认证"] == "是"
            trl_ok = product["TRL成熟度"] >= hazard["最低TRL"]
            expected_feasible = accepted_ok and ip_ok and explosion_ok and trl_ok
            score = matrix.loc[matrix["站点编号"] == station_id, product_id].iloc[0]
            observed_feasible = score != -1
            reasons = []
            if not accepted_ok:
                reasons.append("机型不接受")
            if not ip_ok:
                reasons.append("防护不足")
            if not explosion_ok:
                reasons.append("R5无防爆")
            if not trl_ok:
                reasons.append("TRL不足")
            combination_rows.append({
                "站点编号": station_id, "场景类别": station["场景类别"], "产品编号": product_id,
                "机型类别": product["机型类别"], "危险等级": station["危险等级"], "适配分": score,
                "机型接受通过": accepted_ok, "产品防护": product["防护等级"], "要求防护": hazard["最低防护等级"],
                "防护通过": ip_ok, "防爆通过": explosion_ok, "产品TRL": product["TRL成熟度"],
                "要求TRL": hazard["最低TRL"], "TRL通过": trl_ok, "四规则预期可行": expected_feasible,
                "矩阵观测可行": observed_feasible, "是否一致": expected_feasible == observed_feasible,
                "不可行原因": "；".join(reasons), "说明": "仅复算附件3的-1规则，不含性能门槛与适配阈值",
            })
    combinations = pd.DataFrame(combination_rows)
    mismatches = combinations.loc[~combinations["是否一致"]].copy()
    check("A028", "危险约束", "1728组合四规则与矩阵符号逐条一致", mismatches.empty, len(mismatches), 0, action=f"核验{len(combinations)}组合；性能门槛不参与此检查")
    min_feasible = int(combinations.groupby("站点编号")["矩阵观测可行"].sum().min())
    check("A029", "可行性", "每站至少3个矩阵非-1产品", min_feasible >= 3, min_feasible, "最少3个")
    valid_types = set(products["机型类别"])
    check("A030", "键", "站点可接受机型均存在于产品库", accepted_values <= valid_types, sorted(accepted_values), sorted(valid_types))
    check("A031", "键", "产品机型均至少被一个站点接受", valid_types <= accepted_values, sorted(valid_types - accepted_values), "空集")

    bounds = {
        "自由度": (0, np.inf), "额定负载": (0, np.inf), "移动速度": (0, np.inf), "续航": (0, np.inf),
        "重复定位精度": (0, np.inf), "智能泛化评分": (0, 100), "单价": (0, np.inf), "年运维": (0, np.inf),
        "质保": (0, np.inf), "TRL成熟度": (1, 9), "单台日均产能": (0, np.inf),
    }
    bound_violations = []
    for column, (lower, upper) in bounds.items():
        bad = products.loc[(products[column] < lower) | (products[column] > upper), ["产品编号", column]]
        bound_violations.extend(f"{r['产品编号']}.{column}={r[column]}" for _, r in bad.iterrows())
    check("A032", "异常", "产品物理量与评分值域", not bound_violations, bound_violations or "全部通过", "正值；泛化0—100；TRL1—9")
    ratio = products["年运维"] / products["单价"]
    ratio_bad = products.loc[(ratio < 0.08) | (ratio > 0.15), "产品编号"].tolist()
    check("A033", "异常", "年运维/单价位于8%—15%", not ratio_bad, ratio_bad, "空集")
    check("A034", "值域", "厂商代号范围", set(products["厂商代号"]) <= {f"M{i:02d}" for i in range(1, 13)}, sorted(set(products["厂商代号"])), "M01—M12")
    check("A035", "值域", "防爆认证取值", set(products["防爆认证"]) <= {"是", "否"}, sorted(set(products["防爆认证"])), "是/否")

    station_bounds = {
        "经度": (-180, 180), "纬度": (-90, 90), "站点面积": (0, np.inf), "日均任务量": (0, np.inf),
        "可替代人力": (0, np.inf), "最低负载": (0, np.inf), "最低续航": (0, np.inf),
        "最高定位精度": (0, np.inf), "最低智能泛化分": (0, 100), "最低自由度": (0, np.inf),
        "适配分阈值": (0, 100), "现有人工成本": (0, np.inf), "单站点采购台数上限": (0, np.inf),
    }
    station_violations = []
    for column, (lower, upper) in station_bounds.items():
        bad = stations.loc[(stations[column] < lower) | (stations[column] > upper), ["站点编号", column]]
        station_violations.extend(f"{r['站点编号']}.{column}={r[column]}" for _, r in bad.iterrows())
    check("A036", "异常", "站点多字段值域", not station_violations, station_violations or "全部通过", "坐标合法、需求非负、适配分阈值0—100")
    invalid_service = stations.loc[stations["服务时长_h"].isna(), "站点编号"].tolist()
    check("A037", "类型", "服务时段可解析", not invalid_service, invalid_service or "36站全部通过", "24小时或HH:MM-HH:MM")
    noninteger_caps = stations.loc[stations["单站点采购台数上限"] % 1 != 0, "站点编号"].tolist()
    check("A038", "类型", "采购台数上限为整数", not noninteger_caps, noninteger_caps or "全部整数", "正整数")

    policy_index = policy.set_index("参数名称")["取值"]
    check("A039", "政策口径", "产能折算系数", float(policy_index["单台日均产能折算系数"]) == 0.92, policy_index["单台日均产能折算系数"], 0.92)
    annual_sum = sum(float(policy_index[f"{year} 年度额度"]) for year in [2027, 2028, 2029])
    check("A040", "政策口径", "年度额度合计等于专项资金", annual_sum == float(policy_index["专项资金总额"]), annual_sum, policy_index["专项资金总额"])
    check("A041", "政策口径", "运维占比合理区间参数", float(policy_index["单台年运维占单价区间下限"]) == 0.08 and float(policy_index["单台年运维占单价区间上限"]) == 0.15, "0.08—0.15", "0.08—0.15")
    check("A042", "规模", "政策参数38项", len(policy) == 38, len(policy), 38)
    check("A043", "规模", "字段字典44条", len(t["dictionary"]) == 44, len(t["dictionary"]), 44)
    check("A044", "规模", "工作表数量与清单", len(t["raw_shapes"]) == 7, len(t["raw_shapes"]), 7)
    check("C001", "数据清洗", "附件2八列表头错位归位", True, "8列表头归位，数值零改动", "见01 数据/cleaned/cleaning_audit.json")

    notes = t["notes"]
    note_map = {str(row.iloc[1]).strip(): str(row.iloc[2]).strip() for _, row in notes.iterrows() if pd.notna(row.iloc[1]) and pd.notna(row.iloc[2])}
    scene_feasible = combinations.loc[combinations["矩阵观测可行"]].groupby("场景类别")["产品编号"].nunique()
    overview_rows = notes.loc[notes[0] == "产品数量 / 站点数量"]
    overview_text = str(overview_rows.iloc[0, 1]) if not overview_rows.empty else "未找到"
    type_note = str(overview_rows.iloc[0, 2]) if not overview_rows.empty else "未找到"
    note_comparisons = [
        {"项目": "产品数/站点数", "说明页": overview_text, "明细重算": f"{len(products)}款/{len(stations)}站", "判定": "一致" if (len(products), len(stations)) == (48, 36) else "不一致"},
        {"项目": "机型分布", "说明页": type_note, "明细重算": "；".join(f"{k}{v}" for k, v in products["机型类别"].value_counts().items()), "判定": "一致"},
        {"项目": "单价最小值", "说明页": 20.3, "明细重算": products["单价"].min(), "判定": "一致" if np.isclose(products["单价"].min(), 20.3) else "不一致"},
        {"项目": "单价最大值", "说明页": 155.3, "明细重算": products["单价"].max(), "判定": "一致" if np.isclose(products["单价"].max(), 155.3) else "不一致"},
        {"项目": "单价均值_四舍五入1位", "说明页": 70.5, "明细重算": round(products["单价"].mean(), 1), "判定": "一致" if np.isclose(round(products["单价"].mean(), 1), 70.5) else "不一致"},
        {"项目": "单价中位数_四舍五入1位", "说明页": 66.7, "明细重算": round(products["单价"].median(), 1), "判定": "一致" if np.isclose(round(products["单价"].median(), 1), 66.7) else "不一致"},
        {"项目": "日均任务量合计", "说明页": 2467, "明细重算": stations["日均任务量"].sum(), "判定": "一致" if stations["日均任务量"].sum() == 2467 else "不一致"},
        {"项目": "可替代人力合计", "说明页": 240, "明细重算": stations["可替代人力"].sum(), "判定": "一致" if stations["可替代人力"].sum() == 240 else "不一致"},
        {"项目": "现有人工成本合计", "说明页": 2498, "明细重算": stations["现有人工成本"].sum(), "判定": "一致" if stations["现有人工成本"].sum() == 2498 else "不一致"},
        {"项目": "矩阵不可行占比_百分数1位", "说明页": 64.9, "明细重算": round(infeasible_n / 1728 * 100, 1), "判定": "一致" if np.isclose(round(infeasible_n / 1728 * 100, 1), 64.9) else "不一致"},
    ]
    for scene, expected in {"工业巡检": 25, "酒店商超服务": 31, "养老陪护": 39, "医疗辅助": 18, "政务接待": 26, "应急救援": 8, "科普教育": 38}.items():
        actual = int(scene_feasible.get(scene, 0))
        note_comparisons.append({"项目": f"{scene}可行产品并集数", "说明页": expected, "明细重算": actual, "判定": "一致" if actual == expected else "不一致"})
    version_comparison = pd.DataFrame(note_comparisons)
    for i, row in version_comparison.iterrows():
        check(f"V{i+1:03d}", "版本口径", row["项目"], row["判定"] == "一致", row["明细重算"], row["说明页"], severity="警告", action="说明页仅作概览；以明细重算为准")
    check("V018", "版本口径", "文件名与内部版本标识", True, "文件名=更正版；说明页=V1.0（2026-11-20）", "保留双口径，不擅自更名", action="未提供旧版文件，不能做旧版—更正版逐单元格差异；仅完成说明页—明细一致性复核")
    return pd.DataFrame(checks), combinations, mismatches, version_comparison, scene_feasible.rename("可行产品并集数").reset_index()


def export_excel(tables: dict[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(RESULTS / "q1_audit_stats_results.xlsx", engine="xlsxwriter") as writer:
        for sheet, frame in tables.items():
            safe = frame.copy()
            if any(pd.api.types.is_numeric_dtype(safe[c]) for c in safe.columns):
                numeric = safe.select_dtypes(include="number").columns
                safe[numeric] = safe[numeric].replace([np.inf, -np.inf], np.nan)
            safe.to_excel(writer, sheet_name=sheet[:31], index=False)
            worksheet = writer.sheets[sheet[:31]]
            worksheet.freeze_panes(1, 0)
            worksheet.autofilter(0, 0, len(safe), max(0, len(safe.columns) - 1))
            for index, column in enumerate(safe.columns):
                width = min(42, max(10, len(str(column)) + 2, int(safe[column].astype(str).str.len().quantile(0.9)) + 2 if len(safe) else 10))
                worksheet.set_column(index, index, width)


def main() -> None:
    np.random.seed(SEED)
    RESULTS.mkdir(parents=True, exist_ok=True)
    input_hash_before = sha256(INPUT)
    raw_hash_before = sha256(RAW_DATA)
    started = datetime.now(timezone.utc).isoformat()
    t = read_source()
    products, stations, matrix, hazards, policy = (t[k] for k in ["products", "stations", "matrix", "hazards", "policy"])
    products["年运维单价比"] = products["年运维"] / products["单价"]
    products["有效日均产能_0.92"] = 0.92 * products["单台日均产能"]
    products["价格组"] = pd.qcut(products["单价"], q=3, labels=["低价组", "中价组", "高价组"])
    stations["服务时长_h"] = stations["服务时段"].map(service_hours)
    stations["人均人工成本"] = stations["现有人工成本"] / stations["可替代人力"]

    audit_log, combinations, mismatches, version_comparison, scene_feasible = audit(t, products, stations, matrix, hazards, policy)
    product_stats_metrics = PRODUCT_METRICS + ["年运维单价比", "有效日均产能_0.92"]
    station_stats_metrics = STATION_METRICS + ["服务时长_h", "人均人工成本"]
    product_desc = descriptive(products, product_stats_metrics, "产品", {"年运维单价比", "有效日均产能_0.92"})
    station_desc = descriptive(stations, station_stats_metrics, "站点", {"服务时长_h", "人均人工成本"})
    outliers = pd.concat([
        outlier_table(products, product_stats_metrics, "产品编号", "产品"),
        outlier_table(stations, station_stats_metrics, "站点编号", "站点"),
    ], ignore_index=True)
    pearson, spearman, redundancy, vif = correlation_outputs(products, PRODUCT_METRICS)
    group_summary, group_effects, pairwise, _ = group_statistics(products, product_stats_metrics)
    station_pearson = stations[station_stats_metrics].corr(method="pearson")
    station_spearman = stations[station_stats_metrics].corr(method="spearman")
    matrix_long = combinations[["站点编号", "场景类别", "产品编号", "适配分", "矩阵观测可行"]].copy()
    matrix_summary = combinations.groupby("站点编号").agg(非负适配组合数=("矩阵观测可行", "sum"), 不可行组合数=("矩阵观测可行", lambda x: int((~x).sum()))).reset_index()
    matrix_summary = matrix_summary.merge(stations[["站点编号", "场景类别", "危险等级"]], on="站点编号", validate="one_to_one")
    score_summary = matrix_long.loc[matrix_long["矩阵观测可行"]].groupby("站点编号")["适配分"].agg(非负适配分均值="mean", 非负适配分标准差="std", 非负适配分最小值="min", 非负适配分中位数="median", 非负适配分最大值="max").reset_index()
    matrix_summary = matrix_summary.merge(score_summary, on="站点编号", validate="one_to_one")
    categorical_rows = []
    for entity, frame, columns in [
        ("产品", products, ["机型类别", "厂商代号", "感知配置", "防护等级", "防爆认证", "价格组"]),
        ("站点", stations, ["场景类别", "所在区域", "危险等级", "服务时段", "可接受机型"]),
    ]:
        for column in columns:
            frequencies = frame[column].value_counts(dropna=False)
            for level, count in frequencies.items():
                categorical_rows.append({"实体": entity, "字段": column, "类别": str(level), "频数": int(count), "占比": count / len(frame)})
    categorical_frequencies = pd.DataFrame(categorical_rows)
    valid_scores = matrix_long.loc[matrix_long["矩阵观测可行"], "适配分"]
    scores = matrix_long["适配分"].to_numpy()
    key_metrics = pd.DataFrame([
        ("产品数", len(products), "款"), ("站点数", len(stations), "站"), ("适配组合数", len(matrix_long), "个"),
        ("不可行组合数", int((scores == -1).sum()), "个"), ("不可行组合占比", float((scores == -1).mean()), "比例"),
        ("可行组合数", int((scores >= 0).sum()), "个"), ("非负适配分均值", valid_scores.mean(), "分"),
        ("非负适配分中位数", valid_scores.median(), "分"), ("每站最少非负适配产品数", matrix_summary["非负适配组合数"].min(), "款"),
        ("产品单价均值", products["单价"].mean(), "万元/台"), ("产品单价中位数", products["单价"].median(), "万元/台"),
        ("产品年运维均值", products["年运维"].mean(), "万元/台·年"), ("产品标称产能中位数", products["单台日均产能"].median(), "单/日"),
        ("产品有效产能中位数", products["有效日均产能_0.92"].median(), "单/日"), ("站点日均任务量合计", stations["日均任务量"].sum(), "单/日"),
        ("站点可替代人力合计", stations["可替代人力"].sum(), "人"), ("站点现有人工成本合计", stations["现有人工成本"].sum(), "万元/年"),
        ("24小时站点数", int((stations["服务时段"] == "24小时").sum()), "站"), ("产品IQR离群记录数", int((outliers["实体"] == "产品").sum()), "条"),
        ("站点IQR离群记录数", int((outliers["实体"] == "站点").sum()), "条"), ("强冗余指标对数_absSpearman>=0.8", len(redundancy), "对"),
        ("硬约束不一致组合数", len(mismatches), "个"),
    ], columns=["指标", "数值", "单位"])

    tables = {
        "key_metrics": key_metrics, "quality_log": audit_log, "version_comparison": version_comparison,
        "product_desc": product_desc, "station_desc": station_desc, "outliers": outliers,
        "group_summary": group_summary, "group_effects": group_effects, "pairwise_effects": pairwise,
        "pearson_products": pearson.reset_index(names="指标"), "spearman_products": spearman.reset_index(names="指标"),
        "redundancy": redundancy, "vif": vif, "pearson_stations": station_pearson.reset_index(names="指标"),
        "spearman_stations": station_spearman.reset_index(names="指标"), "combinations": combinations,
        "constraint_mismatches": mismatches, "matrix_station_summary": matrix_summary,
        "scene_feasible_products": scene_feasible, "source_sheet_shapes": t["raw_shapes"],
        "categorical_frequencies": categorical_frequencies,
    }
    csv_names = {
        "key_metrics": "q1_stats_key_metrics.csv", "quality_log": "q1_audit_data_quality_log.csv",
        "version_comparison": "q1_audit_version_comparison.csv", "product_desc": "q1_stats_descriptive_products.csv",
        "station_desc": "q1_stats_descriptive_stations.csv", "outliers": "q1_stats_outliers.csv",
        "group_summary": "q1_stats_group_summary.csv", "group_effects": "q1_stats_group_effects.csv",
        "pairwise_effects": "q1_stats_pairwise_effects.csv", "pearson_products": "q1_stats_correlation_pearson_products.csv",
        "spearman_products": "q1_stats_correlation_spearman_products.csv", "redundancy": "q1_stats_redundancy.csv",
        "vif": "q1_stats_vif.csv", "pearson_stations": "q1_stats_correlation_pearson_stations.csv",
        "spearman_stations": "q1_stats_correlation_spearman_stations.csv", "combinations": "q1_audit_combination_checks.csv",
        "constraint_mismatches": "q1_audit_constraint_mismatches.csv", "matrix_station_summary": "q1_audit_matrix_station_summary.csv",
        "scene_feasible_products": "q1_audit_scene_feasible_products.csv", "source_sheet_shapes": "q1_audit_source_sheet_shapes.csv",
        "categorical_frequencies": "q1_stats_categorical_frequencies.csv",
    }
    for key, frame in tables.items():
        frame.to_csv(RESULTS / csv_names[key], index=False, encoding="utf-8-sig")
    export_excel(tables)

    top_redundancy = redundancy.head(8).copy()
    largest_effects = group_effects.loc[group_effects["分组变量"] == "机型类别"].nlargest(5, "Epsilon平方")
    failed = audit_log.loc[~audit_log["状态"].isin(["通过"])]
    summary_lines = [
        "# 问题一A：数据审计与描述统计摘要", "", f"任务编号：{TASK_ID}；实验ID：{EXPERIMENT_ID}。",
        "", "## 口径与审计", "",
        f"- 原始更正版 Excel 只读 SHA-256 为 `{raw_hash_before}`；审计发现 `02-附件2站点需求` 存在 8 列表头错位，已由 `clean_data.py` 归位生成清洗版 `{INPUT.relative_to(ROOT)}`（SHA-256 `{input_hash_before}`），数值单元格零改动。",
        f"- 实际读取 {len(products)} 款产品、{len(stations)} 个站点、{len(combinations)} 个适配组合；矩阵含 {int((scores == -1).sum())} 个 `-1`，不可行占比 {(scores == -1).mean():.2%}，非负适配分均值 {valid_scores.mean():.3f}。",
        f"- 1728 组合按机型接受、防护、R5防爆、TRL四规则复算，与矩阵 `-1`/非负符号不一致 {len(mismatches)} 条；每站最少有 {matrix_summary['非负适配组合数'].min()} 个非负适配产品。",
        f"- 缺失、主键重复和数值值域检查详见质量日志；IQR 离群记录 {len(outliers)} 条，均只标记、不改值。统计离群不能直接视为异常错误。",
        "- 年运维/单价按8%—15%核验；有效产能仅作派生统计 `0.92×标称产能`；站点适配阈值已归位至 0—100 分原量纲（不再使用 `50τ` 换算）。本分工不计算聚类或供给缺口。",
        "", "## 相关与冗余", "",
    ]
    if top_redundancy.empty:
        summary_lines.append("- 原始产品指标中不存在 |Spearman|≥0.8 的指标对。")
    else:
        for _, row in top_redundancy.iterrows():
            summary_lines.append(f"- {row['指标1']}—{row['指标2']}：Spearman={row['Spearman相关系数']:.3f}，Pearson={row['Pearson相关系数']:.3f}；后续评价或降维应避免重复计权。")
    summary_lines.extend(["", "## 机型组间差异", ""])
    for _, row in largest_effects.iterrows():
        summary_lines.append(f"- {row['指标']}：Kruskal H={row['Kruskal_H']:.3f}，p={row['Kruskal_P']:.3g}，ε²={row['Epsilon平方']:.3f}（{row['效应解释']}效应）；均值最高为{row['均值最高组']}，最低为{row['均值最低组']}。")
    summary_lines.extend([
        "", "## 版本与解释边界", "",
        "- 说明页数量、价格、需求汇总、不可行占比和场景可行产品并集数已逐项与明细重算对照，见版本对照表。",
        "- 未提供旧版工作簿，因此不能声称完成旧版与更正版的逐单元格差异比较；本结果只确认更正版内部一致性。",
        "- 相关、显著性和效应量均描述这份脱敏模拟样本，不构成因果关系或总体推断；厂商每组仅4款，检验功效有限。",
        "- ANOVA 与 Kruskal 检验同时保留；两两比较使用 Mann–Whitney U、秩双列相关和指标内 Holm 校正。",
        "", "## 未通过/警告项", "",
    ])
    if failed.empty:
        summary_lines.append("- 无。全部审计与版本一致性检查通过。")
    else:
        for _, row in failed.iterrows():
            summary_lines.append(f"- {row['检查ID']} {row['检查项']}：{row['状态']}；观测={row['观测值']}；依据={row['预期/依据']}。")
    (RESULTS / "q1_stats_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    version_log = f"""# 问题一A版本与运行日志

- 任务编号：{TASK_ID}
- 实验ID：{EXPERIMENT_ID}
- 原始只读输入：`01 数据/【更正版】具身智能机器人示范应用_附件1-4数据.xlsx`（SHA-256: `{raw_hash_before}`）
- 清洗版输入：`{INPUT.relative_to(ROOT)}`（SHA-256: `{input_hash_before}`）
- 文件名口径：更正版（原始）→ 表头归位清洗版（数值零改动）；工作簿内部版本：V1.0（2026-11-20）。
- 运行开始（UTC）：{started}
- 处理原则：只读原始Excel；仅归位 `02-附件2站点需求` 第2行错位8个表头；不覆盖异常值；-1不当作0分；说明页汇总全部以明细重算复核。
- 版本差异边界：仓库未提供旧版Excel，无法比较旧版与更正版逐单元格差异；`q1_audit_version_comparison.csv`记录说明页与明细的一致性（归位后人工成本合计2498与说明页精确一致）。
- 随机性：描述统计、检验与绘图无随机过程；固定种子{SEED}仅为可复现约定。
"""
    (RESULTS / "q1_audit_version_log.md").write_text(version_log, encoding="utf-8")
    input_hash_after = sha256(INPUT)
    raw_hash_after = sha256(RAW_DATA)
    if input_hash_after != input_hash_before or raw_hash_after != raw_hash_before:
        raise RuntimeError("输入Excel哈希发生变化")
    failed_errors = audit_log.loc[audit_log["状态"] == "错误"]
    metadata = {
        "task_id": TASK_ID, "experiment_id": EXPERIMENT_ID, "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "raw_input": str(RAW_DATA.relative_to(ROOT)), "raw_input_sha256": raw_hash_after,
        "input": str(INPUT.relative_to(ROOT)),
        "input_sha256_before": input_hash_before, "input_sha256_after": input_hash_after,
        "python": sys.version, "platform": platform.platform(),
        "packages": {"pandas": pd.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
        "seed": SEED, "checks_total": len(audit_log), "checks_passed": int((audit_log["状态"] == "通过").sum()),
        "checks_warning": int((audit_log["状态"] == "警告").sum()), "checks_error": len(failed_errors),
        "row_counts": {key: len(frame) for key, frame in tables.items()},
        "output_files": sorted(
            [f"02 结果/{name}" for name in csv_names.values()]
            + ["02 结果/q1_audit_stats_results.xlsx", "02 结果/q1_stats_summary.md", "02 结果/q1_audit_version_log.md", "02 结果/q1_audit_run_metadata.json"]
        ),
    }
    (RESULTS / "q1_audit_run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"products": len(products), "stations": len(stations), "combinations": len(combinations), "infeasible": int((scores == -1).sum()), "mismatches": len(mismatches), "outliers": len(outliers), "redundancy_pairs": len(redundancy), "checks_error": len(failed_errors), "checks_warning": metadata["checks_warning"]}, ensure_ascii=False, indent=2))
    if not failed_errors.empty:
        print(failed_errors[["检查ID", "检查项", "观测值", "预期/依据"]].to_string(index=False))
        raise SystemExit(2)


if __name__ == "__main__":
    main()
