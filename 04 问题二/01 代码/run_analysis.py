from __future__ import annotations

import hashlib
import json
import platform
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

TASK_ID = "MATHWEEKLY-SOLVE-20261127-01"
SEED = 20261127
N_RANDOM = 2000
DIRICHLET_CONCENTRATION = 50.0
VIKOR_V = 0.5
GRA_RHO = 0.5
MODELS = ["TOPSIS", "VIKOR", "GRA", "LinearUtility"]
PREPROCESSINGS = ["P0_raw_minmax", "P1_winsor_minmax", "P2_raw_rank", "P3_winsor_robust"]
ADAPTATION_SETS = ["A0_full", "A1_central", "A2_robust", "A3_balanced"]
WEIGHT_SCHEMES = ["equal", "transparent", "entropy", "CRITIC", "combination"]
BASELINE_PREPROCESSING = "P1_winsor_minmax"
BASELINE_ADAPTATION = "A0_full"
BASELINE_WEIGHT = "combination"

CODE_DIR = Path(__file__).resolve().parent
Q2_DIR = CODE_DIR.parent
ROOT_DIR = Q2_DIR.parent
RAW_DATA_PATH = ROOT_DIR / "01 数据" / "【更正版】具身智能机器人示范应用_附件1-4数据.xlsx"
DATA_PATH = ROOT_DIR / "01 数据" / "cleaned" / "附件1-4数据_清洗版.xlsx"
if not DATA_PATH.exists():
    sys.path.insert(0, str(ROOT_DIR / "03 问题一" / "01 代码"))
    from clean_data import ensure_clean_data
    DATA_PATH = ensure_clean_data()
RESULT_DIR = Q2_DIR / "02 结果"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT_DIR / "05 问题三" / "01 代码"))
from solve_q3 import Instance

CLUSTER_WEIGHTS = {
    "性能": 0.30,
    "经济": 0.20,
    "适配": 0.25,
    "安全": 0.10,
    "成熟度": 0.05,
    "产能": 0.10,
}
RULE_WITHIN_CLUSTER = {
    "dof": 0.12,
    "payload": 0.16,
    "speed": 0.10,
    "endurance": 0.14,
    "precision": 0.14,
    "generalization": 0.20,
    "perception_level": 0.14,
    "price": 0.45,
    "annual_maintenance": 0.35,
    "warranty": 0.20,
    "adapt_availability": 0.15,
    "adapt_coverage": 0.15,
    "adapt_threshold_coverage": 0.20,
    "adapt_mean": 0.15,
    "adapt_median": 0.08,
    "adapt_q20": 0.12,
    "adapt_scene_balance": 0.15,
    "ip_rating": 0.60,
    "explosion_cert": 0.40,
    "trl": 1.00,
    "capacity": 1.00,
}
ADAPTATION_INDICATORS = {
    "A0_full": [
        "adapt_availability", "adapt_coverage", "adapt_threshold_coverage", "adapt_mean",
        "adapt_median", "adapt_q20", "adapt_scene_balance",
    ],
    "A1_central": [
        "adapt_availability", "adapt_coverage", "adapt_threshold_coverage", "adapt_mean", "adapt_median",
    ],
    "A2_robust": [
        "adapt_availability", "adapt_coverage", "adapt_threshold_coverage", "adapt_median",
        "adapt_q20", "adapt_scene_balance",
    ],
    "A3_balanced": [
        "adapt_availability", "adapt_threshold_coverage", "adapt_mean", "adapt_scene_balance",
    ],
}
BASE_INDICATORS = [
    "dof", "payload", "speed", "endurance", "precision", "generalization",
    "perception_level", "price", "annual_maintenance", "warranty",
    "ip_rating", "explosion_cert", "trl", "capacity",
]


def clean_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result.columns = [str(column).replace("\n", "") for column in result.columns]
    return result


def save_csv(frame: pd.DataFrame, name: str, directory: Path = RESULT_DIR, **kwargs) -> None:
    frame.to_csv(directory / name, index=False, encoding="utf-8-sig", **kwargs)


def markdown_table(frame: pd.DataFrame) -> str:
    display = frame.copy()
    for column in display.select_dtypes(include=[np.floating]).columns:
        display[column] = display[column].map(lambda value: f"{value:.4f}")
    headers = [str(column) for column in display.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in display.astype(str).itertuples(index=False, name=None):
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def ordered_ranks(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def scale_100(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    span = np.nanmax(values) - np.nanmin(values)
    if span <= 1e-15:
        return np.full(len(values), 50.0)
    return 100.0 * (values - np.nanmin(values)) / span


def normalize(frame: pd.DataFrame, method: str, indicators: list[str]) -> np.ndarray:
    raw = frame[indicators].to_numpy(dtype=float)
    work = raw.copy()
    rate_cols = {"adapt_availability", "adapt_coverage", "adapt_threshold_coverage", "adapt_scene_balance"}
    for j, key in enumerate(indicators):
        missing = np.isnan(work[:, j])
        if missing.any():
            if key not in {"adapt_mean", "adapt_median", "adapt_q20"}:
                raise ValueError(f"仅允许条件适配中心统计存在缺失，实际为{key}")
            work[missing, j] = np.nanmin(work[:, j])
    if "winsor" in method:
        for j, key in enumerate(indicators):
            if key == "explosion_cert" or key in rate_cols or np.unique(work[:, j]).size <= 2:
                continue
            lower, upper = np.nanpercentile(work[:, j], [5, 95])
            work[:, j] = np.clip(work[:, j], lower, upper)
    for j, key in enumerate(indicators):
        if INDICATOR_META[key]["direction"] == "cost":
            work[:, j] = -work[:, j]
    result = np.zeros_like(work, dtype=float)
    for j in range(work.shape[1]):
        values = work[:, j]
        if np.nanmax(values) - np.nanmin(values) <= 1e-15:
            result[:, j] = 0.5
        elif method.endswith("rank"):
            result[:, j] = (rankdata(values, method="average") - 1.0) / (len(values) - 1.0)
        elif method.endswith("robust"):
            median = np.nanmedian(values)
            q25, q75 = np.nanpercentile(values, [25, 75])
            iqr = q75 - q25
            if iqr <= 1e-15:
                iqr = np.nanstd(values)
            z = (values - median) / max(iqr, 1e-12)
            result[:, j] = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        else:
            result[:, j] = (values - np.nanmin(values)) / (np.nanmax(values) - np.nanmin(values))
    if not np.isfinite(result).all():
        raise ValueError(f"预处理产生非有限值: {method}")
    return result


def entropy_weights(y: np.ndarray, eps: float = 0.50) -> np.ndarray:
    n = y.shape[0]
    y_shift = y + eps
    p = y_shift / y_shift.sum(axis=0)
    plnp = p * np.log(p)
    entropy = -plnp.sum(axis=0) / np.log(n)
    divergence = np.maximum(0.0, 1.0 - entropy)
    if divergence.sum() <= 1e-15:
        return np.full(y.shape[1], 1.0 / y.shape[1])
    return divergence / divergence.sum()


def critic_weights(y: np.ndarray) -> np.ndarray:
    std = y.std(axis=0, ddof=0)
    if y.shape[1] == 1:
        return np.ones(1)
    nonconstant = std > 1e-15
    corr = np.zeros((y.shape[1], y.shape[1]), dtype=float)
    if nonconstant.sum() >= 2:
        corr[np.ix_(nonconstant, nonconstant)] = np.corrcoef(y[:, nonconstant], rowvar=False)
    np.fill_diagonal(corr, 1.0)
    information = std * (1.0 - corr).sum(axis=0)
    information = np.maximum(information, 0.0)
    if information.sum() <= 1e-15:
        return np.full(y.shape[1], 1.0 / y.shape[1])
    return information / information.sum()


def transparent_weights(indicators: list[str]) -> np.ndarray:
    raw = np.array([
        CLUSTER_WEIGHTS[INDICATOR_META[key]["cluster"]] * RULE_WITHIN_CLUSTER[key]
        for key in indicators
    ], dtype=float)
    return raw / raw.sum()


def make_weights(y: np.ndarray, indicators: list[str]) -> dict[str, np.ndarray]:
    equal = np.full(len(indicators), 1.0 / len(indicators))
    transparent = transparent_weights(indicators)
    entropy = entropy_weights(y)
    critic = critic_weights(y)
    combination = 0.50 * transparent + 0.25 * entropy + 0.25 * critic
    result = {
        "equal": equal,
        "transparent": transparent,
        "entropy": entropy,
        "CRITIC": critic,
        "combination": combination / combination.sum(),
    }
    for name, weights in result.items():
        if not np.isclose(weights.sum(), 1.0, atol=1e-10) or (weights < -1e-12).any():
            raise ValueError(f"权重非法: {name}")
    return result


def model_scores(y: np.ndarray, weights: np.ndarray, vikor_v: float = VIKOR_V, gra_rho: float = GRA_RHO) -> dict[str, np.ndarray]:
    weighted = y * weights
    ideal_best = weighted.max(axis=0)
    ideal_worst = weighted.min(axis=0)
    d_best = np.sqrt(((weighted - ideal_best) ** 2).sum(axis=1))
    d_worst = np.sqrt(((weighted - ideal_worst) ** 2).sum(axis=1))
    topsis = d_worst / np.maximum(d_best + d_worst, 1e-15)

    best = y.max(axis=0)
    worst = y.min(axis=0)
    regret = weights * (best - y) / np.maximum(best - worst, 1e-15)
    group_utility = regret.sum(axis=1)
    non_binary = np.array([np.unique(y[:, j]).size > 2 for j in range(y.shape[1])])
    individual_regret = regret[:, non_binary].max(axis=1) if non_binary.any() else regret.max(axis=1)

    def minmax(values: np.ndarray) -> np.ndarray:
        span = values.max() - values.min()
        return np.zeros_like(values) if span <= 1e-15 else (values - values.min()) / span

    vikor_q = vikor_v * minmax(group_utility) + (1 - vikor_v) * minmax(individual_regret)
    vikor = 1.0 - vikor_q

    ideal = y.max(axis=0)
    difference = np.abs(y - ideal)
    delta_min = difference.min()
    delta_max = difference.max()
    coefficient = (delta_min + gra_rho * delta_max) / (difference + gra_rho * delta_max + 1e-15)
    gra = coefficient @ weights
    linear = y @ weights
    return {
        "TOPSIS": scale_100(topsis),
        "VIKOR": scale_100(vikor),
        "GRA": scale_100(gra),
        "LinearUtility": scale_100(linear),
    }


def evaluate(y: np.ndarray, weights: np.ndarray, vikor_v: float = VIKOR_V, gra_rho: float = GRA_RHO) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray], np.ndarray]:
    scores = model_scores(y, weights, vikor_v=vikor_v, gra_rho=gra_rho)
    unified = np.mean(np.column_stack([scores[model] for model in MODELS]), axis=1)
    ranks = {model: ordered_ranks(scores[model]) for model in MODELS}
    unified_rank = ordered_ranks(unified)
    return scores, unified, ranks, unified_rank


def adaptation_aggregate(matrix: pd.DataFrame, sites: pd.DataFrame, product_ids: list[str]) -> pd.DataFrame:
    scores = matrix[product_ids].to_numpy(dtype=float)
    thresholds = sites["适配分阈值"].to_numpy(dtype=float)[:, None]
    valid = scores >= 0
    passed = valid & (scores >= thresholds)
    records: dict[str, list[float]] = {key: [] for key in [
        "adapt_availability", "adapt_coverage", "adapt_threshold_coverage", "adapt_mean",
        "adapt_median", "adapt_q20", "adapt_scene_balance", "valid_site_count",
        "threshold_pass_count", "represented_scenario_count",
    ]}
    scenario_names = sites["场景类别"].drop_duplicates().tolist()
    for j, _ in enumerate(product_ids):
        values = scores[valid[:, j], j]
        if len(values) == 0:
            for key in ["adapt_mean", "adapt_median", "adapt_q20"]:
                records[key].append(np.nan)
            for key in ["adapt_availability", "adapt_coverage", "adapt_threshold_coverage", "adapt_scene_balance"]:
                records[key].append(0.0)
            for key in ["valid_site_count", "threshold_pass_count", "represented_scenario_count"]:
                records[key].append(0)
            continue
        scenario_means = []
        for scenario in scenario_names:
            scene_mask = sites["场景类别"].eq(scenario).to_numpy() & valid[:, j]
            if scene_mask.any():
                scenario_means.append(scores[scene_mask, j].mean())
        scenario_means_array = np.asarray(scenario_means)
        cv = scenario_means_array.std(ddof=0) / max(scenario_means_array.mean(), 1e-15)
        scenario_coverage = len(scenario_means) / len(scenario_names)
        balance = max(0.0, 1.0 - cv) * scenario_coverage
        records["adapt_availability"].append(float(valid[:, j].any()))
        records["adapt_coverage"].append(valid[:, j].mean())
        records["adapt_threshold_coverage"].append(passed[:, j].mean())
        records["adapt_mean"].append(values.mean() / 100.0)
        records["adapt_median"].append(np.median(values) / 100.0)
        records["adapt_q20"].append(np.quantile(values, 0.20) / 100.0)
        records["adapt_scene_balance"].append(balance)
        records["valid_site_count"].append(int(valid[:, j].sum()))
        records["threshold_pass_count"].append(int(passed[:, j].sum()))
        records["represented_scenario_count"].append(len(scenario_means))
    return pd.DataFrame(records, index=product_ids)


def build_indicator_frame(products: pd.DataFrame, adaptation: pd.DataFrame) -> pd.DataFrame:
    perception_map = {"基础感知": 1, "三维感知": 2, "冗余感知与边缘算力": 3}

    def perception_level(text: str) -> int:
        if "边缘算力" in text:
            return perception_map["冗余感知与边缘算力"]
        if "3D激光雷达" in text:
            return perception_map["三维感知"]
        return perception_map["基础感知"]

    frame = pd.DataFrame(index=products["产品编号"])
    source_map = {
        "dof": "自由度(DOF)", "payload": "额定负载(kg)", "speed": "移动速度(m/s)",
        "endurance": "续航(h)", "precision": "重复定位精度(mm)",
        "generalization": "智能泛化评分(0-100)", "price": "单价(万元/台)",
        "annual_maintenance": "年运维(万元/台·年)", "warranty": "质保(年)",
        "trl": "TRL成熟度", "capacity": "单台日均产能(单/日)",
    }
    for key, source in source_map.items():
        frame[key] = products.set_index("产品编号")[source]
    frame["perception_level"] = products.set_index("产品编号")["感知配置"].map(perception_level)
    frame["ip_rating"] = products.set_index("产品编号")["防护等级"].str.extract(r"(\d+)").astype(int)
    frame["explosion_cert"] = products.set_index("产品编号")["防爆认证"].map({"否": 0, "是": 1})
    for key in ADAPTATION_INDICATORS["A0_full"]:
        frame[key] = adaptation[key]
    return frame


def indicator_metadata() -> dict[str, dict[str, str]]:
    definitions = [
        ("dof", "自由度", "性能", "benefit", "个", "附件1-自由度(DOF)", "原值", "关节与整机可控自由程度"),
        ("payload", "额定负载", "性能", "benefit", "kg", "附件1-额定负载", "原值", "额定工况搬运能力"),
        ("speed", "移动速度", "性能", "benefit", "m/s", "附件1-移动速度", "原值", "平地最大移动速度；场景限速在问题三处理"),
        ("endurance", "续航", "性能", "benefit", "h", "附件1-续航", "原值", "单次满电连续作业时长"),
        ("precision", "重复定位精度", "性能", "cost", "mm", "附件1-重复定位精度", "原值，数值越小越优", "末端重复定位误差"),
        ("generalization", "智能泛化", "性能", "benefit", "0—100分", "附件1-智能泛化评分", "原值/100仅用于展示，预处理使用原值", "跨任务泛化能力"),
        ("perception_level", "感知配置等级", "性能", "benefit", "1—3级", "附件1-感知配置", "基础=1；含3D激光雷达=2；含边缘算力=3", "透明文本规则，不使用专家问卷"),
        ("price", "购置单价", "经济", "cost", "万元/台", "附件1-单价", "2026基准价，原值越小越优", "不含补贴与跨年降价，避免重复计价"),
        ("annual_maintenance", "年运维", "经济", "cost", "万元/(台·年)", "附件1-年运维", "原值越小越优", "名义年运维，不在本题重复计算质保减免"),
        ("warranty", "质保年限", "经济", "benefit", "年", "附件1-质保", "原值", "厂家质保覆盖时长"),
        ("adapt_availability", "是否存在非负适配", "适配", "benefit", "0/1", "附件3", "至少一个非负适配站点=1，否则=0；与条件统计插补分开", "防止全域无可行产品因条件统计插补被高估"),
        ("adapt_coverage", "非负适配站点覆盖率", "适配", "benefit", "比例", "附件3与附件2", "非负适配站点数/36；-1仅记不可行，不记0分", "衡量可行广度"),
        ("adapt_threshold_coverage", "达阈值站点覆盖率", "适配", "benefit", "比例", "附件3与清洗后附件2", "适配分≥站点适配分阈值的站点数/36", "同时满足非负和真实站点适配阈值（0—100原量纲）"),
        ("adapt_mean", "条件适配均值", "适配", "benefit", "0—1", "附件3", "仅非负适配分均值/100", "不可行站点不进入均值"),
        ("adapt_median", "条件适配中位数", "适配", "benefit", "0—1", "附件3", "仅非负适配分中位数/100", "降低极端适配分影响"),
        ("adapt_q20", "条件适配20%分位数", "适配", "benefit", "0—1", "附件3", "仅非负适配分20%分位数/100", "刻画可行站点中的低端表现"),
        ("adapt_scene_balance", "场景均衡指数", "适配", "benefit", "0—1", "附件3与附件2场景类别", "max(0,1-CV(七场景条件均值))×有非负适配场景数/7", "同时反映跨场景离散和场景覆盖，不对缺失场景补0"),
        ("ip_rating", "防护等级", "安全", "benefit", "IP数值", "附件1-防护等级", "IP54—IP67提取数值54—67", "环境防护能力；场景硬门槛仍由矩阵与约束表判定"),
        ("explosion_cert", "防爆认证", "安全", "benefit", "0/1", "附件1-防爆认证", "否=0，是=1", "认证禀赋；不代表所有场景均强制要求"),
        ("trl", "TRL成熟度", "成熟度", "benefit", "级", "附件1-TRL成熟度", "原值", "技术成熟度1—9级"),
        ("capacity", "标称单台日均产能", "产能", "benefit", "单/日", "附件1-单台日均产能", "标称原值；问题三覆盖计算另乘0.92", "本题评价供给能力，不预设采购量"),
    ]
    return {
        key: {
            "indicator": key, "indicator_cn": cn, "cluster": cluster,
            "direction": direction, "unit": unit, "source": source,
            "definition_transform": transform, "meaning": meaning,
        }
        for key, cn, cluster, direction, unit, source, transform, meaning in definitions
    }


INDICATOR_META = indicator_metadata()
ALL_INDICATORS = list(INDICATOR_META)


def indicators_for(adaptation_set: str) -> list[str]:
    return BASE_INDICATORS[:10] + ADAPTATION_INDICATORS[adaptation_set] + BASE_INDICATORS[10:]


def deployment_gate(product_ids: list[str]) -> pd.DataFrame:
    """用问题三同一套硬约束统计每款产品能部署的站点数和可服务任务量。"""
    ins = Instance.from_excel()
    demand = ins.D
    rows = []
    for pid in product_ids:
        j = ins.pids.index(pid)
        sites = np.flatnonzero(ins.feasible_matrix[:, j])
        rows.append({
            "product_id": pid,
            "deployable_site_count": int(len(sites)),
            "serviceable_demand": float(demand[sites].sum()) if len(sites) else 0.0,
            "deployable": bool(len(sites) > 0),
        })
    return pd.DataFrame(rows)


def baseline_table(products: pd.DataFrame, y: np.ndarray, weights: dict[str, np.ndarray], indicators: list[str]) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray], np.ndarray]:
    selected_weights = weights[BASELINE_WEIGHT]
    scores, unified, ranks, unified_rank = evaluate(y, selected_weights)
    result = products[["产品编号", "产品型号", "机型类别", "厂商代号"]].copy()
    result.columns = ["product_id", "model_code", "robot_type", "manufacturer"]
    for model in MODELS:
        result[f"score_{model}"] = scores[model]
        result[f"rank_{model}"] = ranks[model]
    result["unified_score"] = unified
    result["unified_rank"] = unified_rank
    result["global_top15"] = result["unified_rank"] <= 15
    return result, scores, unified, ranks, unified_rank


def main() -> None:
    products = clean_columns(pd.read_excel(DATA_PATH, sheet_name="01-附件1产品库", header=1))
    sites = clean_columns(pd.read_excel(DATA_PATH, sheet_name="02-附件2站点需求", header=1))
    matrix = clean_columns(pd.read_excel(DATA_PATH, sheet_name="03-附件3适配矩阵", header=1))
    product_ids = products["产品编号"].tolist()
    assert len(product_ids) == 48 and len(set(product_ids)) == 48
    assert len(sites) == 36 and matrix[product_ids].shape == (36, 48)
    assert not products.isna().any().any() and not sites.isna().any().any()
    assert set(np.unique(matrix[product_ids].to_numpy())) - set(range(101)) == {-1}

    adaptation = adaptation_aggregate(matrix, sites, product_ids)
    indicator_frame = build_indicator_frame(products, adaptation)
    save_csv(products, "清洗后产品库.csv")
    save_csv(sites, "清洗后站点需求.csv")
    save_csv(matrix, "清洗后适配矩阵.csv")
    save_csv(indicator_frame.rename_axis("product_id").reset_index(), "产品指标原始值.csv")
    missing_adaptation_rows = []
    for product_id in product_ids:
        for key in ["adapt_mean", "adapt_median", "adapt_q20"]:
            if pd.isna(indicator_frame.loc[product_id, key]):
                missing_adaptation_rows.append({
                    "product_id": product_id, "indicator": key, "raw_value": "NA（无非负适配站点）",
                    "model_matrix_imputation": float(indicator_frame[key].min()),
                    "imputation_rule": "全产品该条件统计的最小值（避免高估0可行产品）；-1不转为0；是否有非负适配和两个覆盖率保持0",
                })
    save_csv(pd.DataFrame(missing_adaptation_rows), "缺失适配条件统计处理.csv")

    dictionary = pd.DataFrame([INDICATOR_META[key] for key in ALL_INDICATORS])
    dictionary["baseline_included"] = True
    dictionary["weight_basis"] = "等权/透明规则/熵权/CRITIC/组合并列留痕；不使用AHP问卷"
    save_csv(dictionary, "指标字典.csv")

    audit = pd.DataFrame([
        {"check": "产品数", "value": len(products), "expected": 48, "passed": len(products) == 48},
        {"check": "站点数", "value": len(sites), "expected": 36, "passed": len(sites) == 36},
        {"check": "适配矩阵规模", "value": matrix[product_ids].size, "expected": 1728, "passed": matrix[product_ids].size == 1728},
        {"check": "产品缺失单元格", "value": int(products.isna().sum().sum()), "expected": 0, "passed": not products.isna().any().any()},
        {"check": "非负适配组合数", "value": int((matrix[product_ids] >= 0).sum().sum()), "expected": 607, "passed": int((matrix[product_ids] >= 0).sum().sum()) == 607},
        {"check": "不可行组合数", "value": int((matrix[product_ids] == -1).sum().sum()), "expected": 1121, "passed": int((matrix[product_ids] == -1).sum().sum()) == 1121},
        {"check": "无非负适配站点产品数", "value": int((adaptation["valid_site_count"] == 0).sum()), "expected": 2, "passed": int((adaptation["valid_site_count"] == 0).sum()) == 2},
        {"check": "达阈值覆盖率与非负覆盖率不再退化重合", "value": bool(not np.allclose(adaptation["adapt_threshold_coverage"], adaptation["adapt_coverage"])), "expected": True, "passed": bool(not np.allclose(adaptation["adapt_threshold_coverage"], adaptation["adapt_coverage"]))},
        {"check": "运维/单价均在8%—15%", "value": bool(((products["年运维(万元/台·年)"] / products["单价(万元/台)"] >= 0.08) & (products["年运维(万元/台·年)"] / products["单价(万元/台)"] <= 0.15)).all()), "expected": True, "passed": bool(((products["年运维(万元/台·年)"] / products["单价(万元/台)"] >= 0.08) & (products["年运维(万元/台·年)"] / products["单价(万元/台)"] <= 0.15)).all())},
    ])
    save_csv(audit, "输入数据核验.csv")

    adapt_output = adaptation.rename_axis("product_id").reset_index()
    for key in ADAPTATION_INDICATORS["A0_full"]:
        adapt_output[f"rank_{key}"] = ordered_ranks(adapt_output[key].to_numpy())
    save_csv(adapt_output, "适配聚合对照.csv")
    adapt_corr = adaptation[ADAPTATION_INDICATORS["A0_full"]].corr(method="spearman")
    adapt_corr.to_csv(RESULT_DIR / "适配指标秩相关.csv", encoding="utf-8-sig")

    baseline_indicators = indicators_for(BASELINE_ADAPTATION)
    y_baseline = normalize(indicator_frame, BASELINE_PREPROCESSING, baseline_indicators)
    weights_baseline = make_weights(y_baseline, baseline_indicators)
    baseline, baseline_scores, baseline_unified, baseline_ranks, baseline_unified_rank = baseline_table(
        products, y_baseline, weights_baseline, baseline_indicators
    )
    gate = deployment_gate(baseline["product_id"].tolist())
    baseline = baseline.merge(gate, on="product_id", how="left")
    baseline["deployable_rank"] = np.nan
    deployable_order = baseline.loc[baseline["deployable"]].sort_values(["unified_rank", "product_id"]).copy()
    deployable_order["deployable_rank"] = np.arange(1, len(deployable_order) + 1)
    baseline.loc[deployable_order.index, "deployable_rank"] = deployable_order["deployable_rank"].to_numpy()
    save_csv(baseline.sort_values("unified_rank"), "基准48款统一排序.csv")
    save_csv(baseline.nsmallest(15, "unified_rank"), "全局前15.csv")
    save_csv(deployable_order, "可部署采购短名单.csv")
    blocked = baseline.loc[(~baseline["deployable"]) & (baseline["unified_rank"] <= 15)].sort_values("unified_rank")
    save_csv(blocked, "技术前15中当前不可部署.csv")

    weight_table = pd.DataFrame([INDICATOR_META[key] for key in baseline_indicators])
    for name, values in weights_baseline.items():
        weight_table[name] = values
    save_csv(weight_table, "基准权重方案.csv")

    preprocessing_long = []
    preprocessing_arrays: dict[tuple[str, str], np.ndarray] = {}
    configuration_weights = []
    configuration_rows = []
    configuration_product_rows = []
    weight_scheme_rows = []
    config_unified_rank_matrix: dict[str, np.ndarray] = {}
    config_top15_sets: dict[str, set[str]] = {}

    for preprocessing_name, adaptation_name, weight_name in product(PREPROCESSINGS, ADAPTATION_SETS, WEIGHT_SCHEMES):
        indicators = indicators_for(adaptation_name)
        key = (preprocessing_name, adaptation_name)
        if key not in preprocessing_arrays:
            y = normalize(indicator_frame, preprocessing_name, indicators)
            preprocessing_arrays[key] = y
            for row_index, product_id in enumerate(product_ids):
                for column_index, indicator in enumerate(indicators):
                    preprocessing_long.append({
                        "product_id": product_id, "preprocessing": preprocessing_name,
                        "adaptation_set": adaptation_name, "indicator": indicator,
                        "normalized_value": y[row_index, column_index],
                    })
        else:
            y = preprocessing_arrays[key]
        current_weights = make_weights(y, indicators)
        weights = current_weights[weight_name]
        config_id = f"{preprocessing_name}|{adaptation_name}|{weight_name}"
        scores, unified, ranks, unified_rank = evaluate(y, weights)
        config_unified_rank_matrix[config_id] = unified_rank
        config_top15_sets[config_id] = set(np.array(product_ids)[unified_rank <= 15])
        configuration_rows.append({
            "config_id": config_id, "preprocessing": preprocessing_name,
            "adaptation_set": adaptation_name, "weight_scheme": weight_name,
            "indicator_count": len(indicators), "vikor_v": VIKOR_V, "gra_rho": GRA_RHO,
        })
        for j, indicator in enumerate(indicators):
            configuration_weights.append({
                "config_id": config_id, "indicator": indicator,
                "weight_scheme": weight_name, "weight": weights[j],
                "entropy_weight": current_weights["entropy"][j],
                "CRITIC_weight": current_weights["CRITIC"][j],
                "transparent_weight": current_weights["transparent"][j],
            })
        for i, product_id in enumerate(product_ids):
            row = {
                "config_id": config_id, "product_id": product_id,
                "unified_score": unified[i], "unified_rank": unified_rank[i],
            }
            for model in MODELS:
                row[f"score_{model}"] = scores[model][i]
                row[f"rank_{model}"] = ranks[model][i]
            configuration_product_rows.append(row)
        if preprocessing_name == BASELINE_PREPROCESSING and adaptation_name == BASELINE_ADAPTATION:
            for i, product_id in enumerate(product_ids):
                weight_scheme_rows.append({
                    "weight_scheme": weight_name, "product_id": product_id,
                    "unified_score": unified[i], "unified_rank": unified_rank[i],
                    **{f"rank_{model}": ranks[model][i] for model in MODELS},
                })

    save_csv(pd.DataFrame(preprocessing_long), "预处理标准化长表.csv.gz", compression="gzip")
    save_csv(pd.DataFrame(configuration_rows), "跨口径配置字典.csv")
    save_csv(pd.DataFrame(configuration_weights), "跨口径配置权重.csv.gz", compression="gzip")
    configuration_products = pd.DataFrame(configuration_product_rows)
    type_lookup = products.set_index("产品编号")["机型类别"]
    configuration_products["robot_type"] = configuration_products["product_id"].map(type_lookup)
    configuration_products["type_rank"] = configuration_products.groupby(["config_id", "robot_type"])["unified_score"].transform(lambda values: ordered_ranks(values.to_numpy()))
    save_csv(configuration_products, "跨口径完整得分排名.csv.gz", compression="gzip")
    save_csv(pd.DataFrame(weight_scheme_rows), "权重方案完整排名.csv")

    configuration_metadata = pd.DataFrame(configuration_rows)
    sensitivity_base = configuration_products.merge(configuration_metadata, on="config_id")
    sensitivity_decomposition = pd.DataFrame(index=product_ids)
    sensitivity_filters = {
        "preprocessing": (sensitivity_base["adaptation_set"] == BASELINE_ADAPTATION) & (sensitivity_base["weight_scheme"] == BASELINE_WEIGHT),
        "adaptation_set": (sensitivity_base["preprocessing"] == BASELINE_PREPROCESSING) & (sensitivity_base["weight_scheme"] == BASELINE_WEIGHT),
        "weight_scheme": (sensitivity_base["preprocessing"] == BASELINE_PREPROCESSING) & (sensitivity_base["adaptation_set"] == BASELINE_ADAPTATION),
    }
    for dimension, mask in sensitivity_filters.items():
        grouped = sensitivity_base[mask].groupby("product_id")["unified_rank"]
        sensitivity_decomposition[f"{dimension}_rank_min"] = grouped.min()
        sensitivity_decomposition[f"{dimension}_rank_max"] = grouped.max()
        sensitivity_decomposition[f"{dimension}_rank_range"] = grouped.max() - grouped.min()
        sensitivity_decomposition[f"{dimension}_top15_share"] = sensitivity_base[mask].assign(top15=sensitivity_base[mask]["unified_rank"] <= 15).groupby("product_id")["top15"].mean()
    baseline_config = sensitivity_base[(sensitivity_base["preprocessing"] == BASELINE_PREPROCESSING) & (sensitivity_base["adaptation_set"] == BASELINE_ADAPTATION) & (sensitivity_base["weight_scheme"] == BASELINE_WEIGHT)]
    sensitivity_decomposition["model_rank_range"] = baseline_config.set_index("product_id")[[f"rank_{model}" for model in MODELS]].max(axis=1) - baseline_config.set_index("product_id")[[f"rank_{model}" for model in MODELS]].min(axis=1)
    save_csv(sensitivity_decomposition.rename_axis("product_id").reset_index(), "口径敏感性分解.csv")
    type_stability = configuration_products.groupby("product_id").agg(
        robot_type=("robot_type", "first"), cross_config_type_rank_min=("type_rank", "min"),
        cross_config_type_rank_max=("type_rank", "max"),
    )
    type_stability["cross_config_type_top3_share"] = configuration_products.assign(type_top3=configuration_products["type_rank"] <= 3).groupby("product_id")["type_top3"].mean()
    save_csv(type_stability.rename_axis("product_id").reset_index(), "机型分类跨口径稳定性.csv")

    config_ids = list(config_unified_rank_matrix)
    unified_rank_frame = pd.DataFrame({key: config_unified_rank_matrix[key] for key in config_ids}, index=product_ids)
    config_spearman = unified_rank_frame.corr(method="spearman")
    config_spearman.to_csv(RESULT_DIR / "跨配置统一排名秩相关矩阵.csv", encoding="utf-8-sig")
    config_overlap = pd.DataFrame(index=config_ids, columns=config_ids, dtype=float)
    for left in config_ids:
        for right in config_ids:
            config_overlap.loc[left, right] = len(config_top15_sets[left] & config_top15_sets[right]) / 15.0
    config_overlap.to_csv(RESULT_DIR / "跨配置前15重合率矩阵.csv", encoding="utf-8-sig")

    cross_stats = pd.DataFrame(index=product_ids)
    cross_stats["cross_config_rank_min"] = unified_rank_frame.min(axis=1)
    cross_stats["cross_config_rank_q05"] = unified_rank_frame.quantile(0.05, axis=1)
    cross_stats["cross_config_rank_median"] = unified_rank_frame.median(axis=1)
    cross_stats["cross_config_rank_q95"] = unified_rank_frame.quantile(0.95, axis=1)
    cross_stats["cross_config_rank_max"] = unified_rank_frame.max(axis=1)
    cross_stats["cross_config_top15_share"] = (unified_rank_frame <= 15).mean(axis=1)
    model_rank_columns = [f"rank_{model}" for model in MODELS]
    all_model_ranks = configuration_products.pivot_table(index="product_id", columns="config_id", values=model_rank_columns, aggfunc="first")
    cross_stats["all_model_config_rank_range"] = all_model_ranks.max(axis=1) - all_model_ranks.min(axis=1)
    save_csv(cross_stats.rename_axis("product_id").reset_index(), "跨预处理适配权重稳健性.csv")

    baseline_rank_frame = baseline.set_index("product_id")[[f"rank_{model}" for model in MODELS]]
    baseline_rank_frame.columns = MODELS
    model_corr = baseline_rank_frame.corr(method="spearman")
    model_corr.to_csv(RESULT_DIR / "基准模型秩相关.csv", encoding="utf-8-sig")
    model_overlap = pd.DataFrame(index=MODELS, columns=MODELS, dtype=float)
    for left in MODELS:
        for right in MODELS:
            left_set = set(baseline.loc[baseline[f"rank_{left}"] <= 15, "product_id"])
            right_set = set(baseline.loc[baseline[f"rank_{right}"] <= 15, "product_id"])
            model_overlap.loc[left, right] = len(left_set & right_set) / 15.0
    model_overlap.to_csv(RESULT_DIR / "基准模型前15重合率.csv", encoding="utf-8-sig")
    model_differences = baseline[["product_id", "model_code", "unified_rank"] + [f"rank_{model}" for model in MODELS]].copy()
    model_differences["model_rank_min"] = model_differences[[f"rank_{model}" for model in MODELS]].min(axis=1)
    model_differences["model_rank_max"] = model_differences[[f"rank_{model}" for model in MODELS]].max(axis=1)
    model_differences["model_rank_range"] = model_differences["model_rank_max"] - model_differences["model_rank_min"]
    save_csv(model_differences.sort_values("model_rank_range", ascending=False), "模型敏感产品.csv")

    single_weight_rows = []
    single_weight_vectors = []
    base_weights = weights_baseline[BASELINE_WEIGHT]
    for indicator_index, indicator in enumerate(baseline_indicators):
        for factor in [0.0, 0.5, 1.5, 2.0]:
            perturbed = base_weights.copy()
            perturbed[indicator_index] *= factor
            if perturbed.sum() <= 1e-15:
                continue
            perturbed /= perturbed.sum()
            scores, unified, ranks, unified_rank = evaluate(y_baseline, perturbed)
            for weight_index, weight_indicator in enumerate(baseline_indicators):
                single_weight_vectors.append({
                    "indicator": indicator, "factor": factor,
                    "weight_indicator": weight_indicator, "weight": perturbed[weight_index],
                })
            for i, product_id in enumerate(product_ids):
                single_weight_rows.append({
                    "indicator": indicator, "factor": factor, "product_id": product_id,
                    "perturbed_weight": perturbed[indicator_index],
                    "unified_score": unified[i], "unified_rank": unified_rank[i],
                    **{f"rank_{model}": ranks[model][i] for model in MODELS},
                })
    single_weight = pd.DataFrame(single_weight_rows)
    save_csv(single_weight, "单权重扰动完整结果.csv.gz", compression="gzip")
    save_csv(pd.DataFrame(single_weight_vectors), "单权重扰动完整权重向量.csv")
    single_summary = single_weight.groupby(["indicator", "factor", "product_id"], as_index=False)["unified_rank"].first()
    single_summary = single_summary.groupby(["indicator", "product_id"])["unified_rank"].agg(["min", "max", "mean"]).reset_index()
    single_summary["top15_share"] = single_weight.assign(top15=single_weight["unified_rank"] <= 15).groupby(["indicator", "product_id"])["top15"].mean().values
    save_csv(single_summary, "单权重扰动摘要.csv")
    key_weight_rows = []
    baseline_top = set(baseline.loc[baseline["global_top15"], "product_id"])
    for (indicator, factor), group in single_weight.groupby(["indicator", "factor"]):
        current_top = set(group.loc[group["unified_rank"] <= 15, "product_id"])
        key_weight_rows.append({
            "indicator": indicator, "factor": factor,
            "top15_turnover": len(baseline_top ^ current_top) // 2,
            "max_rank_shift_vs_baseline": int(np.max(np.abs(group.sort_values("product_id")["unified_rank"].to_numpy() - baseline.sort_values("product_id")["unified_rank"].to_numpy()))),
        })
    key_weight_changes = pd.DataFrame(key_weight_rows)
    key_weights = key_weight_changes.groupby("indicator").agg(
        max_top15_turnover=("top15_turnover", "max"),
        max_rank_shift=("max_rank_shift_vs_baseline", "max"),
    ).reset_index().sort_values(["max_top15_turnover", "max_rank_shift"], ascending=False)
    save_csv(key_weights, "关键权重识别.csv")

    cluster_rows = []
    cluster_weight_vectors = []
    for cluster in CLUSTER_WEIGHTS:
        cluster_indices = [i for i, key in enumerate(baseline_indicators) if INDICATOR_META[key]["cluster"] == cluster]
        for factor in [0.5, 0.75, 1.25, 1.5, 2.0]:
            perturbed = base_weights.copy()
            perturbed[cluster_indices] *= factor
            perturbed /= perturbed.sum()
            scores, unified, ranks, unified_rank = evaluate(y_baseline, perturbed)
            for weight_index, weight_indicator in enumerate(baseline_indicators):
                cluster_weight_vectors.append({
                    "cluster": cluster, "factor": factor,
                    "weight_indicator": weight_indicator, "weight": perturbed[weight_index],
                })
            for i, product_id in enumerate(product_ids):
                cluster_rows.append({
                    "cluster": cluster, "factor": factor, "product_id": product_id,
                    "cluster_weight_after": perturbed[cluster_indices].sum(),
                    "unified_score": unified[i], "unified_rank": unified_rank[i],
                    **{f"rank_{model}": ranks[model][i] for model in MODELS},
                })
    cluster_perturbation = pd.DataFrame(cluster_rows)
    save_csv(cluster_perturbation, "指标簇扰动完整结果.csv.gz", compression="gzip")
    save_csv(pd.DataFrame(cluster_weight_vectors), "指标簇扰动完整权重向量.csv")
    cluster_summary = cluster_perturbation.groupby(["cluster", "product_id"])["unified_rank"].agg(["min", "max", "mean"]).reset_index()
    cluster_summary["top15_share"] = cluster_perturbation.assign(top15=cluster_perturbation["unified_rank"] <= 15).groupby(["cluster", "product_id"])["top15"].mean().values
    save_csv(cluster_summary, "指标簇扰动摘要.csv")

    rng = np.random.default_rng(SEED)
    random_weights = rng.dirichlet(DIRICHLET_CONCENTRATION * base_weights, size=N_RANDOM)
    random_model_top15_counts = {model: np.zeros(48, dtype=int) for model in MODELS}
    n_prod = len(product_ids)
    total_rows = N_RANDOM * n_prod
    draw_col = np.repeat(np.arange(N_RANDOM, dtype=int), n_prod)
    pid_col = np.tile(np.asarray(product_ids, dtype=object), N_RANDOM)
    u_score_col = np.empty(total_rows, dtype=float)
    u_rank_col = np.empty(total_rows, dtype=int)
    model_rank_cols = {model: np.empty(total_rows, dtype=int) for model in MODELS}
    for draw, weights in enumerate(random_weights):
        _, unified, ranks, unified_rank = evaluate(y_baseline, weights)
        sl = slice(draw * n_prod, (draw + 1) * n_prod)
        u_score_col[sl] = unified
        u_rank_col[sl] = unified_rank
        for model in MODELS:
            random_model_top15_counts[model] += (ranks[model] <= 15).astype(int)
            model_rank_cols[model][sl] = ranks[model]
    random_rankings = pd.DataFrame({
        "draw": draw_col,
        "product_id": pid_col,
        "unified_score": u_score_col,
        "unified_rank": u_rank_col,
        **{f"rank_{model}": model_rank_cols[model] for model in MODELS},
    })
    save_csv(random_rankings, "随机权重完整排名.csv.gz", compression="gzip")
    random_weight_frame = pd.DataFrame(random_weights, columns=baseline_indicators)
    random_weight_frame.insert(0, "draw", np.arange(N_RANDOM))
    random_weight_frame["seed"] = SEED
    random_weight_frame["dirichlet_concentration"] = DIRICHLET_CONCENTRATION
    save_csv(random_weight_frame, "随机权重抽样留痕.csv.gz", compression="gzip")

    random_group = random_rankings.groupby("product_id")["unified_rank"]
    random_summary = random_group.agg(
        random_rank_mean="mean", random_rank_min="min",
        random_rank_q05=lambda x: x.quantile(0.05), random_rank_median="median",
        random_rank_q95=lambda x: x.quantile(0.95), random_rank_max="max",
    ).reset_index()
    random_summary["top15_probability"] = random_rankings.assign(top15=random_rankings["unified_rank"] <= 15).groupby("product_id")["top15"].mean().values
    random_summary["top5_probability"] = random_rankings.assign(top5=random_rankings["unified_rank"] <= 5).groupby("product_id")["top5"].mean().values
    random_summary["random_rank_interval_90"] = random_summary["random_rank_q95"] - random_summary["random_rank_q05"]
    for model in MODELS:
        probabilities = random_model_top15_counts[model] / N_RANDOM
        mapping = dict(zip(product_ids, probabilities))
        random_summary[f"top15_probability_{model}"] = random_summary["product_id"].map(mapping)
    random_summary = baseline[["product_id", "model_code", "robot_type", "unified_rank"]].merge(random_summary, on="product_id")
    save_csv(random_summary.sort_values("unified_rank"), "随机权重排名区间与前15概率.csv")

    category = baseline.copy()
    category["type_rank"] = category.groupby("robot_type")["unified_score"].transform(lambda x: ordered_ranks(x.to_numpy()))
    category["type_shortlist_top3"] = category["type_rank"] <= 3
    save_csv(category.sort_values(["robot_type", "type_rank"]), "机型分类完整排名与短名单.csv")

    cluster_features = indicator_frame[BASE_INDICATORS].to_numpy(dtype=float)
    scaled_features = StandardScaler().fit_transform(cluster_features)
    kmeans = KMeans(n_clusters=3, n_init=50, random_state=SEED)
    cluster_labels = kmeans.fit_predict(scaled_features)
    cluster_frame = products[["产品编号", "产品型号", "机型类别", "单价(万元/台)"]].copy()
    cluster_frame["profile_cluster"] = cluster_labels
    cluster_frame = cluster_frame.merge(baseline[["product_id", "unified_score", "unified_rank"]], left_on="产品编号", right_on="product_id")
    cluster_frame["cluster_rank"] = cluster_frame.groupby("profile_cluster")["unified_score"].transform(lambda x: ordered_ranks(x.to_numpy()))
    cluster_frame["cluster_shortlist_top2"] = cluster_frame["cluster_rank"] <= 2
    descriptive_names = {}
    remaining_labels = []
    for label, group in cluster_frame.groupby("profile_cluster"):
        if group["机型类别"].eq("履带特种").mean() >= 0.5:
            descriptive_names[label] = "特种专用画像簇"
        elif group["单价(万元/台)"].mean() >= products["单价(万元/台)"].median():
            descriptive_names[label] = "高配置高价格画像簇"
        else:
            remaining_labels.append(label)
    remaining_labels.sort(key=lambda label: cluster_frame.loc[cluster_frame["profile_cluster"] == label, "unified_score"].mean(), reverse=True)
    remaining_names = ["性价比主力画像簇", "基础经济画像簇", "其他画像簇"]
    for label, name in zip(remaining_labels, remaining_names):
        descriptive_names[label] = name
    cluster_frame["cluster_description"] = cluster_frame["profile_cluster"].map(descriptive_names)
    save_csv(cluster_frame.drop(columns=["product_id"]).sort_values(["profile_cluster", "cluster_rank"]), "画像聚类与簇内短名单.csv")
    cluster_summary = cluster_frame.groupby(["profile_cluster", "cluster_description"]).agg(
        product_count=("产品编号", "size"), mean_price=("单价(万元/台)", "mean"),
        mean_unified_score=("unified_score", "mean"), best_unified_rank=("unified_rank", "min"),
    ).reset_index()
    save_csv(cluster_summary, "画像聚类摘要.csv")

    scenario_rows = []
    scenario_weights_rows = []
    for scenario in sites["场景类别"].drop_duplicates():
        scene_sites = sites[sites["场景类别"] == scenario].reset_index(drop=True)
        scene_matrix = matrix[matrix["场景类别"] == scenario].reset_index(drop=True)
        scene_adaptation = adaptation_aggregate(scene_matrix, scene_sites, product_ids)
        scene_indicators = build_indicator_frame(products, scene_adaptation)
        eligible = scene_adaptation["valid_site_count"].to_numpy() > 0
        eligible_ids = np.array(product_ids)[eligible].tolist()
        scene_frame = scene_indicators.loc[eligible_ids]
        active_cols = [
            col for col in baseline_indicators
            if scene_frame[col].nunique(dropna=True) > 1
            and float(np.nanmax(scene_frame[col]) - np.nanmin(scene_frame[col])) > 1e-12
        ]
        y_scene = normalize(scene_frame, BASELINE_PREPROCESSING, active_cols)
        scene_weights_dict = make_weights(y_scene, active_cols)
        scene_weights = scene_weights_dict[BASELINE_WEIGHT]
        scores, unified, ranks, unified_rank = evaluate(y_scene, scene_weights)
        w_map = dict(zip(active_cols, scene_weights))
        for indicator in baseline_indicators:
            scenario_weights_rows.append({"scenario": scenario, "indicator": indicator, "weight": float(w_map.get(indicator, 0.0))})
        rank_map = dict(zip(eligible_ids, unified_rank))
        score_map = dict(zip(eligible_ids, unified))
        model_rank_maps = {model: dict(zip(eligible_ids, ranks[model])) for model in MODELS}
        for product_id in product_ids:
            scenario_rows.append({
                "scenario": scenario, "product_id": product_id,
                "eligible_nonnegative": product_id in eligible_ids,
                "valid_scene_site_count": int(scene_adaptation.loc[product_id, "valid_site_count"]),
                "scene_threshold_pass_count": int(scene_adaptation.loc[product_id, "threshold_pass_count"]),
                "scene_conditional_mean": scene_adaptation.loc[product_id, "adapt_mean"],
                "unified_score": score_map.get(product_id, np.nan),
                "scenario_rank": rank_map.get(product_id, np.nan),
                "scenario_top5": rank_map.get(product_id, 999) <= 5,
                **{f"rank_{model}": model_rank_maps[model].get(product_id, np.nan) for model in MODELS},
            })
    scenario_results = pd.DataFrame(scenario_rows)
    save_csv(scenario_results, "七场景完整排名.csv")
    save_csv(scenario_results[scenario_results["scenario_top5"]], "七场景前5短名单.csv")
    save_csv(pd.DataFrame(scenario_weights_rows), "七场景权重留痕.csv")

    cluster_scores = pd.DataFrame(index=product_ids)
    for cluster in CLUSTER_WEIGHTS:
        indices = [i for i, key in enumerate(baseline_indicators) if INDICATOR_META[key]["cluster"] == cluster]
        local_weights = base_weights[indices]
        local_weights = local_weights / local_weights.sum()
        cluster_scores[cluster] = y_baseline[:, indices] @ local_weights
    save_csv(cluster_scores.rename_axis("product_id").reset_index(), "六维指标簇得分.csv")

    profiles = baseline[["product_id", "model_code", "robot_type", "unified_rank", "unified_score"]].copy()
    profile_rows = []
    scenario_top_count = scenario_results[scenario_results["scenario_top5"]].groupby("product_id").size().to_dict()
    for _, row in profiles.iterrows():
        product_id = row["product_id"]
        values = pd.Series(y_baseline[product_ids.index(product_id)], index=baseline_indicators)
        strengths = sorted(baseline_indicators, key=lambda key: values[key], reverse=True)[:3]
        weaknesses = sorted(baseline_indicators, key=lambda key: values[key])[:3]
        suitable = scenario_results[(scenario_results["product_id"] == product_id) & scenario_results["scenario_top5"]]["scenario"].tolist()
        if not suitable:
            suitable = scenario_results[(scenario_results["product_id"] == product_id) & scenario_results["eligible_nonnegative"]].nlargest(2, "scene_conditional_mean")["scenario"].tolist()
        profile_rows.append({
            **row.to_dict(),
            "strength_indicators": ";".join(INDICATOR_META[key]["indicator_cn"] for key in strengths),
            "weakness_indicators": ";".join(INDICATOR_META[key]["indicator_cn"] for key in weaknesses),
            "suitable_scenarios": ";".join(suitable),
            "scenario_top5_count": scenario_top_count.get(product_id, 0),
            "explosion_cert": int(indicator_frame.loc[product_id, "explosion_cert"]),
            "profile_scope": "核心" if row["unified_rank"] <= 15 else "短名单边界" if row["unified_rank"] <= 20 else "一般候选",
            "weakness_note": "相对短板不代表场景不合规；部署仍需逐站核验门槛",
        })
    product_profiles = pd.DataFrame(profile_rows)

    valid_sets = {pid: set(matrix.loc[matrix[pid] >= 0, "站点编号"]) for pid in product_ids}
    replacement_rows = []
    core_and_boundary = profiles.loc[profiles["unified_rank"] <= 20, "product_id"].tolist()
    for product_id in core_and_boundary:
        same_type = products.loc[(products["机型类别"] == products.loc[products["产品编号"] == product_id, "机型类别"].iloc[0]) & (products["产品编号"] != product_id), "产品编号"].tolist()
        origin_index = product_ids.index(product_id)
        for substitute in same_type:
            sub_index = product_ids.index(substitute)
            feature_distance = float(np.linalg.norm(y_baseline[origin_index] - y_baseline[sub_index]) / np.sqrt(len(baseline_indicators)))
            union = valid_sets[product_id] | valid_sets[substitute]
            shared_count = len(valid_sets[product_id] & valid_sets[substitute])
            jaccard = shared_count / len(union) if union else 0.0
            replacement_rows.append({
                "product_id": product_id, "substitute_id": substitute,
                "feature_distance": feature_distance, "feasible_site_jaccard": jaccard,
                "shared_valid_site_count": shared_count,
                "deployment_substitute_eligible": shared_count > 0,
                "replacement_distance": feature_distance + 0.25 * (1 - jaccard),
                "substitute_unified_rank": int(baseline.loc[baseline["product_id"] == substitute, "unified_rank"].iloc[0]),
                "price_difference_wanyuan": float(indicator_frame.loc[substitute, "price"] - indicator_frame.loc[product_id, "price"]),
            })
    replacements = pd.DataFrame(replacement_rows)
    replacements["substitute_order"] = replacements.groupby("product_id")["replacement_distance"].rank(method="first")
    replacements = replacements.sort_values(["product_id", "substitute_order"])
    save_csv(replacements, "核心与边界产品全部同机型替代距离.csv")
    viable_replacements = replacements[replacements["deployment_substitute_eligible"]].copy()
    viable_replacements["substitute_order"] = viable_replacements.groupby("product_id")["replacement_distance"].rank(method="first")
    save_csv(viable_replacements[viable_replacements["substitute_order"] <= 3], "核心与边界产品前三替代.csv")
    nearest_distance = viable_replacements.groupby("product_id")["replacement_distance"].min()
    product_profiles["nearest_same_type_replacement_distance"] = product_profiles["product_id"].map(nearest_distance)

    robust = baseline[["product_id", "model_code", "robot_type", "unified_rank", "global_top15"]].merge(
        random_summary[["product_id", "top15_probability", "random_rank_interval_90"]], on="product_id"
    ).merge(cross_stats.rename_axis("product_id").reset_index(), on="product_id").merge(
        model_differences[["product_id", "model_rank_range"]], on="product_id"
    )
    robust["recommendation_class"] = "常规备选"
    robust.loc[(robust["global_top15"]) & (robust["top15_probability"] >= 0.80) & (robust["cross_config_top15_share"] >= 0.70), "recommendation_class"] = "稳健核心"
    sensitive_mask = (robust["recommendation_class"] == "常规备选") & ((robust["model_rank_range"] >= 15) | (robust["random_rank_interval_90"] >= 15) | (robust["all_model_config_rank_range"] >= 30))
    robust.loc[sensitive_mask, "recommendation_class"] = "模型敏感"
    conditional_mask = (robust["recommendation_class"] == "常规备选") & ((robust["top15_probability"] >= 0.20) | (robust["cross_config_top15_share"] >= 0.20) | (robust["unified_rank"] <= 20))
    robust.loc[conditional_mask, "recommendation_class"] = "条件性推荐"
    product_profiles = product_profiles.merge(robust[["product_id", "recommendation_class"]], on="product_id")
    save_csv(product_profiles, "核心产品画像.csv")
    save_csv(robust.sort_values("unified_rank"), "稳健核心条件推荐与模型敏感清单.csv")

    param_rows = []
    for v_val in [0.3, 0.5, 0.7]:
        for rho_val in [0.3, 0.5, 0.7]:
            _, p_uni, _, p_rank = evaluate(y_baseline, base_weights, vikor_v=v_val, gra_rho=rho_val)
            rho_vs_base = float(pd.Series(p_rank).corr(pd.Series(baseline_unified_rank), method="spearman"))
            top15_match = len(set(np.array(product_ids)[p_rank <= 15]) & set(baseline.loc[baseline["global_top15"], "product_id"]))
            param_rows.append({
                "vikor_v": v_val, "gra_rho": rho_val,
                "spearman_vs_baseline": rho_vs_base, "top15_overlap_count": int(top15_match),
            })
    save_csv(pd.DataFrame(param_rows), "模型参数灵敏度.csv")

    top15_display = baseline.nsmallest(15, "unified_rank")[["unified_rank", "product_id", "model_code", "robot_type", "unified_score"]]
    off_diagonal_corr = model_corr.to_numpy()[~np.eye(len(MODELS), dtype=bool)]
    off_diagonal_overlap = model_overlap.to_numpy()[~np.eye(len(MODELS), dtype=bool)]
    cross_corr_vals = config_spearman.to_numpy()[~np.eye(len(config_ids), dtype=bool)]
    cross_ov_vals = config_overlap.to_numpy()[~np.eye(len(config_ids), dtype=bool)]
    robust_counts = robust["recommendation_class"].value_counts()
    stable_ids = robust.loc[robust["recommendation_class"] == "稳健核心", "product_id"].tolist()
    sensitive_ids = robust.loc[robust["recommendation_class"] == "模型敏感", "product_id"].tolist()
    conditional_ids = robust.loc[robust["recommendation_class"] == "条件性推荐", "product_id"].tolist()
    combined_cluster_weights = weight_table.groupby("cluster", sort=False)["combination"].sum().reindex(CLUSTER_WEIGHTS.keys())
    cluster_weight_text = "、".join(f"{cluster}{value:.3f}" for cluster, value in combined_cluster_weights.items())
    max_turn = int(key_weights["max_top15_turnover"].max())
    key_weight_text = "、".join(f"{row.indicator}（最多更替{row.max_top15_turnover}款）" for row in key_weights[key_weights["max_top15_turnover"] == max_turn].itertuples())
    summary_lines = [
        "# 问题二结果摘要", "",
        f"任务编号：{TASK_ID}。数据采用表头归位清洗版附件（`{DATA_PATH.relative_to(ROOT_DIR)}`），共48款产品、36个站点、1728个适配组合；已修正附件2错位表头并直接采用0—100原量纲适配分阈值（不再使用50τ换算，`adapt_threshold_coverage`与`adapt_coverage`不再退化重合）。",
        "适配矩阵中607个组合为非负分、1121个组合为-1；-1只表示不可行，未作为0分进入任何适配统计。R047、R048无非负适配站点，其条件中心统计原始表保留NA，模型矩阵改用全产品条件最小值插补并跳过对[0,1]覆盖与均衡率列的缩尾，彻底消除0可行品高估；详见`缺失适配条件统计处理.csv`。", "",
        "## 方法与口径", "",
        "- 指标体系共21项，覆盖性能、经济、适配、安全、TRL成熟度和产能六簇。完整定义、方向、单位、来源见`指标字典.csv`。", 
        "- 基准预处理为连续指标（不含[0,1]覆盖与均衡率列）5%/95%缩尾后极差正向化；对照包括原始极差、秩百分位和缩尾稳健Logistic变换。",
        "- 权重包括等权、透明规则、平移熵权（ε=0.50抑制稀疏二值项畸变）、CRITIC和组合权重（0.50透明+0.25熵权+0.25 CRITIC）。",
        "- 相对集成指数为TOPSIS、VIKOR（v=0.5）、灰色关联（ρ=0.5）和线性效用四种0—100样本内相对得分的算术平均，统一名次按指数降序；该指数不是绝对质量分或跨批次可比分数，完全同分时按产品编号稳定排序。",
        f"- 随机权重使用固定种子{SEED}、{N_RANDOM}次Dirichlet抽样，浓度参数{DIRICHLET_CONCENTRATION}，均值向量为基准组合权重。跨口径频率不是随机概率，已与随机概率分列。", "",
        "## 技术评价前15（含当前不可部署产品，仅供参数对照）", "",
        markdown_table(top15_display), "",
        "## 采购短名单", "",
        "采购短名单只保留问题三同一套硬约束下至少能部署到1个站点的产品，并按相对集成指数排序。技术前15中部署站点数为0的产品不进入采购推荐。",
        f"- 可部署产品{int(baseline['deployable'].sum())}款：{'、'.join(deployable_order['product_id'].tolist())}。",
        f"- 技术前15中当前不可部署{len(blocked)}款：{'、'.join(blocked['product_id'].tolist()) if len(blocked) else '无'}。",
        "",
        "## 稳健性结论", "",
        "- 条件性推荐有两个口径：下文款数是全库互斥分类；图3图例若写前15名内或可部署短名单内的款数，只统计该图所画的产品，二者不是同一集合。",
        f"- 基线四模型两两Spearman秩相关范围为{off_diagonal_corr.min():.4f}—{off_diagonal_corr.max():.4f}（前15重合率{off_diagonal_overlap.min():.4f}—{off_diagonal_overlap.max():.4f}）；80种跨口径配置整体Spearman最差为{cross_corr_vals.min():.4f}、前15重合率最差为{cross_ov_vals.min():.4f}。",
        f"- 基准组合权重的六簇占比为：{cluster_weight_text}。单权重0/0.5/1.5/2倍扰动中，影响最大的指标为{key_weight_text}；完整名次反转条件见`单权重扰动完整结果.csv.gz`。",
        f"- 稳健核心{robust_counts.get('稳健核心', 0)}款：{'、'.join(stable_ids) if stable_ids else '无'}。判定要求基准前15、随机前15概率≥0.80且80种跨口径前15入选比例≥0.70。",
        f"- 条件性推荐{robust_counts.get('条件性推荐', 0)}款：{'、'.join(conditional_ids) if conditional_ids else '无'}。",
        f"- 模型敏感{robust_counts.get('模型敏感', 0)}款：{'、'.join(sensitive_ids) if sensitive_ids else '无'}。分类按稳健核心→模型敏感→条件性推荐的优先级互斥标记。",
        "- 场景前5仅在对应场景存在非负适配分的产品内排序；不可行产品保留在完整表但不赋名次，避免将专用产品误判为全局低质。R047、R048即使部分综合参数较高，也因全域无非负适配而不形成实际部署推荐。", "",
        "## 文件导航", "",
        "- `基准48款统一排序.csv`、`全局前15.csv`：技术评价排序。`可部署采购短名单.csv`才是采购短名单。",
        "- `随机权重排名区间与前15概率.csv`、`随机权重完整排名.csv.gz`：概率、区间及逐次留痕。",
        "- `跨口径完整得分排名.csv.gz`、`跨配置统一排名秩相关矩阵.csv`、`跨配置前15重合率矩阵.csv`：预处理/适配/权重/模型稳健性。",
        "- `七场景完整排名.csv`、`机型分类完整排名与短名单.csv`、`画像聚类与簇内短名单.csv`：分类与场景补充结果。",
        "- `核心产品画像.csv`、`核心与边界产品前三替代.csv`、`稳健核心条件推荐与模型敏感清单.csv`：推荐解释与替换依据。",
        "- `运行验证报告.json`：48行、概率、权重、秩相关和随机种子复现校验。",
    ]
    (RESULT_DIR / "结果摘要.md").write_text("\n".join(summary_lines), encoding="utf-8")

    experiment_log = pd.DataFrame([
        {"experiment_id": "Q2-01", "module": "指标与预处理", "inputs": "附件1—3", "parameters": "4种预处理；21项指标", "seed": "确定性", "outputs": "指标字典.csv;预处理标准化长表.csv.gz", "validation": "通过"},
        {"experiment_id": "Q2-02", "module": "适配聚合", "inputs": "36×48适配矩阵与站点τ", "parameters": "可用性、非负/阈值覆盖率、均值、中位数、Q20、场景均衡", "seed": "确定性", "outputs": "适配聚合对照.csv", "validation": "-1不进入条件统计"},
        {"experiment_id": "Q2-03", "module": "权重", "inputs": "标准化指标", "parameters": "等权/透明/熵/CRITIC/0.5+0.25+0.25组合", "seed": "确定性", "outputs": "基准权重方案.csv;跨口径配置权重.csv.gz", "validation": "逐配置和为1且非负"},
        {"experiment_id": "Q2-04", "module": "多模型评价", "inputs": "统一指标与权重", "parameters": "TOPSIS/VIKOR/GRA/LinearUtility", "seed": "确定性", "outputs": "基准48款统一排序.csv", "validation": "48个唯一编号与1—48名次"},
        {"experiment_id": "Q2-05", "module": "短名单与画像", "inputs": "样本内相对集成指数与场景适配", "parameters": "全局15/机型3/画像簇2/场景5", "seed": SEED, "outputs": "全局前15.csv;七场景前5短名单.csv;核心产品画像.csv", "validation": "场景不可行不排名"},
        {"experiment_id": "Q2-06", "module": "权重不确定性", "inputs": "基准组合权重", "parameters": f"Dirichlet浓度{DIRICHLET_CONCENTRATION}；{N_RANDOM}次", "seed": SEED, "outputs": "随机权重排名区间与前15概率.csv", "validation": "概率和=15；逐次权重可复现"},
        {"experiment_id": "Q2-07", "module": "跨口径稳健性", "inputs": "4预处理×4适配×5权重×4模型", "parameters": "80种统一配置、320种模型配置", "seed": "确定性", "outputs": "跨口径完整得分排名.csv.gz", "validation": "3840产品配置行；秩相关矩阵对称"},
        {"experiment_id": "Q2-08", "module": "替代分析", "inputs": "标准化指标距离与同场景可行集合", "parameters": "同机型；距离+0.25×(1-Jaccard)", "seed": "确定性", "outputs": "核心与边界产品前三替代.csv", "validation": "无自我替代"},
    ])
    save_csv(experiment_log, "实验留痕.csv")

    validation = validate_results(
        baseline, random_rankings, random_summary, random_weights, model_corr,
        configuration_products, weights_baseline, base_weights, product_ids,
    )
    manifest = {
        "task_id": TASK_ID, "seed": SEED, "random_draws": N_RANDOM,
        "dirichlet_concentration": DIRICHLET_CONCENTRATION,
        "baseline": {"preprocessing": BASELINE_PREPROCESSING, "adaptation": BASELINE_ADAPTATION, "weights": BASELINE_WEIGHT},
        "combination_weights": {"transparent": 0.50, "entropy": 0.25, "CRITIC": 0.25},
        "model_parameters": {"VIKOR_v": VIKOR_V, "GRA_rho": GRA_RHO, "ensemble": "四模型0—100得分算术平均"},
        "raw_input_sha256": hashlib.sha256(RAW_DATA_PATH.read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        "input_file": str(DATA_PATH.relative_to(ROOT_DIR)),
        "python": platform.python_version(),
        "package_versions": {"numpy": np.__version__, "pandas": pd.__version__},
        "validation_passed": validation["all_passed"],
    }
    (RESULT_DIR / "运行参数与版本.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "success", "top15": top15_display["product_id"].tolist(), "validation": validation["all_passed"], "result_dir": str(RESULT_DIR)}, ensure_ascii=False, indent=2))


def validate_results(baseline: pd.DataFrame, random_rankings: pd.DataFrame, random_summary: pd.DataFrame,
                     random_weights: np.ndarray, model_corr: pd.DataFrame,
                     configuration_products: pd.DataFrame, weights_baseline: dict[str, np.ndarray],
                     base_weights: np.ndarray, product_ids: list[str]) -> dict:
    checks: dict[str, bool] = {}
    checks["baseline_48_unique_products"] = len(baseline) == 48 and baseline["product_id"].nunique() == 48
    checks["baseline_complete_ranks"] = set(baseline["unified_rank"]) == set(range(1, 49))
    checks["global_top15_exact"] = int(baseline["global_top15"].sum()) == 15
    checks["all_baseline_scores_finite"] = bool(np.isfinite(baseline.filter(regex="score|unified").to_numpy(dtype=float)).all())
    checks["all_weight_schemes_valid"] = all(np.isclose(w.sum(), 1.0) and (w >= 0).all() for w in weights_baseline.values())
    checks["random_draw_product_rows"] = len(random_rankings) == N_RANDOM * 48
    recomputed_probability = random_rankings.assign(top15=random_rankings["unified_rank"] <= 15).groupby("product_id")["top15"].mean()
    saved_probability = random_summary.set_index("product_id")["top15_probability"]
    checks["probability_recomputed_max_error"] = float((recomputed_probability - saved_probability).abs().max())
    checks["probability_recomputation_passed"] = bool(np.allclose(recomputed_probability, saved_probability, atol=1e-12))
    checks["probability_sum_15"] = bool(np.isclose(saved_probability.sum(), 15.0))
    checks["probability_bounds"] = bool(((saved_probability >= 0) & (saved_probability <= 1)).all())
    rng = np.random.default_rng(SEED)
    reproduced = rng.dirichlet(DIRICHLET_CONCENTRATION * base_weights, size=3)
    checks["random_seed_reproduced"] = bool(np.allclose(reproduced, random_weights[:3], atol=0, rtol=0))
    recalculated_corr = baseline.set_index("product_id")[[f"rank_{model}" for model in MODELS]].corr(method="spearman")
    recalculated_corr.columns = MODELS
    recalculated_corr.index = MODELS
    checks["spearman_recomputation_passed"] = bool(np.allclose(recalculated_corr, model_corr, atol=1e-12))
    checks["spearman_symmetric_unit_diagonal"] = bool(np.allclose(model_corr, model_corr.T) and np.allclose(np.diag(model_corr), 1.0))
    checks["cross_config_3840_rows"] = len(configuration_products) == 80 * 48
    config_rank_checks = configuration_products.groupby("config_id")["unified_rank"].apply(lambda x: set(x) == set(range(1, 49)))
    checks["cross_config_complete_ranks"] = bool(config_rank_checks.all())
    report = {"task_id": TASK_ID, "all_passed": all(value is True or (isinstance(value, (float, int)) and key != "probability_recomputed_max_error") for key, value in checks.items() if key != "probability_recomputed_max_error"), "checks": checks}
    report["all_passed"] = all(value for key, value in checks.items() if isinstance(value, (bool, np.bool_)))
    (RESULT_DIR / "运行验证报告.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not report["all_passed"]:
        raise AssertionError(f"结果验证失败: {report}")
    return report


if __name__ == "__main__":
    main()
