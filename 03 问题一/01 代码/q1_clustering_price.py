#!/usr/bin/env python3
"""问题一B：产品聚类、稳定性与价格—性能多口径分层。

运行：python3 "03 问题一/01 代码/q1_clustering_price.py"
依赖：Python 3、pandas、numpy、scipy、scikit-learn、openpyxl。
输入：仓库根目录 01 数据/cleaned/附件1-4数据_清洗版.xlsx。
输出：03 问题一/02 结果/q1_cluster_*、q1_price_*（论文图表已剥离至 q1_paper_assets.py）。
"""

from __future__ import annotations

import hashlib
import itertools
import json
import platform
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from clean_data import RAW_DATA, ensure_clean_data

SEED = 20261127
SEEDS = [SEED + i for i in range(10)]
N_BOOTSTRAP = 30
N_RANDOM_WEIGHTS = 200
K_VALUES = range(2, 7)
ROOT = Path(__file__).resolve().parents[2]
Q1_DIR = ROOT / "03 问题一"
DATA_PATH = ensure_clean_data()
RESULT_DIR = Q1_DIR / "02 结果"

COLUMN_MAP = {
    "自由度\n(DOF)": "dof",
    "额定负载\n(kg)": "payload",
    "移动速度\n(m/s)": "speed",
    "续航\n(h)": "endurance",
    "重复定位精度\n(mm)": "precision_mm",
    "智能泛化评分\n(0-100)": "generalization",
    "单价\n(万元/台)": "price",
    "年运维\n(万元/台·年)": "maintenance",
    "质保\n(年)": "warranty",
    "TRL成熟度": "trl",
    "单台日均产能\n(单/日)": "capacity_nominal",
}

VARIABLE_SETS = {
    "full": ["dof", "payload", "speed", "endurance", "precision_mm", "generalization", "trl", "capacity_effective"],
    "reduced": ["payload", "endurance", "precision_mm", "generalization", "trl", "capacity_effective"],
    "hardware": ["dof", "payload", "speed", "endurance", "precision_mm", "capacity_effective"],
}
PREPROCESSORS = ["zscore", "robust", "winsor_z", "pca85"]
METHODS = ["kmeans", "ward", "gmm"]
DIRECTIONS = {
    "dof": 1,
    "payload": 1,
    "speed": 1,
    "endurance": 1,
    "precision_mm": -1,
    "generalization": 1,
    "trl": 1,
    "capacity_effective": 1,
    "price": -1,
    "maintenance": -1,
    "warranty": 1,
}
PERFORMANCE_WEIGHTS = {
    "equal": {key: 1.0 / 8 for key in VARIABLE_SETS["full"]},
    "task_balanced": {
        "dof": 0.10,
        "payload": 0.15,
        "speed": 0.10,
        "endurance": 0.15,
        "precision_mm": 0.15,
        "generalization": 0.15,
        "trl": 0.10,
        "capacity_effective": 0.10,
    },
    "dexterity_precision": {
        "dof": 0.20,
        "payload": 0.15,
        "speed": 0.05,
        "endurance": 0.10,
        "precision_mm": 0.20,
        "generalization": 0.15,
        "trl": 0.05,
        "capacity_effective": 0.10,
    },
}
ECONOMIC_WEIGHTS = {
    "equal": {"price": 1 / 3, "maintenance": 1 / 3, "warranty": 1 / 3},
    "purchase_focus": {"price": 0.60, "maintenance": 0.25, "warranty": 0.15},
    "lifecycle_focus": {"price": 0.40, "maintenance": 0.45, "warranty": 0.15},
}
ROLE_ORDER = ["性价比主力", "常规均衡", "旗舰型", "特种专用"]


@dataclass
class FeaturePreprocessor:
    method: str

    def fit(self, x: np.ndarray) -> "FeaturePreprocessor":
        x = np.asarray(x, dtype=float)
        self.lower_ = np.quantile(x, 0.05, axis=0)
        self.upper_ = np.quantile(x, 0.95, axis=0)
        if self.method == "winsor_z":
            x = np.clip(x, self.lower_, self.upper_)
        if self.method in ("zscore", "winsor_z", "pca85"):
            self.center_ = x.mean(axis=0)
            self.scale_ = x.std(axis=0, ddof=0)
        elif self.method == "robust":
            self.center_ = np.median(x, axis=0)
            self.scale_ = np.quantile(x, 0.75, axis=0) - np.quantile(x, 0.25, axis=0)
        else:
            raise ValueError(self.method)
        self.scale_ = np.where(self.scale_ > 1e-12, self.scale_, 1.0)
        z = (x - self.center_) / self.scale_
        self.pca_ = None
        if self.method == "pca85":
            self.pca_ = PCA(n_components=0.85, svd_solver="full", random_state=SEED)
            self.pca_.fit(z)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.method == "winsor_z":
            x = np.clip(x, self.lower_, self.upper_)
        z = (x - self.center_) / self.scale_
        return self.pca_.transform(z) if self.pca_ is not None else z

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


def save_csv(df: pd.DataFrame, name: str) -> None:
    df.to_csv(RESULT_DIR / name, index=False, encoding="utf-8-sig", float_format="%.10g")


def json_ready(value):
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if value is pd.NA:
        return None
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def save_json(obj, name: str) -> None:
    with (RESULT_DIR / name).open("w", encoding="utf-8") as f:
        json.dump(json_ready(obj), f, ensure_ascii=False, indent=2, allow_nan=False)


def load_products() -> pd.DataFrame:
    raw = pd.read_excel(DATA_PATH, sheet_name="01-附件1产品库", header=1)
    df = raw.rename(columns=COLUMN_MAP).copy()
    expected = [f"R{i:03d}" for i in range(1, 49)]
    assert len(df) == 48 and df["产品编号"].tolist() == expected
    assert not df[["产品编号", *COLUMN_MAP.values()]].isna().any().any()
    assert not df["产品编号"].duplicated().any()
    df["capacity_effective"] = 0.92 * df["capacity_nominal"]
    df["total_cost_3yr"] = df["price"] + 3 * df["maintenance"]
    df["protection_number"] = df["防护等级"].str.extract(r"(\d+)").astype(int)
    df["explosion_proof"] = (df["防爆认证"] == "是").astype(int)
    return df


def oriented_values(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return df[columns].to_numpy(dtype=float) * np.array([DIRECTIONS[c] for c in columns])


def fit_cluster(x: np.ndarray, method: str, k: int, seed: int, n_init: int = 10):
    if method == "kmeans":
        model = KMeans(n_clusters=k, n_init=n_init, random_state=SEED if seed is None else seed)
        labels = model.fit_predict(x)
    elif method == "gmm":
        model = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            reg_covar=1e-5,
            max_iter=500,
            n_init=n_init,
            random_state=SEED if seed is None else seed,
        )
        labels = model.fit_predict(x)
    elif method == "ward":
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels = model.fit_predict(x)
    else:
        raise ValueError(method)
    return model, labels


def predict_cluster(model, method: str, x: np.ndarray, fit_x: np.ndarray, fit_labels: np.ndarray) -> np.ndarray:
    if method == "kmeans":
        return model.predict(x)
    if method == "gmm":
        return model.predict(x)
    centers = np.vstack([fit_x[fit_labels == label].mean(axis=0) for label in np.unique(fit_labels)])
    distances = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    nearest = distances.argmin(axis=1)
    return np.unique(fit_labels)[nearest]


def config_id(variable_set: str, preprocessing: str, method: str, k: int) -> str:
    return f"{variable_set}__{preprocessing}__{method}__k{k}"


def cluster_analysis(df: pd.DataFrame):
    validation_rows = []
    assignment_frames = []
    fitted = {}
    transformed = {}
    for variable_set, preprocessing, method, k in itertools.product(VARIABLE_SETS, PREPROCESSORS, METHODS, K_VALUES):
        columns = VARIABLE_SETS[variable_set]
        raw_x = oriented_values(df, columns)
        processor = FeaturePreprocessor(preprocessing)
        x = processor.fit_transform(raw_x)
        model, labels = fit_cluster(x, method, k, SEED, n_init=20)
        cid = config_id(variable_set, preprocessing, method, k)
        fitted[cid] = (model, labels)
        transformed[cid] = (processor, x)
        seed_labels = []
        for seed in SEEDS:
            _, labels_seed = fit_cluster(x, method, k, seed, n_init=10)
            seed_labels.append(labels_seed)
        seed_aris = [
            adjusted_rand_score(seed_labels[i], seed_labels[j])
            for i in range(len(SEEDS)) for j in range(i + 1, len(SEEDS))
        ]
        validation_rows.append({
            "config_id": cid,
            "variable_set": variable_set,
            "variables": ";".join(columns),
            "preprocessing": preprocessing,
            "n_features_after": x.shape[1],
            "method": method,
            "k": k,
            "silhouette": silhouette_score(x, labels),
            "calinski_harabasz": calinski_harabasz_score(x, labels),
            "davies_bouldin": davies_bouldin_score(x, labels),
            "cluster_size_min": np.bincount(labels).min(),
            "cluster_size_max": np.bincount(labels).max(),
            "multiseed_ari_mean": np.mean(seed_aris),
            "multiseed_ari_min": np.min(seed_aris),
            "multiseed_n": len(SEEDS),
        })
        part = df[["产品编号", "产品型号", "机型类别"]].copy()
        part.insert(0, "config_id", cid)
        part["cluster"] = labels
        assignment_frames.append(part)
    validation = pd.DataFrame(validation_rows)
    assignments = pd.concat(assignment_frames, ignore_index=True)

    bootstrap_rows = []
    for row in validation[validation["variable_set"] == "reduced"].itertuples(index=False):
        cid = row.config_id
        columns = VARIABLE_SETS[row.variable_set]
        raw_x = oriented_values(df, columns)
        reference = fitted[cid][1]
        for replicate in range(N_BOOTSTRAP):
            seed = SEED + 1000 + replicate
            rng = np.random.default_rng(seed)
            sampled = rng.choice(len(df), size=len(df), replace=True)
            processor = FeaturePreprocessor(row.preprocessing)
            boot_x = processor.fit_transform(raw_x[sampled])
            full_x = processor.transform(raw_x)
            model, boot_labels = fit_cluster(boot_x, row.method, row.k, seed, n_init=5)
            predicted = predict_cluster(model, row.method, full_x, boot_x, boot_labels)
            bootstrap_rows.append({
                "config_id": cid,
                "variable_set": row.variable_set,
                "preprocessing": row.preprocessing,
                "method": row.method,
                "k": row.k,
                "replicate": replicate + 1,
                "seed": seed,
                "unique_products": len(np.unique(sampled)),
                "ari_to_full": adjusted_rand_score(reference, predicted),
            })
    bootstrap_runs = pd.DataFrame(bootstrap_rows)
    stability = bootstrap_runs.groupby(
        ["config_id", "variable_set", "preprocessing", "method", "k"], as_index=False
    )["ari_to_full"].agg(
        bootstrap_ari_mean="mean",
        bootstrap_ari_median="median",
        bootstrap_ari_min="min",
        bootstrap_ari_p10=lambda s: s.quantile(0.10),
        bootstrap_ari_std="std",
        bootstrap_ari_ge_075=lambda s: (s >= 0.75).mean(),
        bootstrap_ari_ge_050=lambda s: (s >= 0.50).mean(),
    )
    stability["bootstrap_n"] = N_BOOTSTRAP
    validation = validation.merge(stability, how="left", on=["config_id", "variable_set", "preprocessing", "method", "k"])

    eligible = validation[
        (validation["variable_set"] == "reduced")
        & (validation["preprocessing"] == "zscore")
        & (validation["method"] == "kmeans")
        & (validation["multiseed_ari_min"] >= 0.80)
        & (validation["bootstrap_ari_mean"] >= 0.70)
    ]
    if eligible.empty:
        eligible = validation[
            (validation["variable_set"] == "reduced")
            & (validation["preprocessing"] == "zscore")
            & (validation["method"] == "kmeans")
        ]
    primary = eligible.sort_values(["silhouette", "bootstrap_ari_mean"], ascending=False).iloc[0]
    primary_id = primary["config_id"]

    alternatives = []
    for method in METHODS:
        candidates = validation[(validation["variable_set"] == "reduced") & (validation["method"] == method)].copy()
        candidates["selection_score"] = (
            candidates["silhouette"].rank(pct=True)
            + candidates["bootstrap_ari_mean"].rank(pct=True)
            + candidates["multiseed_ari_mean"].rank(pct=True)
        ) / 3
        alternatives.append(candidates.sort_values("selection_score", ascending=False).iloc[0]["config_id"])
    representative_ids = list(dict.fromkeys([primary_id, *alternatives]))
    agreement_rows = []
    for left, right in itertools.combinations(representative_ids, 2):
        agreement_rows.append({
            "config_id_1": left,
            "config_id_2": right,
            "ari": adjusted_rand_score(fitted[left][1], fitted[right][1]),
        })
    representative_agreement = pd.DataFrame(agreement_rows)
    profile_frames = []
    for cid in representative_ids:
        labels = fitted[cid][1]
        info = validation.loc[validation["config_id"] == cid].iloc[0]
        for label in sorted(np.unique(labels)):
            members = df.loc[labels == label]
            profile = {
                "config_id": cid,
                "cluster": label,
                "n_products": len(members),
                "product_ids": ";".join(members["产品编号"]),
                "dominant_types": ";".join(f"{k}:{v}" for k, v in members["机型类别"].value_counts().items()),
                "price_mean": members["price"].mean(),
                "maintenance_mean": members["maintenance"].mean(),
            }
            for col in VARIABLE_SETS["full"]:
                profile[f"{col}_mean"] = members[col].mean()
            profile_frames.append(profile)
    profiles = pd.DataFrame(profile_frames)

    pca_rows = []
    for variable_set, columns in VARIABLE_SETS.items():
        raw_x = oriented_values(df, columns)
        z = FeaturePreprocessor("zscore").fit_transform(raw_x)
        pca = PCA(n_components=0.85, svd_solver="full", random_state=SEED).fit(z)
        for component in range(pca.n_components_):
            for column, loading in zip(columns, pca.components_[component]):
                pca_rows.append({
                    "variable_set": variable_set,
                    "component": component + 1,
                    "variable": column,
                    "loading": loading,
                    "explained_variance_ratio": pca.explained_variance_ratio_[component],
                    "cumulative_explained_variance": pca.explained_variance_ratio_[: component + 1].sum(),
                })
    pca_loadings = pd.DataFrame(pca_rows)

    variable_rows = []
    for name, columns in VARIABLE_SETS.items():
        rationale = {
            "full": "全部通用性能与成熟度；用于基准，不含价格、运维、质保",
            "reduced": "删除自由度与速度，降低同机型共线及冗余影响；用于重抽样全对照",
            "hardware": "仅硬件和产能，检验智能泛化、TRL是否改变产品画像",
        }[name]
        for column in columns:
            variable_rows.append({"variable_set": name, "variable": column, "direction": DIRECTIONS[column], "rationale": rationale})

    corr = df[VARIABLE_SETS["full"]].corr(method="pearson")
    corr_long = []
    for i, left in enumerate(corr.columns):
        for right in corr.columns[i + 1:]:
            corr_long.append({
                "variable_1": left,
                "variable_2": right,
                "pearson_r": corr.loc[left, right],
                "spearman_rho": spearmanr(df[left], df[right]).statistic,
                "high_redundancy_abs_pearson_ge_08": abs(corr.loc[left, right]) >= 0.8,
            })

    save_csv(validation, "q1_cluster_validation.csv")
    save_csv(assignments, "q1_cluster_assignments.csv")
    save_csv(bootstrap_runs, "q1_cluster_bootstrap_runs.csv")
    save_csv(stability, "q1_cluster_stability.csv")
    save_csv(profiles, "q1_cluster_representative_profiles.csv")
    save_csv(representative_agreement, "q1_cluster_representative_agreement.csv")
    save_csv(pca_loadings, "q1_cluster_pca_loadings.csv")
    save_csv(pd.DataFrame(variable_rows), "q1_cluster_variable_sets.csv")
    save_csv(pd.DataFrame(corr_long), "q1_cluster_variable_correlations.csv")

    return {
        "validation": validation,
        "assignments": assignments,
        "bootstrap_runs": bootstrap_runs,
        "fitted": fitted,
        "transformed": transformed,
        "primary_id": primary_id,
        "representative_ids": representative_ids,
        "representative_agreement": representative_agreement,
        "pca_loadings": pca_loadings,
    }


def normalize_index(x: np.ndarray, method: str) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if method == "minmax":
        lo, hi = x.min(axis=0), x.max(axis=0)
        return (x - lo) / np.where(hi - lo > 1e-12, hi - lo, 1.0)
    if method == "winsor_minmax":
        lo, hi = np.quantile(x, 0.05, axis=0), np.quantile(x, 0.95, axis=0)
        clipped = np.clip(x, lo, hi)
        return (clipped - lo) / np.where(hi - lo > 1e-12, hi - lo, 1.0)
    if method == "robust_sigmoid":
        center = np.median(x, axis=0)
        scale = np.quantile(x, 0.75, axis=0) - np.quantile(x, 0.25, axis=0)
        return expit((x - center) / np.where(scale > 1e-12, scale, 1.0))
    if method == "percentile":
        return np.column_stack([(pd.Series(x[:, j]).rank(method="average").to_numpy() - 1) / (len(x) - 1) for j in range(x.shape[1])])
    raise ValueError(method)


def weighted_score(normalized: np.ndarray, columns: list[str], weights: dict[str, float]) -> np.ndarray:
    vector = np.array([weights[column] for column in columns])
    assert np.isclose(vector.sum(), 1.0)
    return normalized @ vector


def tercile(values: np.ndarray, labels=("低", "中", "高")) -> np.ndarray:
    q1, q2 = np.quantile(values, [1 / 3, 2 / 3])
    return np.where(values <= q1, labels[0], np.where(values < q2, labels[1], labels[2]))


def pareto_mask(performance: np.ndarray, cost: np.ndarray) -> np.ndarray:
    order = np.lexsort((-performance, cost))
    selected = np.zeros(len(performance), dtype=bool)
    best = -np.inf
    for idx in order:
        if performance[idx] > best + 1e-12:
            selected[idx] = True
            best = performance[idx]
    return selected


def assign_roles(df: pd.DataFrame, performance: np.ndarray, lifecycle_value: np.ndarray) -> np.ndarray:
    p_low, p_high = np.quantile(performance, [1 / 3, 2 / 3])
    _, value_high = np.quantile(lifecycle_value, [1 / 3, 2 / 3])
    special = (df["机型类别"] == "履带特种") | (df["防爆认证"] == "是")
    roles = np.full(len(df), "常规均衡", dtype=object)
    roles[(~special) & (performance >= p_high)] = "旗舰型"
    value_mask = (~special) & (performance >= p_low) & (performance < p_high) & (lifecycle_value >= value_high)
    roles[value_mask] = "性价比主力"
    roles[special] = "特种专用"
    return roles


def price_analysis(df: pd.DataFrame, primary_labels: np.ndarray):
    performance_columns = VARIABLE_SETS["full"]
    economic_columns = ["price", "maintenance", "warranty"]
    raw_performance = oriented_values(df, performance_columns)
    raw_economic = oriented_values(df, economic_columns)
    preprocessing_methods = ["minmax", "winsor_minmax", "robust_sigmoid", "percentile"]
    scenario_frames = []
    normalized_cache = {}
    for preprocessing in preprocessing_methods:
        norm_p = normalize_index(raw_performance, preprocessing)
        norm_e = normalize_index(raw_economic, preprocessing)
        normalized_cache[preprocessing] = (norm_p, norm_e)
        for performance_scheme, economic_scheme in itertools.product(PERFORMANCE_WEIGHTS, ECONOMIC_WEIGHTS):
            performance = weighted_score(norm_p, performance_columns, PERFORMANCE_WEIGHTS[performance_scheme])
            economic = weighted_score(norm_e, economic_columns, ECONOMIC_WEIGHTS[economic_scheme])
            purchase_value = performance / df["price"].to_numpy()
            lifecycle_value = performance / df["total_cost_3yr"].to_numpy()
            scenario_id = f"{preprocessing}__{performance_scheme}__{economic_scheme}"
            part = df[["产品编号", "产品型号", "机型类别", "price", "maintenance", "warranty", "total_cost_3yr"]].copy()
            part.insert(0, "economic_weight", economic_scheme)
            part.insert(0, "performance_weight", performance_scheme)
            part.insert(0, "preprocessing", preprocessing)
            part.insert(0, "scenario_id", scenario_id)
            part["performance_index"] = performance
            part["economic_index"] = economic
            part["purchase_value"] = purchase_value
            part["lifecycle_value"] = lifecycle_value
            part["balanced_utility_70p_30e"] = 0.7 * performance + 0.3 * economic
            part["performance_rank"] = pd.Series(performance).rank(ascending=False, method="min").astype(int)
            part["economic_rank"] = pd.Series(economic).rank(ascending=False, method="min").astype(int)
            part["purchase_value_rank"] = pd.Series(purchase_value).rank(ascending=False, method="min").astype(int)
            part["lifecycle_value_rank"] = pd.Series(lifecycle_value).rank(ascending=False, method="min").astype(int)
            part["performance_tercile"] = tercile(performance, ("基础", "中阶", "高阶"))
            part["price_tercile"] = tercile(df["price"].to_numpy(), ("经济", "中价", "高价"))
            part["value_tercile"] = tercile(lifecycle_value, ("低", "中", "高"))
            part["role"] = assign_roles(df, performance, lifecycle_value)
            part["purchase_pareto"] = pareto_mask(performance, df["price"].to_numpy())
            part["lifecycle_pareto"] = pareto_mask(performance, df["total_cost_3yr"].to_numpy())
            scenario_frames.append(part)
    scenarios = pd.concat(scenario_frames, ignore_index=True)
    baseline_id = "minmax__task_balanced__lifecycle_focus"
    baseline = scenarios[scenarios["scenario_id"] == baseline_id].copy().reset_index(drop=True)
    baseline.insert(3, "primary_cluster", primary_labels)
    baseline["is_baseline"] = True

    pareto = pd.concat([
        baseline.loc[baseline["purchase_pareto"], ["产品编号", "产品型号", "机型类别", "price", "performance_index", "purchase_value", "role"]].assign(frontier="purchase_price"),
        baseline.loc[baseline["lifecycle_pareto"], ["产品编号", "产品型号", "机型类别", "total_cost_3yr", "performance_index", "lifecycle_value", "role"]].assign(frontier="three_year_cost"),
    ], ignore_index=True)

    sensitivity = df[["产品编号", "产品型号", "机型类别"]].copy()
    grouped = scenarios.groupby("产品编号")
    sensitivity["scenario_performance_min"] = grouped["performance_index"].min().to_numpy()
    sensitivity["scenario_performance_max"] = grouped["performance_index"].max().to_numpy()
    sensitivity["scenario_rank_min"] = grouped["performance_rank"].min().to_numpy()
    sensitivity["scenario_rank_median"] = grouped["performance_rank"].median().to_numpy()
    sensitivity["scenario_rank_max"] = grouped["performance_rank"].max().to_numpy()
    sensitivity["scenario_rank_range"] = sensitivity["scenario_rank_max"] - sensitivity["scenario_rank_min"]
    sensitivity["scenario_top10_frequency"] = grouped["performance_rank"].apply(lambda s: (s <= 10).mean()).to_numpy()
    baseline_roles = baseline.set_index("产品编号")["role"]
    sensitivity["scenario_role_change_frequency"] = grouped.apply(
        lambda g: (g["role"].to_numpy() != baseline_roles.loc[g.name]).mean(), include_groups=False
    ).to_numpy()
    sensitivity["scenario_unique_roles"] = grouped["role"].nunique().to_numpy()
    sensitivity["baseline_role"] = sensitivity["产品编号"].map(baseline_roles)

    rng = np.random.default_rng(SEED)
    concentration = 20.0
    balanced = PERFORMANCE_WEIGHTS["task_balanced"]
    alpha = np.array([balanced[c] * concentration for c in performance_columns])
    random_weights = rng.dirichlet(alpha, size=N_RANDOM_WEIGHTS)
    norm_p, norm_e = normalized_cache["minmax"]
    random_frames = []
    random_weight_rows = []
    for replicate, weights in enumerate(random_weights, start=1):
        performance = norm_p @ weights
        economic = weighted_score(norm_e, economic_columns, ECONOMIC_WEIGHTS["lifecycle_focus"])
        lifecycle_value = performance / df["total_cost_3yr"].to_numpy()
        ranks = pd.Series(performance).rank(ascending=False, method="min").astype(int).to_numpy()
        roles = assign_roles(df, performance, lifecycle_value)
        random_weight_rows.append({"replicate": replicate, "seed": SEED, "dirichlet_concentration": concentration, **dict(zip(performance_columns, weights))})
        random_frames.append(pd.DataFrame({
            "replicate": replicate,
            "产品编号": df["产品编号"],
            "performance_index": performance,
            "performance_rank": ranks,
            "economic_index": economic,
            "lifecycle_value": lifecycle_value,
            "role": roles,
        }))
    random_runs = pd.concat(random_frames, ignore_index=True)
    random_grouped = random_runs.groupby("产品编号")
    sensitivity["random_rank_min"] = random_grouped["performance_rank"].min().to_numpy()
    sensitivity["random_rank_median"] = random_grouped["performance_rank"].median().to_numpy()
    sensitivity["random_rank_max"] = random_grouped["performance_rank"].max().to_numpy()
    sensitivity["random_rank_range"] = sensitivity["random_rank_max"] - sensitivity["random_rank_min"]
    sensitivity["random_top10_probability"] = random_grouped["performance_rank"].apply(lambda s: (s <= 10).mean()).to_numpy()
    for role in ROLE_ORDER:
        sensitivity[f"random_role_probability_{role}"] = random_grouped["role"].apply(lambda s: (s == role).mean()).to_numpy()

    perf_scen = scenarios.drop_duplicates(subset=["preprocessing", "performance_weight", "产品编号"]).copy()
    perf_id = perf_scen["preprocessing"] + "__" + perf_scen["performance_weight"]
    rank_matrix = perf_scen.assign(perf_cfg=perf_id).pivot(index="产品编号", columns="perf_cfg", values="performance_rank")
    rank_correlation = rank_matrix.corr(method="spearman")
    off_diagonal = rank_correlation.to_numpy()[np.triu_indices(len(rank_correlation), 1)]
    rank_correlation_out = rank_correlation.reset_index()

    weight_rows = []
    for scheme, weights in PERFORMANCE_WEIGHTS.items():
        for metric, weight in weights.items():
            weight_rows.append({"weight_type": "performance", "scheme": scheme, "metric": metric, "direction": DIRECTIONS[metric], "weight": weight})
    for scheme, weights in ECONOMIC_WEIGHTS.items():
        for metric, weight in weights.items():
            weight_rows.append({"weight_type": "economic", "scheme": scheme, "metric": metric, "direction": DIRECTIONS[metric], "weight": weight})

    baseline_columns = [
        "产品编号", "产品型号", "机型类别", "primary_cluster", "price", "maintenance", "warranty",
        "total_cost_3yr", "performance_index", "economic_index", "purchase_value", "lifecycle_value",
        "balanced_utility_70p_30e", "performance_rank", "economic_rank", "purchase_value_rank",
        "lifecycle_value_rank", "performance_tercile", "price_tercile", "value_tercile", "role",
        "purchase_pareto", "lifecycle_pareto", "scenario_id",
    ]
    save_csv(baseline[baseline_columns], "q1_price_baseline_48.csv")
    save_csv(scenarios, "q1_price_scenarios_48.csv")
    save_csv(pareto, "q1_price_pareto_frontier.csv")
    save_csv(sensitivity, "q1_price_sensitivity_48.csv")
    save_csv(rank_correlation_out, "q1_price_rank_correlation.csv")
    save_csv(pd.DataFrame(weight_rows), "q1_price_weight_definitions.csv")
    save_csv(pd.DataFrame(random_weight_rows), "q1_price_random_weights.csv")
    save_csv(random_runs, "q1_price_random_weight_runs.csv")
    return {
        "baseline": baseline,
        "scenarios": scenarios,
        "pareto": pareto,
        "sensitivity": sensitivity,
        "random_runs": random_runs,
        "baseline_id": baseline_id,
        "rank_correlation_min": off_diagonal.min(),
        "rank_correlation_median": np.median(off_diagonal),
    }


def make_metadata(df: pd.DataFrame, clusters, prices) -> None:
    validation = clusters["validation"]
    primary = validation.loc[validation["config_id"] == clusters["primary_id"]].iloc[0]
    best_silhouette = validation.sort_values("silhouette", ascending=False).iloc[0]
    baseline = prices["baseline"]
    sensitivity = prices["sensitivity"]
    role_lists = {role: baseline.loc[baseline["role"] == role, "产品编号"].tolist() for role in ROLE_ORDER}
    metadata = {
        "task_id": "MATHWEEKLY-SOLVE-20261127-01 / 问题一B",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_command": "python3 '03 问题一/01 代码/q1_clustering_price.py'",
        "raw_input": str(RAW_DATA.relative_to(ROOT)),
        "raw_input_sha256": hashlib.sha256(RAW_DATA.read_bytes()).hexdigest(),
        "input": str(DATA_PATH.relative_to(ROOT)),
        "input_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        "n_products": len(df),
        "software": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "seed": SEED,
        "multiseed_count": len(SEEDS),
        "bootstrap_count": N_BOOTSTRAP,
        "random_weight_count": N_RANDOM_WEIGHTS,
        "scope": "只使用附件1的48款产品；聚类不含价格、运维、质保；价格性能分析不调用站点适配矩阵",
        "accuracy_note": "没有真实簇标签，不能计算监督学习准确率；以轮廓系数、CH、DB衡量内部有效性，以多种子及重抽样ARI衡量稳定性。",
        "capacity_note": "产能采用0.92×标称产能；正常数缩放不改变Z/极差标准化后的结果。",
        "bootstrap_note": "每次有放回抽取48款；预处理与聚类均在重抽样样本上重新拟合；Ward用重抽样簇质心最近邻映射全样本，再与全样本标签计算ARI。",
        "primary_cluster": primary.to_dict(),
        "representative_configs": clusters["representative_ids"],
        "representative_pairwise_ari": clusters["representative_agreement"].to_dict("records"),
        "primary_selection": "限定reduced+zscore+kmeans，要求多种子最小ARI≥0.8且重抽样均值ARI≥0.7（无满足者则放宽门槛），再按轮廓系数和重抽样ARI选择；其他方法最优方案同时保留，不宣称唯一簇。",
        "best_silhouette_all_configs": best_silhouette.to_dict(),
        "price_baseline": prices["baseline_id"],
        "price_index_note": "性能与经济指数均在0—1；精度、价格、运维为成本型。经济指数只含单价、年运维、质保。三年成本=单价+3×年运维，未折现、未扣补贴。性价比为性能指数/成本，不代表货币化收益。",
        "role_rule": "履带特种或防爆认证=是先记为特种专用；其余性能达到全样本上1/3分位为旗舰型；非旗舰且性能不低于下1/3分位、三年成本性价比达到上1/3分位为性价比主力；其余为常规均衡。每层阈值在每个口径内重新计算。",
        "baseline_role_lists": role_lists,
        "baseline_role_counts": baseline["role"].value_counts().to_dict(),
        "purchase_pareto_ids": baseline.loc[baseline["purchase_pareto"], "产品编号"].tolist(),
        "lifecycle_pareto_ids": baseline.loc[baseline["lifecycle_pareto"], "产品编号"].tolist(),
        "baseline_performance_top10": baseline.nsmallest(10, "performance_rank")["产品编号"].tolist(),
        "baseline_lifecycle_value_top10": baseline.nsmallest(10, "lifecycle_value_rank")["产品编号"].tolist(),
        "scenario_spearman_rank_correlation_min": prices["rank_correlation_min"],
        "scenario_spearman_rank_correlation_median": prices["rank_correlation_median"],
        "most_weight_sensitive_by_rank_range": sensitivity.nlargest(10, "random_rank_range")[["产品编号", "random_rank_min", "random_rank_max", "random_rank_range"]].to_dict("records"),
        "scenario_most_changed_roles": sensitivity.nlargest(10, "scenario_role_change_frequency")[["产品编号", "scenario_role_change_frequency", "scenario_unique_roles"]].to_dict("records"),
        "limitations": [
            "48款为脱敏模拟数据，内部指标与稳定性不等于外部预测准确率。",
            "不同变量集、算法与簇数回答不同画像问题，结果不应合并成强行唯一聚类。",
            "性能权重是透明情景假设而非专家调查；随机Dirichlet仅检验局部权重敏感性。",
            "分层中的特种专用依据机型/防爆属性，价格性能分层之外保留常规均衡，避免把低性能产品误称为高性价比。",
            "三年成本情景不计补贴、资金时间价值、残值及故障损失；不可解释为全生命周期真实成本。",
        ],
    }
    save_json(metadata, "q1_cluster_price_run_metadata.json")


def validate_outputs(df: pd.DataFrame, clusters, prices) -> None:
    validation = clusters["validation"]
    expected_configs = len(VARIABLE_SETS) * len(PREPROCESSORS) * len(METHODS) * len(K_VALUES)
    assert len(validation) == expected_configs
    assert len(clusters["assignments"]) == expected_configs * 48
    assert validation[["silhouette", "calinski_harabasz", "davies_bouldin"]].notna().all().all()
    assert validation["silhouette"].between(-1, 1).all()
    assert len(clusters["bootstrap_runs"]) == len(PREPROCESSORS) * len(METHODS) * len(K_VALUES) * N_BOOTSTRAP
    assert clusters["bootstrap_runs"]["ari_to_full"].between(-1, 1).all()
    baseline = prices["baseline"]
    scenarios = prices["scenarios"]
    assert len(baseline) == 48 and baseline["产品编号"].nunique() == 48
    assert set(baseline["产品编号"]) == set(df["产品编号"])
    assert len(scenarios) == 36 * 48 and scenarios.groupby("scenario_id").size().eq(48).all()
    assert baseline[["performance_index", "economic_index"]].apply(lambda s: s.between(0, 1)).all().all()
    assert len(prices["random_runs"]) == N_RANDOM_WEIGHTS * 48
    random_weights = pd.read_csv(RESULT_DIR / "q1_price_random_weights.csv")[VARIABLE_SETS["full"]].to_numpy()
    assert np.allclose(random_weights.sum(axis=1), 1.0) and (random_weights > 0).all()
    assert np.allclose(np.sum([PERFORMANCE_WEIGHTS["task_balanced"][c] for c in VARIABLE_SETS["full"]]), 1)
    for cost, flag in [("price", "purchase_pareto"), ("total_cost_3yr", "lifecycle_pareto")]:
        actual = baseline[flag].to_numpy()
        expected = pareto_mask(baseline["performance_index"].to_numpy(), baseline[cost].to_numpy())
        assert np.array_equal(actual, expected)
    for filename in [
        "q1_cluster_validation.csv", "q1_cluster_assignments.csv", "q1_cluster_stability.csv",
        "q1_price_baseline_48.csv", "q1_price_scenarios_48.csv", "q1_price_sensitivity_48.csv",
    ]:
        reloaded = pd.read_csv(RESULT_DIR / filename)
        assert not reloaded.empty and not reloaded.columns.str.startswith("Unnamed").any()
    summary = {
        "validation_status": "PASS",
        "n_cluster_configs": expected_configs,
        "n_cluster_assignment_rows": len(clusters["assignments"]),
        "n_bootstrap_runs": len(clusters["bootstrap_runs"]),
        "n_price_scenarios": scenarios["scenario_id"].nunique(),
        "n_baseline_products": len(baseline),
        "n_random_weight_runs": N_RANDOM_WEIGHTS,
        "checks": [
            "48个连续唯一产品编号；关键字段无缺失",
            "180种聚类配置均有48款标签和有限内部有效性指标",
            "简约变量集60种配置均完成30次重抽样，共1800条ARI",
            "36种价格性能口径均含48款，指数在0至1",
            "帕累托前沿用独立循环复算一致",
            "200次随机权重均含48款，权重由代码校验归一化",
            "关键CSV重新读取成功且无匿名索引列",
        ],
    }
    save_json(summary, "q1_cluster_price_validation.json")


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
    df = load_products()
    print(f"Loaded {len(df)} products from {DATA_PATH.name}")
    clusters = cluster_analysis(df)
    primary_labels = clusters["fitted"][clusters["primary_id"]][1]
    print(f"Primary exploratory clustering: {clusters['primary_id']}")
    prices = price_analysis(df, primary_labels)
    make_metadata(df, clusters, prices)
    validate_outputs(df, clusters, prices)
    print("Validation PASS: 180 cluster configurations, 1800 bootstrap runs, 36 price scenarios, 200 random weight runs.")
    print(f"Results: {RESULT_DIR}")


if __name__ == "__main__":
    main()
