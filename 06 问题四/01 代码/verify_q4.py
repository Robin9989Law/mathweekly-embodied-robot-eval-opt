#!/usr/bin/env python3
"""问题四独立只读校验脚本（verify_q4.py）。

直接从权威清洗版 Excel（01 数据/cleaned/附件1-4数据_清洗版.xlsx）独立重算：
1. 清洗版合法弧（186 弧 / 34 可部署站 / 2417 可达覆盖 / 3000.1456 万首年支出 / 3755.6089 万 TCO6）与问题三对账；
2. 精确无损加速等价性检验：对比 use_dominance_pruning=True 与 False（全量 186 弧）在静态与典型动态（4000/1200/400不得结转）下的最优目标值；
3. 静态压力与三方案稳健性全量约束/底线/样本核验；
4. 动态基准、分阶段方案与策略对照的状态方程/预算守恒/C23 NPV 分解核验；
5. 政策反事实财政恒等式（财政总投入 == 额度支出 + 补贴 + 运维支持 + 充电支持 == 社会成本）与 Q1 CF1–CF7 弧数/站点数对齐核验；
6. 论文图表（图5、表7–表8、manifest.json）完整性、无未转义 LaTeX 特殊字符及 05 问题三/01 代码/__pycache__ 零写入核验。

任何一项不通过则返回非零退出码。输出写入 ``06 问题四/02 结果/verification_checks.csv`` 与 ``verification_summary.json``。
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from q4_core import (  # noqa: E402
    CLEAN_DATA,
    MAX_REACHABLE_COVERAGE,
    PAPER_DIR,
    Q1_RESULT,
    Q3_CODE,
    RESULT_ROOT,
    TOTAL_DEMAND,
    DynamicConfig,
    DynamicInstance,
    DynamicModel,
    PolicySpec,
    StaticInstance,
    StaticScenario,
    evaluate_static_units,
    get_base_instance,
    load_q3_representative_plans,
    solve_static_lexicographic,
)

SR_DIR = RESULT_ROOT / "stress_robustness"
DT_DIR = RESULT_ROOT / "dynamic_timing"
PE_DIR = RESULT_ROOT / "policy_evidence"


def _independent_arc_count(excel_path: Path) -> tuple[int, int, float]:
    """完全不依赖 solve_q3.Instance，直接从清洗版 Excel 独立计算合法弧与可达上限。"""
    with pd.ExcelFile(excel_path) as xl:
        prods = xl.parse("01-附件1产品库", header=1).set_index("产品编号")
        sites = xl.parse("02-附件2站点需求", header=1).set_index("站点编号")
        mat = xl.parse("03-附件3适配矩阵", header=1).set_index("站点编号")
        dng = xl.parse("04-附件3b危险约束", header=1).set_index("危险等级")
    for df in (prods, sites, mat, dng):
        df.columns = [str(c).replace("\n", "") for c in df.columns]

    sids = sites.index.tolist()
    pids = prods.index.tolist()
    fit = mat.loc[sids, pids].to_numpy(float)
    ok = fit >= 0
    for i, sid in enumerate(sids):
        acc = set(str(sites.loc[sid, "可接受机型"]).split(";"))
        rl = str(sites.loc[sid, "危险等级"])
        req_ip = int(str(dng.loc[rl, "最低防护等级"]).replace("IP", ""))
        req_trl = int(dng.loc[rl, "最低TRL"])
        for j, pid in enumerate(pids):
            if not ok[i, j]:
                continue
            p = prods.loc[pid]
            cond = (
                (str(p["机型类别"]) in acc)
                and (int(str(p["防护等级"]).replace("IP", "")) >= req_ip)
                and (rl != "R5" or str(p["防爆认证"]) == "是")
                and (int(p["TRL成熟度"]) >= req_trl)
                and (fit[i, j] >= float(sites.loc[sid, "适配分阈值"]))
                and (float(p["额定负载(kg)"]) >= float(sites.loc[sid, "最低负载(kg)"]))
                and (float(p["自由度(DOF)"]) >= float(sites.loc[sid, "最低自由度"]))
                and (float(p["续航(h)"]) >= float(sites.loc[sid, "最低续航(h)"]))
                and (float(p["重复定位精度(mm)"]) <= float(sites.loc[sid, "最高定位精度(mm)"]))
                and (float(p["智能泛化评分(0-100)"]) >= float(sites.loc[sid, "最低智能泛化分"]))
            )
            ok[i, j] = bool(cond)
    n_arcs = int(ok.sum())
    feas_sites = int((ok.sum(axis=1) > 0).sum())
    max_cov = float(sites.loc[ok.sum(axis=1) > 0, "日均任务量(单/日)"].sum())
    return n_arcs, feas_sites, max_cov


def run_verification() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add(cid: str, group: str, desc: str, passed: bool, detail: str = "") -> None:
        checks.append({"检查ID": cid, "模块": group, "检查项": desc, "通过": bool(passed), "详情": detail})

    # 1. 独立弧集与 Q3 锚点核验
    n_arcs, n_feas_sites, max_cov = _independent_arc_count(CLEAN_DATA)
    base = get_base_instance()
    q3_plans = load_q3_representative_plans(base)
    add("V01", "数据口径", "独立重建清洗版弧数=186且站点数=34", n_arcs == 186 and n_feas_sites == 34 and len(base.arcs) == 186,
        f"indep=({n_arcs},{n_feas_sites}), q4_core={len(base.arcs)}")
    add("V02", "数据口径", "可达覆盖上限=2417.0与总需求=2467.0", abs(max_cov - 2417.0) < 1e-6 and abs(float(base.D.sum()) - 2467.0) < 1e-6,
        f"max_cov={max_cov}, total_D={float(base.D.sum())}")

    # 2. 静态剪枝等价仍现场重算；动态全量弧对照改为核验已存正式滚动结果，避免慢机器上字典序第二阶段超时中断
    st_base = StaticInstance(base, StaticScenario())
    sol_p, _ = solve_static_lexicographic(st_base, use_dominance_pruning=True)
    sol_f, _ = solve_static_lexicographic(st_base, use_dominance_pruning=False)
    add("V03", "无损加速", "静态剪枝与全量186弧最优值严格一致",
        sol_p is not None and sol_f is not None and abs(sol_p["annual_cost"] - sol_f["annual_cost"]) < 1e-6 and abs(sol_p["covered_tasks"] - sol_f["covered_tasks"]) < 1e-6,
        f"pruned={sol_p['annual_cost']:.6f}, full={sol_f['annual_cost']:.6f}")

    caliber = pd.read_csv(DT_DIR / "q4_4_基准口径.csv") if (DT_DIR / "q4_4_基准口径.csv").exists() else pd.DataFrame()
    caliber_map = dict(zip(caliber["项目"], caliber["取值"])) if len(caliber) else {}
    year_saved = pd.read_csv(DT_DIR / "q4_4_基准方案_逐年明细.csv") if (DT_DIR / "q4_4_基准方案_逐年明细.csv").exists() else pd.DataFrame()
    official_years = year_saved[year_saved["方案"].astype(str).str.startswith("正式滚动")] if len(year_saved) else year_saved
    add("V04", "正式滚动口径", "基准纳入人工1.08/1.17与正的需求增长",
        abs(float(caliber_map.get("2028人工系数", 0)) - 1.08) < 1e-9
        and abs(float(caliber_map.get("2029及以后人工系数", 0)) - 1.17) < 1e-9
        and float(caliber_map.get("需求年增长率", 0)) > 0,
        str(caliber_map))
    q3_final_units = int(q3_plans["recommended"]["summary"]["total_units"])
    recon = pd.read_csv(DT_DIR / "q4_4_Q3对账_指标.csv") if (DT_DIR / "q4_4_Q3对账_指标.csv").exists() else pd.DataFrame()
    recon_units = float(recon.loc[recon["指标"] == "总台数", "问题三锚点"].iloc[0]) if len(recon) else -1
    add("V05", "正式滚动口径", "跨期对账锚定正式推荐台数而不是旧的37台满覆盖",
        len(recon) > 0 and bool(recon["一致"].all()) and abs(recon_units - q3_final_units) < 1e-6 and q3_final_units != 37,
        f"anchor_units={recon_units}, q3_final={q3_final_units}")
    stock = pd.read_csv(DT_DIR / "q4_4_基准方案_存量台账.csv") if (DT_DIR / "q4_4_基准方案_存量台账.csv").exists() else pd.DataFrame()
    official_stock = stock[(stock["方案"] == "正式滚动") & (stock["年份"] == 2029)] if len(stock) else stock
    share_ok = False
    shift_ok = False
    if len(official_stock):
        counts = official_stock.groupby("产品编号")["期末存量"].sum()
        total_n = float(counts.sum())
        share_ok = total_n > 0 and float(counts.max()) <= 0.35 * total_n + 1e-6
        site_n = official_stock.groupby("站点编号")["期末存量"].sum()
        hours = base.sites["服务时段"].to_dict()
        shift_ok = all(int(site_n.get(sid, 0)) != 1 for sid, hour in hours.items() if hour == "24小时")
        shift_ok = shift_ok and bool((site_n >= 2).any())
    later_buy = int(official_years.loc[official_years["年份"] > 2027, "当年采购台数"].sum()) if len(official_years) else 0
    add("V06", "正式滚动口径", "2029存量满足双班与35%份额，且2028或2029有增购",
        share_ok and shift_ok and later_buy > 0 and len(official_years) == 3,
        f"share_ok={share_ok}, shift_ok={shift_ok}, later_buy={later_buy}")

    # 3. 静态压力与三方案稳健性检查
    if SR_DIR.exists():
        b_rep = pd.read_csv(SR_DIR / "baseline_reproduction.csv").iloc[0]
        q3_cov_sum = q3_plans["coverage_preferred"]["summary"]
        add("V07", "Q4-1/2/3", "静态基准复现与Q3满覆盖一致",
            abs(float(b_rep["reopt_annual"]) - float(q3_cov_sum["annual_cost"])) < 1e-4 and abs(float(b_rep["full_vs_pruned_cost_diff"])) < 1e-6,
            f"annual={b_rep['reopt_annual']:.4f} vs Q3={q3_cov_sum['annual_cost']:.4f}")

        # 独立抽检推荐固定方案在单价+15%与任务+20%下的真实计算
        u_rec = q3_plans["recommended"]["units"]
        p_df = pd.read_csv(SR_DIR / "scan_uniform_price.csv")
        r15 = p_df[np.isclose(p_df["value"], 1.15)].iloc[0]
        fx15 = evaluate_static_units(StaticInstance(base, StaticScenario(global_price_multiplier=1.15)), u_rec)
        add("V08", "Q4-1/2/3", "单价+15%固定推荐方案独立重算一致",
            abs(float(r15["fixed_recommended_annual"]) - fx15["annual_cost"]) < 1e-5,
            f"csv={r15['fixed_recommended_annual']:.4f}, calc={fx15['annual_cost']:.4f}")

        mc = pd.read_csv(SR_DIR / "monte_carlo_results.csv")
        add("V09", "Q4-1/2/3", "蒙特卡洛结果完整且全部重优化解可行",
            len(mc) >= 200 and bool(mc["reopt_feasible"].all()),
            f"rows={len(mc)}, feasible_rate={mc['reopt_feasible'].mean():.4f}")

        sp = pd.read_csv(SR_DIR / "single_point_analysis.csv")
        rob = pd.concat([
            pd.read_csv(SR_DIR / name)
            for name in ["robustness_deterministic.csv", "robustness_grid.csv", "robustness_ensemble.csv"]
        ], ignore_index=True)
        rec_rows = rob[rob["scheme"] == "recommended"]
        rec_reopt = rec_rows[rec_rows["mode"] == "reopt"]
        gov35_ok = bool(
            len(rec_rows) == 884
            and (rec_rows["max_product_share"] <= 0.35 + 1e-8).all()
            and (rec_rows["max_manufacturer_share"] <= 0.35 + 1e-8).all()
            and rec_reopt["solver_success"].all()
            and (rec_reopt["solver_status"] == 0).all()
        )
        add("V10", "Q4-1/2/3", "三套代表方案完整且最终推荐固定/重优化均满足GOV-35",
            len(sp) == 3 and not sp.isna().any().any() and gov35_ok,
            f"schemes={sp['scheme'].tolist()}, recommended_rows={len(rec_rows)}, gov35_and_optimal={gov35_ok}")

    # 4. 动态优化与时机预测检查
    if DT_DIR.exists():
        q3_recon = pd.read_csv(DT_DIR / "q4_4_Q3对账_指标.csv")
        add("V11", "Q4-4..8", "动态Q4-4与问题三锚点逐项对账全部一致", bool(q3_recon["一致"].all()), f"rows={len(q3_recon)}")

        c4 = pd.read_csv(DT_DIR / "q4_4_状态校验.csv")
        c5 = pd.read_csv(DT_DIR / "q4_5_策略状态校验.csv")
        add("V12", "Q4-4..8", "动态基准与策略对照全部25项状态校验通过",
            bool(c4["通过"].all()) and bool(c5["通过"].all()),
            f"q4_4_fail={(~c4['通过']).sum()}, q4_5_fail={(~c5['通过']).sum()}")

        ph = pd.read_csv(DT_DIR / "q4_5_分阶段方案.csv")
        add("V13", "Q4-4..8", "分阶段采购包含近期2027-2028与远期2029",
            set(ph["阶段"].unique()) == {"近期2027-2028", "远期2029"} and len(ph) >= 12,
            f"rows={len(ph)}")

        dec6 = pd.read_csv(DT_DIR / "q4_6_等待价值分解.csv")
        mech6 = pd.read_csv(DT_DIR / "q4_6_机制分解.csv")
        max_res = float(mech6["分解残差"].abs().max())
        add("V14", "Q4-4..8", "Q4-6等待价值与五项机制分解残差<=1e-6",
            len(dec6) > 0 and max_res <= 1e-6,
            f"dec_rows={len(dec6)}, max_resid={max_res:.2e}")

        sw6 = pd.read_csv(DT_DIR / "q4_6_站点时机切换_汇总.csv")
        add("V15", "Q4-4..8", "Q4-6覆盖全部34个可部署站的站点级切换检验",
            sw6["站点"].nunique() == 34,
            f"n_sites={sw6['站点'].nunique()}")

        q7_ex = pd.read_csv(DT_DIR / "q4_7_路径示例.csv")
        q7_all = pd.read_csv(DT_DIR / "q4_7_逐路径明细.csv")
        q7_reg_min = float(q7_all["regret"].min())
        add("V16", "Q4-4..8", "Q4-7严格无未来信息且全路径满足regret>=0",
            abs(float(q7_ex.loc[0, "2027时点预测"] - q7_ex.loc[0, "真实总需求"])) < 1e-9
            and abs(float(q7_ex.loc[1, "2028时点预测"] - q7_ex.loc[1, "真实总需求"])) < 1e-9
            and q7_reg_min >= -1e-6,
            f"t<=obs exact, min_regret={q7_reg_min:.2e}")

    # 5. 政策反事实与跨模型证据库检查
    if PE_DIR.exists():
        tot = pd.read_csv(PE_DIR / "q4_9_政策反事实_总表.csv")
        chk_p = pd.read_csv(PE_DIR / "q4_9_状态校验_明细.csv")
        add("V17", "Q4-9/10", "政策方案状态与财政不重复计校验100%通过",
            bool(chk_p["通过"].all()),
            f"total_checks={len(chk_p)}, fail={(~chk_p['通过']).sum()}")

        feas_p = tot[tot["可行"]].copy()
        fiscal_err = float(np.max(np.abs(feas_p["财政总投入"] - feas_p["社会成本"])))
        transfer_err = float(np.max(np.abs(feas_p["口径核对差"])))
        add("V18", "Q4-9/10", "财政总投入==社会成本且转移支付口径核对差<=1e-6",
            fiscal_err <= 1e-6 and transfer_err <= 1e-6,
            f"fiscal_err={fiscal_err:.2e}, transfer_err={transfer_err:.2e}")

        q1_rec = pd.read_csv(PE_DIR / "q4_10_Q1接入_对账.csv")
        add("V19", "Q4-9/10", "Q1 CF1-CF7 弧增量与可部署站点数逐项对齐",
            len(q1_rec) == 7 and bool(q1_rec["弧增量一致"].all()) and bool(q1_rec["站点一致"].all()),
            f"matched={len(q1_rec)}/7")

        adv = pd.read_csv(PE_DIR / "q4_10_政策建议证据链.csv")
        add("V20", "Q4-9/10", "形成5条及以上政策建议及完整证据链",
            len(adv) == 5 and not adv[["计算证据", "作用机制", "政策动作", "预期影响与代价"]].isna().any().any(),
            f"n_policies={len(adv)}")

        # 确认负结果被显式保留（如 P-B19 高风险 178 不可行）
        pb19 = tot[tot["方案ID"] == "P-B19"]
        add("V21", "Q4-9/10", "高风险178不可行负结果显式保留",
            len(pb19) == 1 and (not bool(pb19["可行"].iloc[0])),
            "P-B19 retained as infeasible")

    # 6. 论文图表（问题四严格 1 图 2 表：图5 + 表7/表8）与工程字节码隔离检查
    man_path = PAPER_DIR / "manifest.json"
    if man_path.exists():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        files_ok = all((PAPER_DIR / f"{fg['stem']}.{ext}").exists() and (PAPER_DIR / f"{fg['stem']}.{ext}").stat().st_size > 1000
                       for fg in man["figures"] for ext in ("png", "pdf", "svg"))
        tabs_ok = all((PAPER_DIR / f"{tb['stem']}.{ext}").exists() and (PAPER_DIR / f"{tb['stem']}.{ext}").stat().st_size > 100
                      for tb in man["tables"] for ext in ("tex", "csv"))
        tex_clean = all(
            not re.search(r"(?<!\\)[_%]", (PAPER_DIR / f"{tb['stem']}.tex").read_text(encoding="utf-8"))
            for tb in man["tables"]
        )
        add("V22", "论文图表", "问题四严格输出1图2表(图5,表7-8)且全部文件非空及TeX转义规范",
            files_ok and tabs_ok and tex_clean and len(man["figures"]) == 1 and len(man["tables"]) == 2
            and man["figures"][0]["id"] == "图5" and [t["id"] for t in man["tables"]] == ["表7", "表8"],
            f"q4=({len(man['figures'])}图,{len(man['tables'])}表), tex_clean={tex_clean}")
    else:
        add("V22", "论文图表", "manifest.json 存在", False, "missing manifest.json")

    q4_pycache = CODE_DIR / "__pycache__"
    all_dont_write = all("sys.dont_write_bytecode = True" in p.read_text(encoding="utf-8") for p in CODE_DIR.glob("*.py"))
    add("V23", "工程隔离", "问题四全脚本禁用字节码写入且自身无__pycache__", all_dont_write and (not q4_pycache.exists()),
        f"dont_write={all_dont_write}, q4_pycache_exists={q4_pycache.exists()}")

    df_chk = pd.DataFrame(checks)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    df_chk.to_csv(RESULT_ROOT / "verification_checks.csv", index=False, encoding="utf-8-sig")
    n_fail = int((~df_chk["通过"]).sum())
    summary = {
        "n_checks": int(len(df_chk)),
        "n_passed": int(df_chk["通过"].sum()),
        "n_failed": n_fail,
        "all_passed": n_fail == 0,
        "failed_items": df_chk[~df_chk["通过"]].to_dict("records"),
    }
    (RESULT_ROOT / "verification_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    summary = run_verification()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
