#!/usr/bin/env python3
"""问题四统一主控脚本（run_q4_all.py）。

用法：
    PYTHONDONTWRITEBYTECODE=1 python3 run_q4_all.py                # 完整正式运行全部模块 + 论文图表 + 独立校验
    PYTHONDONTWRITEBYTECODE=1 python3 run_q4_all.py --quick        # 快速冒烟检查（缩减蒙特卡洛与预测样本量）
    PYTHONDONTWRITEBYTECODE=1 python3 run_q4_all.py --only paper   # 仅秒级重绘论文图表
"""

from __future__ import annotations

import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import logging
import platform
import time
from pathlib import Path
from typing import Any

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from q4_core import CLEAN_DATA, DEFAULT_WORKERS, PAPER_DIR, RESULT_ROOT  # noqa: E402
from q4_dynamic_timing import run_dynamic_and_timing  # noqa: E402
from q4_paper_assets import build_paper_assets  # noqa: E402
from q4_policy_evidence import run_policy_and_evidence  # noqa: E402
from q4_stress_robustness import run_stress_and_robustness  # noqa: E402
from verify_q4 import run_verification  # noqa: E402


def _write_top_summary(timings: dict[str, float], verify_res: dict[str, Any], quick: bool) -> None:
    sr_sum = (RESULT_ROOT / "stress_robustness" / "summary.md").read_text(encoding="utf-8") if (RESULT_ROOT / "stress_robustness" / "summary.md").exists() else ""
    dt_sum = (RESULT_ROOT / "dynamic_timing" / "summary.md").read_text(encoding="utf-8") if (RESULT_ROOT / "dynamic_timing" / "summary.md").exists() else ""
    pe_sum = (RESULT_ROOT / "policy_evidence" / "summary.md").read_text(encoding="utf-8") if (RESULT_ROOT / "policy_evidence" / "summary.md").exists() else ""

    lines = [
        "# 问题四全实验总摘要（清洗版统一口径）",
        "",
        f"- 运行模式：`{'quick' if quick else 'full (正式全量)'}`，总耗时：`{sum(timings.values()):.2f}s`",
        f"- 独立校验：{verify_res['n_passed']}/{verify_res['n_checks']} 项全部通过（`all_passed={verify_res['all_passed']}`）",
        "",
        "## 各模块耗时",
    ]
    for k, v in timings.items():
        lines.append(f"- `{k}`: {v:.2f}s")
    lines.extend(["", sr_sum, "", dt_sum, "", pe_sum])
    (RESULT_ROOT / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    reg = [
        {"模块": "Q4-1/2/3", "脚本": "q4_stress_robustness.py", "输出目录": "02 结果/stress_robustness/", "耗时秒": timings.get("stress", 0.0)},
        {"模块": "Q4-4..8", "脚本": "q4_dynamic_timing.py", "输出目录": "02 结果/dynamic_timing/", "耗时秒": timings.get("dynamic", 0.0)},
        {"模块": "Q4-9/10", "脚本": "q4_policy_evidence.py", "输出目录": "02 结果/policy_evidence/", "耗时秒": timings.get("policy", 0.0)},
        {"模块": "论文图表", "脚本": "q4_paper_assets.py", "输出目录": "03 论文使用的图和表/", "耗时秒": timings.get("paper", 0.0)},
        {"模块": "独立校验", "脚本": "verify_q4.py", "输出目录": "02 结果/verification_checks.csv", "耗时秒": timings.get("verify", 0.0)},
    ]
    pd.DataFrame(reg).to_csv(RESULT_ROOT / "experiment_registry.csv", index=False, encoding="utf-8-sig")

    meta = {
        "task_id": "MATHWEEKLY-SOLVE-20261128-Q4-REFACTOR",
        "quick": quick,
        "data_file": str(CLEAN_DATA.name),
        "data_sha256": hashlib.sha256(CLEAN_DATA.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "timings_seconds": timings,
        "total_seconds": round(sum(timings.values()), 2),
        "verification": verify_res,
    }
    (RESULT_ROOT / "run_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["all", "stress", "dynamic", "policy", "paper", "verify"], default="all")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = parser.parse_args()

    logs_dir = RESULT_ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(logs_dir / "run.log", mode="w", encoding="utf-8"), logging.StreamHandler()],
        force=True,
    )
    logger = logging.getLogger("run_q4_all")

    timings: dict[str, float] = {}
    if args.only in ("all", "stress"):
        t = time.perf_counter()
        run_stress_and_robustness(quick=args.quick, workers=args.workers)
        timings["stress"] = round(time.perf_counter() - t, 2)
    if args.only in ("all", "dynamic"):
        t = time.perf_counter()
        run_dynamic_and_timing(quick=args.quick, workers=args.workers)
        timings["dynamic"] = round(time.perf_counter() - t, 2)
    if args.only in ("all", "policy"):
        t = time.perf_counter()
        run_policy_and_evidence(workers=args.workers)
        timings["policy"] = round(time.perf_counter() - t, 2)
    if args.only in ("all", "paper"):
        t = time.perf_counter()
        build_paper_assets()
        timings["paper"] = round(time.perf_counter() - t, 2)
    if args.only in ("all", "verify"):
        t = time.perf_counter()
        vres = run_verification()
        timings["verify"] = round(time.perf_counter() - t, 2)
        if args.only == "verify":
            for m_key, m_dir in [("stress", "stress_robustness"), ("dynamic", "dynamic_timing"), ("policy", "policy_evidence")]:
                mp = RESULT_ROOT / m_dir / "run_metadata.json"
                if mp.exists():
                    timings[m_key] = float(json.loads(mp.read_text(encoding="utf-8")).get("elapsed_seconds", 0.0))
            man_p = PAPER_DIR / "manifest.json"
            if man_p.exists():
                timings["paper"] = float(json.loads(man_p.read_text(encoding="utf-8")).get("elapsed_seconds", 0.0))
        _write_top_summary(timings, vres, args.quick)
        logger.info("独立校验：%d/%d 通过 (all_passed=%s)", vres["n_passed"], vres["n_checks"], vres["all_passed"])
        if not vres["all_passed"]:
            sys.exit(1)
    logger.info("问题四全流程完成：%s", timings)


if __name__ == "__main__":
    main()
