#!/usr/bin/env python3
"""问题一全流程一键入口：数据清洗 -> 审计与描述统计 -> 聚类与价格分层 -> 需求结构与供给缺口。"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
SOLVE_SCRIPTS = [
    ("数据表头归位清洗", CODE_DIR / "clean_data.py"),
    ("问题一A：数据审计与描述统计", CODE_DIR / "q1_audit_stats.py"),
    ("问题一B：聚类与价格性能分层", CODE_DIR / "q1_clustering_price.py"),
    ("问题一C：需求结构与供给缺口", CODE_DIR / "q1_demand_gap.py"),
    ("问题一D：总实验台账与三类结论清单", CODE_DIR / "q1_build_summary.py"),
]
PAPER_SCRIPT = ("问题一论文中文图表导出", CODE_DIR / "q1_paper_assets.py")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-paper", action="store_true", help="仅运行数据清洗、求解与台账汇总，跳过论文图表生成")
    args = parser.parse_args()
    scripts = list(SOLVE_SCRIPTS) + ([] if args.skip_paper else [PAPER_SCRIPT])
    t_all = time.perf_counter()
    for title, script in scripts:
        t0 = time.perf_counter()
        print(f"\n>>> 开始 {title} ({script.name})")
        res = subprocess.run([sys.executable, "-B", str(script)], check=False)
        if res.returncode != 0:
            raise SystemExit(f"{script.name} 失败，退出码 {res.returncode}")
        print(f"<<< 完成 {title}，耗时 {time.perf_counter() - t0:.2f}s")
    print(f"\n问题一完整流程全部完成，总耗时 {time.perf_counter() - t_all:.2f}s")


if __name__ == "__main__":
    main()
