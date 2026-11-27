# 问题一：数据清洗、审计、聚类分层与供给缺口

任务编号：`MATHWEEKLY-SOLVE-20261127-01`。

## 环境与运行

在仓库根目录执行一键全流程：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 "03 问题一/01 代码/run_q1_all.py"
```

也可分步执行：
1. 计算与审计台账：`clean_data.py` → `q1_audit_stats.py` → `q1_clustering_price.py` → `q1_demand_gap.py` → `q1_build_summary.py`（支持 `run_q1_all.py --skip-paper` 跳过作图）。
2. 独立论文制图与制表：`PYTHONDONTWRITEBYTECODE=1 python3 "03 问题一/01 代码/q1_paper_assets.py"`（纯读 `02 结果/` 秒级生成全部中文图表，不重跑模型）。

## 数据清洗与统计口径

- 原始文件 `01 数据/【更正版】具身智能机器人示范应用_附件1-4数据.xlsx` 只读不改。经审计发现其 `02-附件2站点需求` 第 2 行有 8 列表头错位，由 `clean_data.py` 归位并输出 `01 数据/cleaned/附件1-4数据_清洗版.xlsx`（全部数据单元格零改动，归位后人工成本合计 2498 万元/年与说明页精确一致，适配分阈值归位至 0—100 原量纲，不再使用虚设的 `50τ` 换算）。
- 金额均为万元；重复定位精度为成本型指标；适配矩阵 `-1` 表示不可行，不作为 0 分进入统计；有效日均产能为 `0.92×标称产能`。
- 离群值采用 Tukey `1.5×IQR` 规则，只标记、不删除、不替换；相关、组间差异与聚类结果仅描述本模拟样本，不作因果解释。

## 输出

- 清洗报告与审计：`01 数据/cleaned/cleaning_audit.json`、`01 数据/cleaned/data_cleaning_report.md`
- 完整结果：`03 问题一/02 结果/`（含 `q1_audit_*`、`q1_stats_*`、`q1_cluster_*`、`q1_price_*`、`q1_demand_*`、`q1_gap_*`、`q1_bottleneck_*`、`q1_counterfactual_*`，以及总台账 `q1_experiment_registry.csv` 与三类结论清单 `q1_master_findings.md`）
- 论文使用中文图表（独立由 `q1_paper_assets.py` 生成）：`03 问题一/03 论文使用的图和表/`（`图1_产品聚类与价格性能分层`、`图2_场景需求结构与供需缺口`、`表1_候选产品描述统计与聚类分层`、`表2_七类场景需求结构与量化缺口清单` 与 `manifest.json`）
