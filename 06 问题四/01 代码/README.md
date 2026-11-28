# 问题四代码运行与架构说明（重构优化版）

任务编号：MATHWEEKLY-SOLVE-20261128-Q4-REFACTOR。

## 1. 环境与运行

```bash
cd "06 问题四/01 代码"
python3 -m pip install -r requirements.txt
PYTHONDONTWRITEBYTECODE=1 python3 run_q4_all.py          # 完整正式运行全量 Q4-1..Q4-10 + 论文图表 + 独立校验
PYTHONDONTWRITEBYTECODE=1 python3 run_q4_all.py --quick  # 开发冒烟测试
PYTHONDONTWRITEBYTECODE=1 python3 q4_paper_assets.py     # 纯读 02 结果/ 秒级重建图5、表7–表8
PYTHONDONTWRITEBYTECODE=1 python3 verify_q4.py           # 独立只读核验（不信任汇总，直接从清洗版 Excel 重算）
```

> 须保留 `PYTHONDONTWRITEBYTECODE=1`（各脚本顶部亦设置了 `sys.dont_write_bytecode = True`），避免 import `05 问题三/01 代码/solve_q3.py` 时向问题三目录写 `__pycache__`。

## 2. 权威数据口径与加速原理

- **唯一权威数据入口**：`01 数据/cleaned/附件1-4数据_清洗版.xlsx`（186 条合法弧、34 个可部署站、最大可达覆盖 `2417.0` 单/日、总需求 `2467.0` 单/日、`U_i ∈ {2,3,4}`、首年满覆盖最低支出 `3000.1456` 万元、六年 TCO `3755.6089` 万元）。
- **四项精确无损加速技术**（可在 `verify_q4.py` 与全量 `186` 弧模型严格等价对比）：
  1. **精确站点级 Pareto 弧支配剪枝**：在同站点内对产能、净购价、运维、TCO 严格被支配的弧无损剪枝（`186 -> 38` 弧，缩减 `79.6%` 整数变量），解后精确映射回全量矩阵。**该局部剪枝不适用于 GOV-35 全网份额耦合模型**：被支配弧可能用于分散单品或厂商占比，因此最终推荐及其重优化强制保留全量 `186` 弧。
  2. **紧化充电桩与激活建模**：仅活跃站建变量；`U_i <= 3` 站点直接令 `z == y` 消去整数变量 `z`；`U_i = 4` 站点用 `0-1` 增量变量 `z2` 替代一般整数 `z`。
  3. **精确 LP 紧割与评价期折叠**：容量系数截断为 `min(q_j, D_i)`，补充 `h <= D*y` 与解聚 `sum x <= arc_ub*y`；静态 `g=0` 时折叠 2029—2032 评估期变量。
  4. **多核并行求解与进程内缓存**：通过 `ProcessPoolExecutor` 在 10 核上并行执行网格、蒙特卡洛、路径仿真与政策矩阵。

## 3. 模块结构与实验覆盖

| 文件 | 覆盖实验 | 输出路径 |
|---|---|---|
| `q4_core.py` | 公共数据、代表方案加载、静态/动态加速 MILP、`simulate`、财政台账、`verify_plan` | 被各模块调用 |
| `q4_stress_robustness.py` | `Q4-1` 12 类单因素与突变点、`Q4-2` 联合立方体与 N=1000 蒙特卡洛、`Q4-3` 三方案稳健对比 | `02 结果/stress_robustness/` |
| `q4_dynamic_timing.py` | `Q4-4` 动态基准与对账、`Q4-5` 分阶段采购对照、`Q4-6` 等待价值、`Q4-7` 预测偏差重优化、`Q4-8` 预算结转 | `02 结果/dynamic_timing/` |
| `q4_policy_evidence.py` | `Q4-9` 六大政策杠杆反事实、`Q4-10` 需求侧 vs 供给侧（对接 Q1 CF1–CF7）与五条政策建议证据链（P1–P5） | `02 结果/policy_evidence/` |
| `q4_paper_assets.py` | 论文 `图5`（png/pdf/svg）、`表7–表8`（tex/csv）与 `manifest.json`（全论文合计 5 图 8 表） | `03 论文使用的图和表/` |
| `verify_q4.py` | 23 项独立校验（弧集、无损剪枝等价、状态守恒、财政恒等式、Q1 对齐、图表完整） | `02 结果/verification_*` |
| `run_q4_all.py` | 一键全流程调度与总摘要 | `02 结果/summary.md` |

最终推荐固定方案与重优化均满足单品、单厂商台数占比不超过 35%。覆盖优先动态模型采用“先最大覆盖、再最小成本”的两阶段字典序求解，每阶段独立使用求解时限；第二阶段未完成会显式报错，不把第一阶段 incumbent 冒充字典序最优解。V04—V06 同时核对 `lexicographic_complete` 及剪枝/全量模型的覆盖与 NPV，V10 核对 442 情景中最终推荐的 884 条 fixed/reopt 记录、GOV-35 份额及全部重优化的已证最优状态。非最终对照方案若超时但已有可行 incumbent，则保留 `solver_success=False` 与实际 MIP 间隙；`status=2` 且无解才记为已证明不可行，二者不混称。压力结果中的“情景未通过率”只是既定情景集合中的未通过占比，不是现实失效概率。
