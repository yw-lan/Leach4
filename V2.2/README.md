# 株冶湿法炼锌前三槽级联中性浸出仿真器 (`zhuye_leach_pid_demo`)

参照 `simglucose` 与 `simglucose_pid_demo` 的双层解耦架构，面向**株洲冶炼集团（株冶）/ 中南大学湿法炼锌中性浸出工序**构建的第一性原理白盒机理仿真器与基础工业控制基准（第一阶段：仿真器内核 + 四类基础控制方法 + `48 h` 全套过程曲线绘制）。

## 1. 核心工艺与严格信息边界

- **级联范围与目标**：仅建模前 3 个级联溢流搅拌反应槽（`1# → 2# → 3#`，单槽有效容积 `300 m³`，槽间溜槽纯滞后 `2 min`），控制目标为稳定 **`3#` 槽出口 `pH ∈ [3.0, 3.5]`**（设定值 `3.25`）。
- **单输入动作与波动分流**：
  - 控制器唯一输出为**总废酸流量指令 `Fa_cmd` (`m³/h`)**；
  - 管网内废酸按名义 `7.5 : 2.5` 分流至 `1#` 与 `2#` 槽（`3#` 槽不加废酸），分流比呈有界 OU 慢变波动 `alpha_acid(t) ∈ [0.70, 0.80]`；
  - 外生锌焙砂总负荷默认分配至 `1#` 与 `2#` 槽（`M3# = 0.0 t/h`，支持 `calcine_f3_frac` 配置），下料比呈慢变波动 `alpha_calc(t) ∈ [0.58, 0.72]`。
- **`dt = 1 min` 的 7 维 DCS 可观测边界（零真值泄露）**：
  - 控制器仅可观测：`[pH3_meas, Fa1_meas, Fa2_meas, M1_meas, M2_meas, Fsup_meas, Fmix_meas]`；
  - `1#`/`2#` 槽 pH 及废酸浓度 `Cf(t)`、上清酸度 `Csup(t)`、混合液酸度 `Cmix(t)`、焙砂可溶锌率 `beta_sol(t)`、矿浆温度 `T(t)` 与 24 维固液相浓度均严格隔离在 `env.get_diagnostics()` 中。
- **连续非停车运行**：单回合连续运行 **`48 h`（`2880` 步）**，无断料停车近零值。

## 2. 快速运行命令

```powershell
# 1. 运行物理守恒律、缓冲滴定曲率、双通路时滞与零真值泄露单元测试
..\.venv_simglucose\Scripts\python.exe -m unittest discover -s tests -v

# 2. 运行 48h 四大工况 (S1–S4) x 四类基础控制器评估并生成全套曲线图
..\.venv_simglucose\Scripts\python.exe evaluate_baselines.py --hours 48 --seeds 101 102 103
```

## 3. 输出图表与报告说明

- `results/summary_report.txt` & `results/baseline_summary.csv`：`S1–S4` 各工况与非平稳综合均值统计表（越界率 `OOB_true_pct`、合格率 `IBR`、过酸率 `OAR`、欠酸率 `UAR`、出口溶解铁 `Mean_Fe3_gl` 等）。
- `figs/fig1_48h_process_curves_S3.png` & `figs/fig1b_48h_process_curves_S4.png`：`48 h` 连续生产 6 联全景曲线图（`3#` 出口 pH、总/分槽废酸 `Fa/Fa1/Fa2`、总/分槽锌焙砂 `M/M1/M2`、酸浸上清液 `Fsup`、混合液 `Fmix`、隐藏废酸浓度与出口铁离子浓度）。
- `figs/fig2_cascade_and_titration.png`：`70 °C` 硫酸锌体系滴定大曲率曲线、`1#`/`2#` 双支路阶跃时滞对比、`1# → 2# → 3#` 沿程 pH 轨迹。
- `figs/fig3_four_scenarios_curves.png`：`S1 ~ S4` 四大递进工况控制曲线与进料/酸浓对比图（全工况真实 `pH3` 受三价铁水解与胶体包裹钝化约束，严格封顶在 `≤ 3.78`）。
- `figs/fig4_oob_ladder_summary.png`：四级控制器越界率阶梯柱状图与过酸/欠酸违约构成图。
- `figs/fig5_fixed_pid_regime_gap.png`：同一套固定参数 PID（保守整定 / 名义折中 / 激进整定）跨 `R1~R4` 子工况的性能鸿沟与过酸溶铁/欠酸跑生双代价剖析图。
