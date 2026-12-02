# DRL-MPC 近期实验报告

归档已经核验的 CarSim 结果。可在 GitHub 查看 CSV 和图表。下载仓库后，用浏览器打开各版的 HTML 可查看交互导航及 C++ 可视化附录。

| 版本 | 报告 | 逐工况排序 | 说明 |
| --- | --- | --- | --- |
| 六工况 Np/Nc 联合整定与固定基线 | [HTML](all6_joint_horizon_optimization_20261130_155326/index.html) | [Strong 比较](all6_joint_horizon_optimization_20261130_155326/strong_historical_comparison.csv) | 真实 CarSim 扫描、18 套固定基线复验和六工况零动作一致性。 |
| 六工况共享策略收敛实验 | [HTML](all6_algorithm_convergence_20261130_093154_verified/index.html) | [CSV](all6_algorithm_convergence_20261130_093154_verified/algorithm_ranking_by_case.csv) | 主图使用各算法 3000 回合 final。包含检查点收敛和独立数值复算。 |
| 双波段横向定向实验 | [HTML](all6_targeted_tracking_drl_20261128_190331/index.html) | [CSV](all6_targeted_tracking_drl_20261128_190331/algorithm_ranking_by_case.csv) | 主图使用实际保留的快速执行模型。v3、v4 同预算对照见审计附录。 |
| 阶段感知与均衡回放消融 | [HTML](all6_phase_aware_balanced_drl_20261128_093320/index.html) | [CSV](all6_phase_aware_balanced_drl_20261128_093320/algorithm_ranking_by_case.csv) | 原报告主图来自 D 组均衡回放候选。D 组未纳入保留方案。 |
| 四维快速执行与参数限速实验 | [HTML](all6_fast_adaptation_drl_20261125_192650_verified/index.html) | [CSV](all6_fast_adaptation_drl_20261125_192650_verified/algorithm_ranking_by_case.csv) | 本页为该轮已核验的最终报告版本。 |
| 固定基线验收与共享策略实验 | [HTML](all6_baseline_first_drl_20261123_205951/index.html) | [CSV](all6_baseline_first_drl_20261123_205951/algorithm_ranking_by_case.csv) | 使用通过验收的六工况 Strong、Neutral、Weak 固定基线。 |

各版六工况比较均为训练内诊断。`control_samples.csv` 索引主图模型在六工况的控制采样、Np 请求与执行值、实际及参考轨迹。CarSim 原生文件、模型、经验池、求解器日志及完整原始轨迹随本地实验保存。

每版的 `archive_source.json` 记录源报告、源码提交、训练锁和所选模型的 SHA256。`SHA256SUMS` 校验归档文件。`report_index.csv` 和 `latest.json` 提供机器可读入口。

联合时域策略同预算结果见[已核验报告](all6_joint_horizon_optimization_20261130_155326_verified_pilot_rebuild/index.html)。

残差策略研究[核验报告](all6_residual_adaptation_20261130_170444_preflight/index.html)。

残差策略研究[核验报告](all6_residual_adaptation_20261130_170444_matched_pilot/index.html)。

残差策略研究[核验报告](all6_residual_adaptation_20261130_170444_initialization_pilot/index.html)。

残差策略研究[核验报告](all6_residual_adaptation_20261130_170444_mechanism_pilot/index.html)。

残差策略研究[核验报告](all6_residual_adaptation_20261130_170444/index.html)。

工况感知残差 TQC 与同预算微调的[核验报告](all6_condition_aware_residual_tqc_20261201_094705/index.html)。

速率感知增量式动作与 TQC 消融的[核验报告](all6_rate_aware_incremental_v1_20261202_191617/index.html)。
