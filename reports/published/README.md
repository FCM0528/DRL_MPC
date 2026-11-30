# DRL-MPC 近期实验报告

归档最近三轮已经核验的 CarSim 结果。可在 GitHub 查看 CSV 和图表。下载仓库后，用浏览器打开各版的 HTML 可查看交互导航及 C++ 可视化附录。

| 版本 | 报告 | 逐工况排序 | 说明 |
| --- | --- | --- | --- |
| 双波段横向定向实验 | [HTML](all6_targeted_tracking_drl_20261128_190331/index.html) | [CSV](all6_targeted_tracking_drl_20261128_190331/algorithm_ranking_by_case.csv) | 主图使用实际保留的快速执行模型。v3、v4 同预算对照见审计附录。 |
| 阶段感知与均衡回放消融 | [HTML](all6_phase_aware_balanced_drl_20261128_093320/index.html) | [CSV](all6_phase_aware_balanced_drl_20261128_093320/algorithm_ranking_by_case.csv) | 原报告主图来自 D 组均衡回放候选。D 组未纳入保留方案。 |
| 四维快速执行与参数限速实验 | [HTML](all6_fast_adaptation_drl_20261125_192650_verified/index.html) | [CSV](all6_fast_adaptation_drl_20261125_192650_verified/algorithm_ranking_by_case.csv) | 本页为该轮已核验的最终报告版本。 |

归档保留报告指标、图表和来源哈希。CarSim 原生文件、模型、经验池、求解器日志及完整原始轨迹随本地实验保存。三轮六工况比较均为训练内诊断。

每版的 `archive_source.json` 记录源报告、代码提交和源 HTML 的 SHA256。
