# Rate-aware incremental action experiment

The experiment uses six locked CarSim cases, the original joint-horizon 600-episode pilot training settings, and the original frozen 3,000-episode TQC for comparison. The data set, MPC parameters, reward references, networks, seed, and 20-dimensional observation come from those locks. The six-case observation includes executed Np at index 11 and log-normalized Qy, Qpsi and Rdelta at indices 17–19 (zero-based).

| Mode | Np | Qy, Qpsi, Rdelta |
| --- | --- | --- |
| `absolute_log_slew_v2` | Historical absolute target and slew | Historical absolute log target and slew |
| `incremental_np_rate_v1` | Current Np plus discretized signed increment | Historical absolute log target and slew |
| `incremental_weights_rate_v1` | Historical absolute target and slew | Current weight times `exp(a * log(1.08))` |
| `incremental_log_rate_v1` | Current Np plus discretized signed increment | Current weight times `exp(a * log(1.08))` |

The increment changes Np by at most two horizon samples per decision on the original stride, with ties rounded away from zero. The continuous weights use the frozen positive bounds and at most 1.08 multiplicative change in either direction. Zero holds the current values on incremental coordinates. Incremental coordinates apply a single physical boundary clamp, after recording the requested value. The original 1.30 slew factor remains in the inherited configuration for historical absolute coordinates. Each incremental variant has its own policy action contract. The action ledger records the deterministic actor output in evaluation and the actual behavior command sent to CarSim during online exploration.

Run `python/rate_aware_experiment.py init --run <new-run> --provenance <native-residual-protocol> --pilot-lock <original-joint-horizon-pilot-study-lock> --bridge <release-bridge>` from the repository. It verifies the published base SHA256 against the native frozen model and locks every case. The full path to the licensed CarSim solver and original model is available in the local source locks.

Run `python/rate_aware_experiment.py preflight --run <new-run>` after Release and unit checks. The preflight replays the frozen policy and exercises all three new modes on every case. It checks observations, the decision ledger and executed values against an independent Python implementation.

For each of DDPG, TD3 and TQC, run `python/train.py --algorithm <algorithm> --all6-lock <new-run>/contracts/full/study_lock.json --bridge <release-bridge> --out <new-run>/main/<algorithm>`. The lock allocates 100 completed episodes to each case and records both the actual interaction budget and the milestone models. Run `python/rate_aware_evaluate.py main --run <new-run>` after all three models are sealed. It reconciles C++ actions with the persisted replay buffer and records all failed acceptance checks before the ablation.

Train TQC with the same entry point using the `absolute`, `np_only` and `weights_only` locks and write them to `<new-run>/ablation/<variant>`. Then run `python/rate_aware_evaluate.py ablation --run <new-run>`. The full variant uses the exact TQC model from the main experiment.

Generate the local HTML and reviewed data with `python/rate_aware_report.py --run <new-run> --output reports/<run-name>`. Add `--publication reports/published` on the publication render. Native CarSim files, training models and replay buffers remain in the local run. The publication contains the six-case metrics, individual QP and safety results, four-axis decision audit, control traces, learning curves, model digests and both evaluation locks' hashes.
