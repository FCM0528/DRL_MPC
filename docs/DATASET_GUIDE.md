# 可扩展 CarSim 工况库

本系统存储真实 CarSim 原生工况，而非监督学习样本。DDPG、TD3、TQC 的 transition 仍由各自的在线 CarSim 闭环产生，分别进入独立 Replay Buffer。库中不存在合成车辆状态或固定 MPC 标签。

## 目录与当前版本

```text
datasets/carsim/
  registry.json                 # 当前工况索引，可增加记录
  scenarios/cs_<signature>/
    simfile.sim                 # 原生文件逐字节保存，本地保留
    Run_all.par                 # 完整原生文件逐字节保存，本地保留
    metadata.json               # 来源、物理信息、检查状态与验收证据
  manifests/dataset_v1.json      # 不可覆盖的训练数据集版本
  reports/                      # 统计表、实际样本数量和论文图
```

原生许可数据文件由 `.gitignore` 排除，保留本地及原历史 runs；Git 保存注册信息、manifest、统计表与报告。克隆代码不等于获得原生工况，需要同时恢复经过 SHA256 核验的本地数据文件及 CarSim 安装/许可。历史模型和工况未移动。

`python python/dataset_manager.py restore` 可从记录的原历史冻结路径恢复缺失的原生文件；异机备份用 `restore --from-root 'E:\实际备份\datasets\carsim'`。只恢复缺失文件，逐个核验 SHA256，拒绝覆盖已有不同内容，失败清除本次恢复的文件；不删除历史源。应备份整个 datasets/carsim 和报告引用的原始验收 runs，单独 Git 元数据不能代替数据备份。

当前 `dataset_v1` 的内容哈希为 `920bec95afaee29ab441a8ce60cc1f5b11c04bcdb04325f7bf8287debaa5dc9f`。train 顺序保留 70/60/80，validation 保留 65/75，test 保留 70 km/h、μ=0.6；未将开发验证源调入训练集。六份原始 Simfile 与 Parsfile 均按旧冻结快照复制，SHA256 相同。验收复用此前真实的 12 组固定 MPC 预检，不冒称本轮重新执行了这 12 组。

| ID | split | km/h | μ |
|---|---|---:|---:|
| cs_4b2833a3a0ee9d260693 | train | 70 | 0.8 |
| cs_c3795eb276ef9ab53a0f | train | 60 | 0.8 |
| cs_3666b760495501987d4d | train | 80 | 0.8 |
| cs_34db60360e2714ac115d | validation | 65 | 0.8 |
| cs_9f33c9f2d89737f3ae79 | validation | 75 | 0.8 |
| cs_37580cac3f141fec7281 | test | 70 | 0.6 |

六工况车辆、轮胎和 I/O 内容一致，参考轨迹均为原 0–120 m LTARG。只能研究速度/附着变化，不能宣称道路轨迹泛化。

## 注册及验收

以下命令在项目根目录运行；用已安装依赖的 Python，或在命令前加 `uv run --no-project --with-requirements python/requirements.txt`。路径参数必须指向实际文件；`NEW` 表示自行选择尚不存在的输出目录。

```powershell
python python/dataset_manager.py list
python python/dataset_manager.py validate
python python/dataset_manager.py add --simfile 'D:\实际原生导出\simfile.sim' --split train --type double_lane_change
# 上一命令返回 scenario_id；新工况未经求解器验收，默认不能训练。
python python/dataset_manager.py preflight --scenario-id cs_实际ID --out runs/case_preflight_NEW
python python/dataset_manager.py accept --scenario-id cs_实际ID --baseline-proof runs/case_preflight_NEW/preflight/baseline_proof.json
python python/dataset_manager.py export --version dataset_v2
python python/dataset_manager.py summary --manifest datasets/carsim/manifests/dataset_v2.json --out datasets/carsim/reports/dataset_v2_before_training
```

`preflight` 复用 `scenario_preflight.py`，只运行原始和强固定 MPC。它先从库中校验的原生文件生成私有运行副本，不修改 CarSim Browser 数据。安全条件保持完赛、QP=0、峰值 Ay≤0.85g、|Beta|≤5°；单工况预检的整体 ready 可能因缺少其余 split 为 false，`accept` 核验该物理工况两条真实基线记录。失败证据保留，不通过则不得启用。

六源初始导入已完成，日常不重复导入现有dataset_v1。旧路径列表可从5f2ece1恢复；新工况使用上面的add/preflight/accept/export流程。

相同物理签名再次注册会报告 `already_registered`，更名不能增加采样次数。跨 split 重复被拒绝，尤其禁止通过重新注册将 test 转为 train。本工具不提供隐式改划分命令；如研究设计必须改变，需要单独、明确授权的新研究方案，并承认原测试已被使用。

注册先准备临时目录、核验源字节，再安装工况并原子更新 registry；失败回滚本次新目录。已存在目录和版本不覆盖。不要同时运行多个修改 registry 的命令。

## 元数据与适用性

metadata 包含用户要求的 ID、名称、类型、源路径、速度/附着及其 profile、LTARG 原始数值、起止 station、车辆 ID/hash、I/O hash、参考 hash、物理签名、两个原始文件 hash、split、enabled、validation_status、时间、notes、extra_metadata。

速度及 μ 由原生数值项提取，非单一恒定情况写 null/custom，不能用数据集标题代替真实物理值。`scenario_type` 是用户声明的研究分类，`type_verification` 明确保留其来源；当前六源的双移线由此前真实来源与参考表核验，不声称程序可仅凭名称识别任意正弦、稳态圆周或加减速工况。训练适用性依据实际参考表、物理命令、车辆/I/O 和求解器验收，不依据名称。

分层状态包括：可存储、文件完整、车辆/I/O 兼容、有效横向参考、当前 task 兼容、真实求解器通过。无参考轨迹、不同 I/O 或不同车辆可以存档，但标记 blocked、不导出训练。与既有参考表不同的工况不因名称被拒绝；需核验有限、递增 station 的 SPLINE_FLAT LTARG 和两套真实基线。

目前支持在库中保存所有列出的 scenario_type；当前 `lateral_ltarg_v1` **尚不启用变速或分段附着工况**，这些将以 custom profile/blocked 保存，须补充专门解析和验收后用独立 task_profile 开放。没有有效 LTARG 的转向激励、纯纵向任务也不自动用于横向 RL。不能将可存储等同于已支持训练。

没有写死训练源数量、速度列表或 120 m。当前 C++ 依据参考终点停止，原语义未更改；150 m 等新长度需有实际有效参考、终点覆盖和真实双基线验收后才可启用。单元测试以明确标记的解析器 fixture 验证了 150 m 和 50 个训练源；这些不是已生成或已仿真的真实工况。

## 路径、版本与泄漏防护

registry 和 manifest 使用相对库根路径；CLI `--root` 可配置库位置，读取 manifest 时可用环境变量 `CARSIM_DATASET_ROOT` 指向完整库副本。原生 Simfile 中的 INPUT 保留原字节，包括其历史绝对路径；**不要绕过 manifest 直接运行库内存档 Simfile**。适配器以 metadata 中指定、哈希核验的本地 Parsfile 为准，经现有 snapshot_scenario 重定向私有运行 INPUT。目录迁移单元测试已覆盖原 INPUT 路径失效的情况。PROGDIR、DATADIR 等本机 CarSim 外部依赖仍需真实存在，并非跨主机独立求解器包。

每次 export 产生新版本，旧版本拒绝覆盖；dataset_hash 覆盖划分、有序 ID、完整元数据及来源哈希，但不覆盖可重定位的 dataset_root。manifest 内嵌工况记录，读取时不查询可变 registry。因此新增工况不会改变正在运行或历史版本的训练集合。

## 新增原生开发验证工况

本机安装了 CarSim 2024.1。安装包提供 COM 手册，当前 Windows 的本机和 32 位兼容注册表视图均未发现 `CarSim.Application`。数据注册表中仍是原六条记录。需要先在 Browser 导出三个新工况的原生文件。

1. 打开原实验数据库。在 `CarSim Run Control / Baseline / * * Quick Start Guide Example` 复制三条独立的 Run Control，分别命名为 62.5 km/h、77.5 km/h 和 70 km/h 低附着开发工况。源记录是 `Runs/Run_6cb07365-85a3-4a3b-95f9-c5c844687601.par`，链接 `Procedures / steer001 / * FCM` 与 `Road: 3D Surface (All Properties) / 1200 m, One Lane, FCM#001 / Straight`。
2. 复制 `steer001` 为三条 Procedure，分别把常速目标设为 62.5、77.5、70 km/h，并将新 Run Control 链接到对应副本。70 km/h 变体同时复制关联的 Road 和 `Road: Friction Map, S-L Grid / Constant: 0.8 / Constant`，设新 Friction Map 为 0.7，将其链接到新 Road，再将新 Road 链接到 70 km/h 变体。两个变速工况的摩擦系数保持 0.8。
3. 核对新 Run Control 仍引用原车辆、轮胎、原 120 m 双移线 `LTARG_TABLE SPLINE_FLAT`、原 `DRL-MPC / * FCM` 导出配置及两路 Replace/deg 前轮转角输入 `IMP_STEER_L1`、`IMP_STEER_R1`。
4. 在对应 Run Control 中生成 Solver 输入文件。每次生成后，从当前 `simfile.sim` 的 `INPUT` 查找实际对应的 `Run_all.par`，把两个原生文件复制到单独目录，再生成下一个工况。检查可见的 `SPEED_TARGET_CONSTANT`、`MU_ROAD_CONSTANT`、`PORTS_IMP 1,2` 和 `PORTS_EXP 1,20`。使用 `add --parsfile` 显式绑定同一次导出的文件对，允许保留 Simfile 的原始字节，即使其 `INPUT` 仍指向 Browser 当前位置。

```powershell
python python/dataset_manager.py add --simfile '<Browser导出>/simfile.sim' --parsfile '<同一次导出>/Run_all.par' --split validation --type double_lane_change
python python/dataset_manager.py preflight --scenario-id cs_实际ID --out runs/dev_preflight_新目录
python python/dataset_manager.py accept --scenario-id cs_实际ID --baseline-proof runs/dev_preflight_新目录/preflight/baseline_proof.json
# 每个工况分别注册和验收，然后将三个已验收 ID 填到下列命令中。
python python/dataset_manager.py export --version dataset_v3_all6_dev --parent-all6 datasets/carsim/manifests/dataset_v2_all6_train.json --validation-id cs_625 --validation-id cs_775 --validation-id cs_70_low
```

`dataset_v3_all6_dev` 保留原六工况有序训练清单，附加恰好三个已通过原生验收的开发工况。导出核对物理签名、原车辆/I/O/LTARG 哈希、原始输入文件及基线证据，只写新版本清单。模型回放前，用真实 CarSim 固定 Strong、Neutral、Weak 针对新工况运行并验收。选择邻近已有工况的标定锚点时，速度差以 10 km/h、摩擦差以 0.1 为单位计算平方距离，等距时优先低附着，其次优先较高速。这是有基线标定的跨工况开发验证。各历史模型保留自身的观测、动作映射和执行限速。奖励只按新工况 Neutral 更新同口径参考值，回放阶段不更新策略。

```powershell
python python/development_validation.py freeze --manifest datasets/carsim/manifests/dataset_v3_all6_dev.json --study '<已保留训练>/study_lock.json' --controller '<该锁对应的Release控制器>' --out runs/dev_calibration_新目录
python python/development_validation.py plan --calibration runs/dev_calibration_新目录/calibration_lock.json --cohort original3000 '<原v2训练>/study_lock.json' '<原桥接可执行文件>' --cohort fast600 '<快速600训练>/study_lock.json' '<同版本桥接可执行文件>' --cohort v3_3000 '<v3训练>/study_lock.json' '<v3桥接可执行文件>' --cohort v4_3000 '<v4训练>/study_lock.json' '<v4桥接可执行文件>' --out runs/dev_plan_新目录
python python/development_validation.py evaluate --plan runs/dev_plan_新目录/protocol.json --out runs/dev_replay_新目录
```

历史长组取 600、1,800、3,000 附近的同预算检查点，短组取 100、300、600 附近的检查点。新长组可用 `--periodic 组名` 评价 600、1,200、1,800、2,400、3,000。独立 `checkpoint_metrics.csv` 记录全部真实回放，`selection.json` 对每个算法保留一个覆盖三个工况的共享 best 及 final。安全完赛门槛优先，其后比较最差分段归一化 Peak/MAE、六项主横向指标的平均、航向 RMSE 与转向速率。无合格检查点时 best 为空。历史模型结果标为回顾性开发验证，训练仍使用原锁和原六工况。

train.py 继续接受旧的三列表 JSON，也接受版本 manifest。新版本训练记录 dataset_version/hash、各 split IDs/signatures、随机种子、采样规则、控制器配置链 SHA256、训练配置 SHA256。每次运行再次复制私有工况、控制配置和原始 manifest，历史旧接口及模型不变。formal_compare.py 的版本化输入也保留版本/hash，不再降级成丢失版本的路径列表。

训练只把 train 传给环境，validation 只被确定性验证器读取，test 不进入采样池、Replay Buffer、周期验证或选模。test 的原生文件完整性校验不等于对其运行策略评价。本轮不评价预留 test。

## 采样与真实样本统计

第一版仅支持 `uniform_episode_v1`，由 Gym 环境局部 RNG 在 episode 边界选工况，关闭旧 Bridge/Solver，再启动新进程。保留原 `integers(N)` 调用与顺序。weighted_episode、balanced_decisions 暂未实现，明确拒绝未知规则，不能静默改变历史 seed。

工况越长可能得到越多 decision；等概率 episode 不等于相同样本比例，各算法有限步数内的采样计数也未被人为配平。每个真实 decision 才增加样本数。完整回合、部分预算截断回合分别计数；末尾无 step 的自动 reset 不计入经验回合。QP 是当前决策块失败数，逐块求和。回报采用实际桥接 reward。

```powershell
python python/dataset_manager.py summary --manifest datasets/carsim/manifests/dataset_v1.json --run 'runs/实际算法目录/实际训练子目录' --out datasets/carsim/reports/实际新统计目录
# 可重复 --run 汇总相同 dataset_hash 的不同算法/种子；不能重复传同一 run。
```

输出 dataset_summary.csv、dataset_manifest.json、dataset_statistics.json、dataset_table.md/png/pdf 和训练后的 decision_exposure 图；按速度、附着、参考类型、速度模式、split、工况类型分组。训练前 episode/decision 为 null/待统计。样本来自 manifest 中真实 exposure_by_scenario；每回合明细在 solver_train/episode_outcomes.jsonl，源采样序列在 episode_scenarios.jsonl。不同版本日志或样本总数不符会被拒绝。

`mean_episode_return` 按所有有样本的回合求均值，包含预算结束的部分回合；它不是仅完整回合的平均回报。完整训练回报曲线另从 Monitor 的实际完整回合日志生成。指定完成的联合选模 run 时，summary 同时输出逐算法周期验证、最佳合法/final 指标、模型锁、训练曲线和双误差图，不会重新选模或运行 test。

训练与实际验收结果见 [RESEARCH_RESULTS.md](RESEARCH_RESULTS.md)。


当前只保留15个Python根模块。训练、验证、报告分别使用 train.py、evaluate_dual.py、report.py；dataset_manager 管理工况及精确配置恢复。工况注册仍不要求修改训练核心，train/validation/test及不可变版本语义不变。未来变速/分段附着等类型仍需独立任务验收，不能因删去诊断脚本便声称已支持训练。多工况训练可增加 --action-profile 指定动作空间；不改dataset_v1，也不将验证集移入训练。

## 六工况独立研究版本

`dataset_v2_all6_train` 通过 `dataset_manager.py release-all6-study --parent datasets/carsim/manifests/dataset_v1.json` 派生。它沿用六个原生工况记录及文件哈希，新增逐工况 `original_split`、`study_split`、物理签名、源 SHA256 和用途变更原因。本版本的有效划分由 `study_assignments` 决定。65／75 km/h 的 μ=0.8 工况和原先预留的 70 km/h、μ=0.6 进入本研究的 train。registry 和 v1 的原始划分及摘要仍可逐字节验证。

新研究使用 `shuffled_complete_case_blocks_v1`。局部 RNG 用种子 42 预先生成 500 个区组，每组六种工况各出现一次。算法间共用排程规则，经验池分开。未完赛的尝试记录真实交互并重试当次工况，完成配额后停止。v2 训练版本的 validation 和 test 为空。v3 开发清单另行登记物理签名不同的真实开发工况。
