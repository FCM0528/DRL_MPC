# C++ MPC 控制时域核验

- `LateralMpc::precompute` 使用 Np+1 个预测状态、Np 阶灵敏度和 Nc 个控制增量。控制时域结束后，预测保持最后一拍转向命令。
- QP 的梯度与增量向量长度为 Nc，Hessian 为 Nc×Nc。约束算子为 2Nc×Nc，前 Nc 行累计增量得到转向角，后 Nc 行约束单步增量。
- Warm start 储存 Nc 个转向命令并向前滚动一步。改变 Np 保留该序列，跨 Nc 的控制器拒绝复用该序列。Bridge 在每个 episode 初始化 Nc。
- CTest 覆盖全部 Nc=5…13、Np 从 20 变到 56、预测状态有效性、末拍保持与不匹配 warm start。闭环 QP 证据见扫描和基线 CSV。
