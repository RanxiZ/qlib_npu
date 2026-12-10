# ALSTM 原生配对 v2

采用冻结原始数据的首个真实批次和共同初始参数，在每个主机独立构造第 0 层第 1 步与第 1 层第 19 步的六个受控输入。CPU 重建只用于得到可比操作数。误差参考采用实际 A100 CUDA fused cell。零参数更新。

本版 NPU 入口增加 MSPEC-07 拆分偏置及门控点算术，作用域为已经物化的投影；成熟 ATen 和共享 cell 冻结实现作对照。逐条确认旧两组操作数和两臂完整输出 SHA 不变，再采集三臂一致的 FP32 shape/stride、32 个冻结坐标及完整指纹。A100 入口只采集 CUDA ATen fused forward/backward，可复用同一份压缩回执比较后续 CANNBot 修正版。cuDNN 整段及实际 ALSTM 序列均为 UNKNOWN。

A100 技术方案已批准。A100 SSH 未配置，统一 FIFO 实际部署只验证到 HiDeVLab。必须先在原机通过正常流程确认 /workspace/.model_device_queue/v1/run.py 部署及 checksum、GPU 2 实际 UUID、进程／内存／算力与统一队列。随后人工复制 a100_copy.sh 的正文在原机运行。脚本包含全部诊断源码，禁止直接执行从队列包中抽出的 Python，不安装队列或修改活动工单。整个设备窗口最多一次，预算 120 秒从实际启动起算。原机只回传 BEGIN、队列日志、PAIR_ZLIB 与 END，不传递设备张量或模型。

比较命令为 python3 compare.py --a100 <原机文本回执> --npu npu.log。修正版使用相同契约，另传 --revised <950PR-回执>。比较拒绝缺少成功释放、污染、kernel 身份失败或任一完整输入/上游梯度/布局不相符的参考。每项样本输出报告 32 点最大误差、MAE、RMS、相对 RMS、P99。只有完整指纹相同才能认定全量差为零。

MSPEC07-SharedCell-TrainOnly 仍是条件候选，本轮无完整 qrun 授权。修正版到达并确认 A100 正向数值证据后，复用 ../train_step.py 验证真实相邻两批、完整梯度与 Adam，独占重测有效的整步及端到端预案。接收共享 GRU 的算术规范和原始 CUDA 方法，ALSTM 不另建同类算术归因。

发布 ALSTM-NativePairV2-519377aa4e89。已接收记录见 received_events.json。前轮 ALSTM-CompatibilitySystem-04b890b53fbf 已收到 GRU、Transformer 回执。本轮新事件待接收。GRU 共享规范与原版队列校验复用，避免新起私有队列或重复辨识。

原机手工回执已确认共用 FIFO 缺失，status=2，设备采集未开始，预算余 1 次。已准备仅安装并盘点的 a100_fifo_install_only.sh，采用共用源码同一 SHA，不覆盖不同的现有入口。950PR ALSTM 工单 2 位于待执行队首，Transformer 工单 1 持有租约。截至 20:03:53。交接 ALSTM-A100FIFOBlocked-bb03a6c2254e。

成功回执已核验，覆盖先前队列阻断状态。A100 一次额度已用，GPU 2 租约释放，实际任务 24.398 秒。950PR 工单 2 无报告争用，等待 768.169 秒，任务 25.064 秒。两组 CUDA fused 单步已配对。共享 y RMS 为 2.504e-8、2.007e-8，成熟 ATen 为 8.146e-9、4.295e-9。本轮不晋级整训。完整抽样统计见 a100_status.json，实际同步 cell 耗时见 npu_summary.json。交接 ALSTM-NativePairVerified-4a308f75252b 已发布，待接收。
