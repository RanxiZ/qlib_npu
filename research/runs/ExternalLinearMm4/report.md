# 外部 Linear 20→64、显式 Mm(4) 与分离 bias

冻结 A100 recorder 6a6385578a6b46b69c3ddfed80dcbd58，seed 20261123。本轮 W/b 与首批输入 SHA256、FP64 参考 SHA256 全部匹配 MSPEC-13。只执行首批前向算子预检，原机日志 STOP_NO_UPDATE，退出码 0。

代码在逐调用 ACLNN 接口传入模式 4，右矩阵沿用原权重的转置 view，随后独立 FP32 加 bias。生产包装只替换模型实例的 net.fc_in.forward。signals.py 和 run.py 均为本地条件分支草稿，尚未部署。预检源码只使用 HiDeVLab 本机数据，A100 见证只在 Mac 上配对。

| 实现 | 对 A100 32 点 RMS | 对 A100 32 点最大差 | 全矩阵 FP64 RMS | 全矩阵 FP64 最大差 | 同步中位 µs |
|---|---:|---:|---:|---:|---:|
| current | 3.756302e-08 | 7.450581e-08 | 4.921616e-08 | 8.85606e-07 | 23.926 |
| 0_view | 1.623816e-08 | 5.960464e-08 | 4.934829e-08 | 7.385082e-07 | 78.3825 |
| 4_view | 4.965356e-08 | 1.192093e-07 | 3.970739e-08 | 4.734521e-07 | 106.505 |
| 0_contiguous | 1.623816e-08 | 5.960464e-08 | 4.934829e-08 | 7.385082e-07 | 86.64 |
| 4_contiguous | 1.623816e-08 | 5.960464e-08 | 4.934829e-08 | 7.385082e-07 | 87.7565 |

当前输入 [800,20,20]，stride [400,20,1]。Mm 左侧为 [16000,20] contiguous ND，stride [20,1]。右侧逻辑 [20,64]，转置 view 的 storage [64,20]、stride [1,20]，连续臂 storage [20,64]、stride [64,1]。四个 ABI 臂的 workspace 查询和执行均返回 0，各用 20,972,032 字节 workspace。完整输出指纹及计时样本见 local_comparison.json。每个臂预热 5 次、同步计时 12 次，计入布局准备、ACLNN wrapper 和 bias add。

当前生产算子 profiler 名称为 aclnnAddmm_MatMulV3Common_MatMulV3。对照及候选使用 aclnnMm_MatMulV3Common_MatMulV3 和 aclnnAdd_AddAiCore_Add 两个事件，右连续臂额外出现 Transpose。内部 tiling key 未取得。4_view 与当前及 0_view 指纹均不同，4_contiguous 与两个模式 0 臂指纹相同。

模式 4 转置 view 使 FP64 RMS 下降约 19.3%，同时使 A100 32 点 RMS 增加约 32.2%。本轮冻结的候选因此未满足原生方向晋级条件。模式 0 的分离 bias 对照在 32 点表现更好，尚无其完整信号或全量跨端误差证据。本轮保持其对照身份。预先采用对既有 32 点 RMS 改善作为原生方向条件，以及每个受测投影低于 1ms 的工程初筛。模式 4 时延通过初筛，原生误差条件独立失败。

全量固定权重预测、回测、独立 qrun 各 0 次。无本轮四项信号成绩或同次八类验收成绩。MSPEC-07 仍为 7/8，MSPEC-16 的训练轨迹与原生生产推理基线分别保留。本轮 600 秒安全上限和 418.008 秒正式上限均未触发运行。

交接已发布 ALSTM-ExternalLinearMm4-bf7ced3fac3d，已读取 TCN CubeMathType 证据并记录 ALSTM 回执。新事件待接收。
