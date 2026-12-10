# NativeAct-V2 完整序列后续裁决

## 已冻结成果

正式底座保留 MSPEC-07。优先精度研究分支为 MSPEC07-SharedCell-TrainOnly-NativeAct-V2，recorder 43e7eccac3c04efc986f3a843ebaaf1a。四至八位使用 Decimal ROUND_DOWN，全部业务 16/12/8/8/8，新增一项五位含费超额收益均值，无退化。第一阶段 7/8，训练 MSE 13/13、验证 MSE 12/13、四项信号 4/4，实际 13 轮、最佳零基 epoch 2。端到端 279.15 秒，单次 A100/950PR 比值 1.47676。FIFO 工单 55 正常退出和释放，排队 62.748 秒。精度及稳定性联合验收未完成。[完整评分](qrun/scores.json) · [执行回执](qrun/fifo.log)

HiDeVLab 同一主机只读冻结 93 个文件。校验了源码、release、自然最佳模型、预测、信号、回测、日志及运行回执。原机只将最佳模型写盘。候选入口逐轮记录原评估返回的聚合量，epoch 12 逐批预测、逐批损失、末轮权重和优化器状态未留存。A0 日志值 1.040233 的记录精度足以确定四位目标区间 [1.0402, 1.0403)。候选验证值 1.0401931122226562，距下界 0.0000068877773438。权重、评估前向、MSE 归约的各自贡献均为 UNKNOWN。[冻结清单及哈希](qrun/freeze.json) · [记录入口](qrun/run.py)

## 可复用证据

GRU GPU 5 工单 2 在 Popen 时退出，三路子进程未启动。已有 GRU 训练证据支持分解投影、有效梯度及核的观测方法。其第 0 层输入宽 20 且无原始输入 dX，ALSTM 两层宽 64，且第 0 层 dX 回传外部 Linear/Tanh。GRU 特定投影许可与归约结论保持原适用范围。ALSTM MSPEC-10 的两个分解 dW 事件有 TensorOp 与 split-K，事件缺少层归属，原生内部 G 未留存。ALSTM NativeAct-V2 训练将两组 bias 交给单步 cell，原有展开将 bias 放入两次 Linear；当前候选的训练/评估阶段作用域已由工单 55 实测。原生 cuDNN 的 bias 组织、状态传递和跨时间步梯度归约仍待确认。[GRU 工单证据](../../../../../gru_phase2/runs/AlignedGRUCell/cannbot_native/native_act_v2/cross_ab/a100_ticket2_incident.json) · [ALSTM MSPEC-10](../../../MSPEC-10/report.md)

复核 ALSTM 专属机制。历史最终 Linear dW 兼容组件缺少正式 A0 同输入与同上游的配对。C-Pilot 使用不同 TF32 协议和 Adam 写回。外部 Linear 的 32 点原生差异已量化，已有 Mm(0) 改善局部 RMS 后全量信号仍未过关。Tanh 无严格匹配的实际 P。Attention 时间优先布局原型的受测加权和逐值相同，现有生产归档缺少可归因的对照。当前没有新依据改动上述组件。[历史兼容复核](../../report.md) · [外部计算配对](../../../MSPEC-13/paired.json) · [生产算术报告](../../../Production-mechanism/report.md)

## 限定诊断申请

若 GRU 完成的三路结果仍无法覆盖 ALSTM 两层 64 维输入及实际 dX，申请一次 ALSTM A100 GPU 2 诊断。范围为共同初态、真实首批 800×20、0 次参数更新、最长设备租约 180 秒。通过共享 FIFO 检查物理 UUID、任务进程、PID、内存、利用率和独占租约。仅人工回传紧凑数值与指纹，全量产物留原机。

1. A 采用冻结 ALSTM 原生 cuDNN 双层路径。从原始 Loss 获取完整顶层序列上游 U，冻结实际外部 Linear/Tanh 生成的 X、完整参数、初始隐藏态和 U。实际 ALSTM 不消费独立最终隐藏态输出。
2. B 使用现有两层带偏置分解路径。C 使用无偏置投影后由 ATen CUDA fused cell 计算门控和双偏置，作为 NativeAct-V2 组织的本机对照。三臂各自采用同一 X、权重、初始隐藏态和 U，验证指纹及梯度作用域。
3. 比较完整顶层序列、dX、逐层 dW_ih 与 dW_hh、两组 db 及 dX 对外部 Linear 的有效反传。分解臂另外保留逐时间步状态、可观察的投影形状与分派；原生内部状态及归约若不可见则标记 UNKNOWN。固定 U 的 VJP 比较纳入各臂实际保存状态。
4. 只有可观察证据支持明确的投影、偏置组织或跨步反向修复时，才在 NativeAct-V2 分支接入唯一有依据的计算变更，并进行 NPU 独占的两批真实更新验证。若差异只能观察到完整层边界且无法区分实现选择，保留机制 UNKNOWN。需要完整 qrun 时另行申请。

本轮执行了原机归档和只读复核。新增设备计算、整步验证、修复源码和完整 qrun 均为 0。
