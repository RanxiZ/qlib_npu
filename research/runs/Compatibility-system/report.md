# ALSTM 完整计算恢复与共享 GRU 验证

正式参考 6a6385578a6b46b69c3ddfed80dcbd58，完整墙钟上限 418.008 秒。MSPEC-07 为研究主底座，第一阶段 7/8。MSPEC-16 完整轨迹保留。独占新规则下达后，本专项未启动设备任务。

## 历史体系核验

已检查本地两代 ALSTM 工程、冻结包、HiDeVLab 11 月 3 日备份、11 月 4 日接入、独立分支检出及当前归档。恢复了可辨识的完整 NPU 体系和对应源码。现有证据范围内，尚未找到一套已对当前 A0 验证两层完整前反向、连续更新及全部 Adam 状态的历史实现。

|历史实现|已验证证据|适用范围|
|---|---|---|
|11 月 ALSTM_NPU.py 与集成版|保留两层 H64 的 npu_rnn 展开。10 组 CPU 同权重前向、输入及参数梯度、更新对照通过。完整 NPU 基准 308.320 秒，12 轮、最佳 epoch 1。独立分支核验的模块与 npu_rnn 指纹匹配现有生产底座。|历史完整运行未固定 seed，校验参考为 CPU。|
|旧全局 Ascend C GRU 补丁|三个原脚本均已定位并核对哈希。原实现提供单层权重及偏置梯度。|单层、反向缺 dX。部分注入会把 ALSTM 层数改为 1，无法复用为当前训练实现。|
|Protocol B 原生设备路径|共同初态、自然 13 轮、最佳 epoch 2，NPU 墙钟 349.277 秒。|关 TF32 的 B-A100 为 22/21/20/19/18，对当前 A0 为 16/11/8/8/8。|
|candidate01 最终 Linear dW 归约|冻结包可复原，隔离修改最终 Linear 权重梯度。|历史协议已有完整训练。当前 A0 同上游的归约复现仍 UNKNOWN。|
|C-Pilot 写回|恢复 8 步诊断、两侧续跑与完整业务证据。A100 step 3 的恢复覆盖 15 组参数，NPU 独立复现 368.203 秒。|各侧自身重启一致。历史双端关闭 TF32 并修改 Adam 写回，正式 A0 使用原生 Adam。|
|GRU 完整展开与成熟融合|恢复 TSPEC-02、MSPEC-17 和 SSPEC-01；前两者各有完整训练。|完整自动微分和两层结构得到验证。对冻结 A0 的逐步完整状态等价仍 UNKNOWN。|

前一轮恢复的业务原值和协议身份继续有效。 [11 月集成回执](historical_1104_receipt.log) · [旧源定位](historical_legacy_source.log) · [全局补丁范围](legacy_patch_scope.log) · [Protocol B 复评分](../CANNBot-recovery/historical_scores.json)

## 共享 GRU 整网接入

在独立驱动中接入共享 Ascend C，保留 MSPEC-07 的第 0 层输入投影 HF32 范围和其余投影设置。成熟 ATen 对照采用相同无偏置投影，双偏置进入 cell。两类融合臂与原生臂从同一初态起步，处理真实相邻两个 800 样本批次，各自延续 Adam 状态。验证外部 Linear/Tanh、两层 20 步、Attention、读出、Loss、裁剪前后、15 组梯度和参数、Adam m/v/step 及 CPU/NPU RNG。三臂 step 正确递增，两步 RNG 相同。生产优化器更新 0 次。

|共享 Ascend C 对 MSPEC-07|第 1 步|第 2 步|
|---|---:|---:|
|预测 RMS|2.158e-8|2.167e-8|
|层 0 隐藏序列 RMS|3.299e-8|7.195e-8|
|层 1 隐藏序列 RMS|3.548e-8|4.470e-8|
|层 0 输入梯度 RMS|1.052e-12|1.055e-12|
|外部 Linear 权重梯度 RMS|3.618e-10|3.091e-10|
|全参数裁剪前／后梯度最大差|1.863e-8／1.863e-8|1.490e-8／1.490e-8|
|Adam m／v 最大差|1.863e-9／8.527e-13|1.513e-9／1.137e-12|
|参数写回最大差|1.267e-6|1.274e-6|

原生 Loss 为 1.0192513076698495、0.9932701567779351，原型为 1.0192513065528164、0.9932701565086055。两步参数发生可测分离。真实第二步五次轮换同步采样的 MSPEC-07／成熟 ATen／共享 Ascend C 中位计时为 **15.72／11.41／7.69 ms**。启动快照存在外部 PID 169955，无法确认每个计时片段独占，全部标为受争用的研究观测。正式性能须独占重测。已核对 Transformer 的 ops-perf-optimize 4.1.0 实例，本轮为复用已编译共享源码的手工接入，自动生成和自动调优次数为 0。 [整步驱动](train_step.py) · [逐项误差和指纹](system_step_result.json) · [回执](device_receipt.log)

## A100 数值方向和修复入口

已复用 GRU 新回执。CUDA ATen fused 前反向的六项输入指纹在三个受控形状均匹配。B800 的 32 个预置坐标上，成熟 NPU／共享原型对 CUDA 的 RMS 分别为 y 2.063e-8／3.301e-8、dI 7.413e-10／1.421e-9、dG 3.205e-10／6.162e-10、dH 9.313e-10／9.313e-10、db_input 7.945e-8／1.079e-7、db_recurrent 4.855e-8／6.714e-8。最大值、MAE、RMS、相对 RMS、P99 和完整指纹在原始比较中。全量指纹不同，全量误差 UNKNOWN。

三形状候选态 n 抽查 18 点中 13 点不同，循环候选加偏置抽查 21 点全部相等。已定位到候选态保存边界，现有回执尚不能分开 reset、候选乘加和 tanh 的贡献。已实施共享 cell 的整网接入；未用猜测改写其门算术。 [原生比较](../../../gru_phase2/runs/AlignedGRUCell/a100_comparison.jsonl) · [GRU 裁决](../../../gru_phase2/runs/AlignedGRUCell/a100_pair_decision.md)

ALSTM 已在 950PR 完成两组可独立重建的 FP32 配对输入，取共初态首批的第 0 层 step 1 和第 1 层 step 19。两端使用本机原始批与初始参数重建投影、前态、双偏置及 Loss 上游。CPU 用于构造共同输入，误差以实际 CUDA 输出比较。已准备一次限定 A100 申请，使用原生保存的 r 和候选循环项区分候选乘加和 tanh。ALSTM 专属 A100 误差及 A0 cuDNN 整段匹配仍为 UNKNOWN。 [限定申请](a100_request.md) · [950PR 配对回执](native_pair_npu.log) · [配对脚本](compare_native.py)

## 第一阶段与候选

MSPEC-07 epoch 12 验证日志 1.040191，A0 为 1.040233。按日志精度保守范围，候选距四位区间下界 1.0402 为 8.5e-6 至 9.5e-6，结论 FAIL。验证批形、掩码、加权 MSE 公式和批均值一致。归档仅保留自然最佳 checkpoint 和生产测试预测，缺最后一轮参数及逐批验证输出，无法在训练状态、评估前向与设备归约之间归因。MSPEC-16 原生生产固定权重信号 3/4，Mm(0) 已关闭。 [阶段证据](../Stage1-last-gap/route_a.json)

唯一条件候选为 **MSPEC07-SharedCell-TrainOnly**。保持原验证、选模及生产推理，只替换训练两层 cell，保留本次 ALSTM 投影范围。先取得受控 A100 回执并按定位修复，再重验两层、连续更新及独占耗时，满足数值和性能条件后另申一次 qrun。每个任务按统一 FIFO 排队，锁内再核对实际 PID、算力和显存占用，运行期检查争用，排队和执行分别计时。完整 qrun、全量预测、回测和新增 A100 计算为 0。

GRU 后续 B800 边界回执显示，950PR 辅助核完整复现原型的 51200 个保存状态。固定 r 时，FMA 与原型 n 完全一致，拆分乘加仅 48712/51200 命中；这确立了当前原型内部算术，尚未确立对应 CUDA 规则。GRU 可继续用共同控制输入定位；ALSTM 的两组独立重建见证用于验证适用范围。 [最新边界裁决](../../../gru_phase2/runs/AlignedGRUCell/candidate_n/decision.md)

四工程独占规则已持久化。ALSTM 复用共享 FIFO 入口，本专项不创建平行队列。目标主机部署与统一锁需在获批运行前确认。 [共享入口](../../../_handoff/device_queue/run.py)

## 交接状态

本轮发布 ALSTM-CompatibilitySystem-04b890b53fbf。处理事件见 [接收列表](received_events.json)。前轮已收到 ALSTM-CompatibilityRecovery-0be9c09f3d29__GRU.json, ALSTM-CompatibilityRecovery-0be9c09f3d29__TCN.json, ALSTM-CompatibilityRecovery-0be9c09f3d29__Transformer.json。本轮对方回执 尚无，待接收。采用 GRU 同操作数结果、TCN 的设备污染裁决及 Transformer 的完整性能边界，避免重跑同一共享验证。
