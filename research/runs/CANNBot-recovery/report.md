# ALSTM CANNBot｜第一阶段与历史兼容恢复

第一阶段独立验收仍为 **7/8**。MSPEC-07 保留主底座，MSPEC-16 保留完整训练轨迹，MSPEC-09 保留独立业务成果。冻结 A100 recorder 6a6385578a6b46b69c3ddfed80dcbd58，seed 20261123，正式端到端上限 418.008 秒。

## 路线 A

复用了 AlignedLinear-01 的完整固定权重运行。仅替换 MSPEC-16 生产推理的 net.fc_in 为逐调用 aclnnMm(0) 与独立 FP32 bias。261207 个样本、871 日，墙钟 23.66 秒，预测含取回和落盘 0.18844 秒。原生 32 点 RMS 从 3.7563e-8 降至 1.6238e-8，属于局部同操作数证据。

|信号|原始值|四至八位 ROUND_DOWN|
|---|---:|---|
|IC|0.041810259707778206|通过／失败／失败／失败／失败|
|ICIR|0.3227779794458518|通过／失败／失败／失败／失败|
|Rank IC|0.051100446712659536|失败／失败／失败／失败／失败|
|Rank ICIR|0.41719803656408777|通过／失败／失败／失败／失败|

四至八位信号通过数 3/0/0/0/0。Rank IC 距四位区间上界 4.46712659536e-7，较完整原生推理缩小 21.97%。保留结果，关闭该组合。独立 qrun 门槛是四信号全部通过，本轮触发次数为 0。[原始全量结果](../AlignedLinear-01/report.md)

## 路线 B

Protocol B 的 20/22 六位对应 A100 recorder f83ed174bff7472e940e4a321b2b05ae 和 NPU recorder a4138b480c914bb08f14e380b2124d23。A100 在物理 GPU 2，MatMul TF32 及 cuDNN TF32 关闭，CUBLAS override=0。NPU MatMul HF32 关闭、Conv HF32 开启，使用原生分解路径。当前冻结 A0 的 A100 两项 TF32 均开启，CUBLAS override=1。双方研究运行从共同初态 2f5d7fa4… 独立训练，采样序列有指纹核验，均自然训练 13 轮、最佳 epoch 2。恢复的 NPU 启动源码与原机 run.py SHA256 一致，A100 历史粘贴脚本展开后是同一份启动模板。A100 与 NPU 历史墙钟为 419.598 和 349.277 秒，属于该协议单次运行。[协议与原值](../../../alstm/runs/ALSTM-PROTOCOL-02/joint.json) · [采样与时间](../../../alstm/runs/ALSTM-PROTOCOL-02/order_audit.json) · [恢复源码](protocol_b_run.py)

|独立 NPU 运行|对应历史参考，全部 22 项四至八位|现 A0，全部 22 项四至八位|NPU 墙钟|
|---|---|---|---:|
|Protocol B|22/21/20/19/18|16/11/8/8/8|349.277 s|
|candidate01|22/21/20/19/18|16/11/8/8/8|349.030 s|
|C-Pilot|22/21/20/20/19|16/11/8/8/8|378.445 s|
|C-Pilot NPU 复现，对首跑 C-A100|22/21/20/20/19|16/11/8/8/8|368.203 s|

C-Pilot 的历史参考是同样使用补偿写回的 A100 recorder 727046af371f4e70a35a406b1ed54058。Protocol B 六位 20/22 在自身协议下复算成立，对现 A0 为 8/22。各组未舍入原值、通过集合和区间距离已逐项归档。candidate01 与 C-Pilot 首跑计时有外部 PID，C-Pilot 复现仅为一次无外部 PID 的性能观测。历史 Protocol B 的 32 个 A100 recorder 指标相同，设备占用 PID 与 worker 的对应关系仍未证实。[原值与评分](historical_scores.json) · [历史稳定档案](../../../alstm/baselines/a100_B_archive_audit.json)

本轮按 recorder 恢复 Protocol B 的 NPU 13 轮六位日志。对当前 A0 按保守区间判定，训练/验证四位为 13/13、12/13，最大日志差分别为 1.0e-5、4.1e-5。七、八位每条均 UNKNOWN，历史 B-A100 逐轮原始 MSE 和可用逐轮日志尚未定位，B 对 B 的逐轮精度为 UNKNOWN。共同初态、自然轮次及未舍入业务值可核验。[历史日志摘要](protocol_b_training.log)

### 已定位实现及复用范围

- Protocol B 原生运行、candidate01 最终 Linear 权重梯度归约以及 C-Pilot Adam 补偿均有源码。candidate01 的源码和配置在冻结 tar 中，C-Pilot 保持原 GRU，在参数写回修改舍入。两者相对当前 A0 未解决第一阶段缺口，保留机制和历史轨迹供研究。[candidate01 冻结包](../candidate01_frozen.tar.gz) · [C-Pilot 启动源码](../C-Pilot/launcher/cpilot.py)
- 恢复 A100 第一层 GRU FP64 固定权重对照和 C-Pilot 双端 CPU FP64 读出。前者预测 4.572 秒、回测 48.862 秒，仅含固定权重阶段。后者可复用为区分训练权重与终端读出误差的数学对照。历史 FP32 替代读出降低了预测 RMS，却扩大两项排名信号残差，保留原读出。[第一层 FP64 实现](../common/lower_full_executed_kernel.py) · [读出复盘](../C-Pilot/representation.md)
- 共同分组方案已恢复证据和实现入口。GRU 256 样本 CUDA 前向成本为原来的 21.6～22.4 倍，适合数值对照。ALSTM 保留整段 20 步序列用于时间维 Attention，无法用 GRU 末态替代。现有 SSPEC-01 图仍保留逐步矩阵乘，未有整段融合性能依据。[共同分组](../../../gru_phase2/runs/CommonGrouping/candidate_review.md) · [SSPEC-01](../SSPEC-01/report.md)
- 成熟融合 cell 已在 TSPEC-02 和 MSPEC-17 有完整训练历史。TSPEC-02 墙钟 326.320 秒，MSPEC-17 为 413.740 秒，二者对现 A0 均为训练 MSE 四位 13/13、验证 MSE 12/13、13 轮、最佳 epoch 2、信号 4/4。现有历史完整、固定权重和诊断归档的范围在统一评分登记表按 recorder 与作用范围分列。[历史登记表](../Truncation-review/scores.json)

## 共享 AlignedGRUCell

新增本地验证脚本，直接调用 GRU 已在 HiDeVLab 编译的 Ascend C 共享库。只读核对 wrapper、Ascend C 源码和实际库指纹。沿用 ALSTM 自身 MatMul HF32 关闭的原生投影许可，整段输入 GEMM、逐步循环 GEMM、双 bias、r/z/n 和 reset-after 保持原定义。外部 Linear/Tanh、Attention 及读出保持原路径。使用共同初态、真实首批两层 800×20×64 输入，以及从原生 ALSTM Loss 提取的固定层输出 U。两层均得到完整 H、dX、dW_ih、dW_hh、db_ih、db_hh。两层各记录 20 个有限的 800×320 FP32 workspace，激活、写回及反向接线使用共享源码。全网络损失梯度覆盖全部 15 组参数，外部 Linear 权重梯度对原生 RMS 差为 3.438e-10，预测 RMS 差 2.338e-8。两个对照进程均在参数更新前退出。首次 ATen 对照日志已保留，其公开 workspace 为 None 导致采集脚本初次退出，处理可选返回后成功。[脚本](shared_cell.py) · [设备回执](aligned_device_receipt.log)

下表为共享 Ascend C 减原生分解的 RMS。同输入同 U，误差包含前向保存状态与反向计算。

|层|H|dX|dW_ih|dW_hh|db_ih|db_hh|
|---|---:|---:|---:|---:|---:|---:|
|0|3.875e-8|7.894e-13|1.403e-10|4.350e-11|1.834e-10|8.284e-11|
|1|3.212e-8|1.454e-12|1.307e-10|6.135e-11|3.290e-10|1.210e-10|

同操作数 CPU FP64 对照的 H RMS，原生→共享分别为 2.738e-8→3.422e-8、1.770e-8→2.824e-8。部分梯度改善，部分扩大。H 相对原生分解最大差分别为 2.980e-7 和 2.086e-7。计时包含投影和 autograd 包装，预热后每臂七次同步采样，以下为分别求得的阶段中位数，单位毫秒。

|层|原生前向／VJP|共享前向／VJP|
|---|---:|---:|
|0|2.942／5.800|1.334／2.033|
|1|2.944／5.863|1.395／2.021|

成熟 ATen 对照使用同一初态、输入和 U，单层前向约 2.50–2.60 ms、VJP 约 3.44–3.55 ms，在另一进程测得。上述均为局部测时，完整 418.008 秒性能及冻结 A100 同操作数方向尚未验证。阶段裁决为保留共享组件研究，暂未取得独立完整训练资格。CANNBot 的自动生成及自动优化工作流本轮未启动，实际运行是复用现有直调库。当前真实成本已显著低于原生分解，优先复用 GRU 的 CUDA 同操作数组见证定位激活、保存状态与写回，再决定是否有值得定向优化的数值机制。[共享实际误差与计时](aligned_cell_result.json) · [成熟 ATen 对照](shared_cell_result.json)

本轮新增全量预测、回测、A100 采集和独立 qrun 均为 0。已执行两种成功的有限 NPU 前反向对照，另保留一次 ATen 工作区采集失败记录。设备验证未改动冻结底座。

## 交接状态

本轮发布 ALSTM-CompatibilityRecovery-0be9c09f3d29。本轮处理事件与 ALSTM 实际回执见 [接收列表](received_events.json)。此前 Mm(0) 事件收到 ALSTM-AlignedLinear01-bfe77a02ae77__TCN.json, ALSTM-AlignedLinear01-bfe77a02ae77__Transformer.json。本轮新事件对方回执 尚无，待接收。实际复用 GRU Ascend C cell，避免重复全量 Mm(0) 和重复研发共享 cell。
