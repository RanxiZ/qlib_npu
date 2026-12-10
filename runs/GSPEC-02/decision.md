情况 D：C 对 A0 为 9/4/2/2/2，六位无新增；相对 D 丢失 Rank ICIR 四位及含费均值五位。两项 std 靠近 A0，收益等抵消关系减弱。停止以贴近 FP64 为理由的候选晋级。

E 的 FP32 带偏置 linear：第零层输入 [B,20,20]×[192,20] 转置，第一层输入 [B,20,64]×[192,64] 转置；两层循环各 20 次 [B,64]×[192,64] 转置。独立偏置、reset-after 及 FP32 隐藏态语义在源码层与 NPU 一致。JointProjection 在每层的作用域内允许 HF32，trace 保存 MatMulV3/Addmm 的聚合计数；未绑定四处输入转换。E 的回执核实首尾及 TF32 许可，未回传内核名或输入转换。RSPEC 是 800 训练批；P2-hidden 含关闭 TF32 的探针与 FP64 内核，不能用作 E 四处的归属。

仅申请 GPU5 E 的首批 800 和尾批 407，逐值匹配原 E，对四个投影的 CUDA 内核做作用域归属并报告同操作数 FP64 残差。若内核明确显示某类投影乘法类型不同且两形状支持可解释的选择，再与 950PR 对应算子有效路径及独立验证面板核对。若符号不透明或仅 RMS 有差异则不晋级；累加树、内部转换及 cuDNN 仍 UNKNOWN。无修复代码、设备候选、全量重放或训练。

## E 投影回执及 950PR 业务裁决

固定权重情况 B：仅关闭 L0 输入 HF32 许可，全部/信号/回测四至八位 [[10, 8, 4, 2, 2], [4, 3, 2, 0, 0], [6, 5, 2, 2, 2]]；新增及退化 {6: [['added', 'IC'], ['added', 'Rank IC']], 5: [['added', 'ICIR'], ['lost', '1day.excess_return_with_cost.mean'], ['added', '1day.excess_return_with_cost.std'], ['added', '1day.excess_return_without_cost.mean'], ['added', '1day.excess_return_without_cost.std']]}。保留推理候选；完整训练须另行申请，优先同一机制贯穿训练及推理。原生转换和累加精确规则未知。

[mixed.log](mixed.log) [逐项评分](mixed_scores.json)
