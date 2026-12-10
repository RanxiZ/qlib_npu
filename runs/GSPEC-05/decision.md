情况 C（训练修复决策）。E 确认 L0 前向 SGEMM、dW TensorOp + split-K、db float sum；原生 cuDNN L0 的实际 G、内核归属与转换/累加规则缺失，无法据此改写 NPU 训练反向。申请一次 900 秒内的 B 独立完整运行。

从共同初态按原 JointProjection 训练、训练评估、验证及自然选模。仅最终生产推理启用 MixedProjection，保持 16000/5207 分块。启动前冻结入口；比较具名 checkpoint、逐轮 MSE、完整预测、交易及14项评分。若权重或指标未复现，保留实际结果。D 仍是正式底座。
