# JointProjection-MixedProjection 完整裁决

情况 B。唯一完整 qrun 通过，四至八位 10/7/3/2/2。相比 JointProjection 六位新增 IC，保留两个最大回撤。固定权重 Rank IC 六位收益未延续，两项 std 失去五位但仍优于 JointProjection。有争用的墙钟 447.031 秒，距硬上限 6.110 秒。保留完整候选与原训练权重加 MixedProjection 推理两条已测对照。优先明确训练形成的权重差，可另行决定是否以新 checkpoint 做同权重原规范对照。

15轮，自然最佳 epoch 4（从零计），验证 MSE 0.993045，设备分配峰值 952436736 字节。首批、训练评估、验证、16000 生产批及 5207 尾批的许可见 formal.log。两层循环投影因形状和许可相同合并记录。采样见其他进程，影响未知。完整权重、预测及业务位于 /workspace/gru_alignment/mixed_formal_cebSDd。
