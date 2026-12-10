# GSPEC-10 历史覆盖裁决

情况 E：历史 StateUpdate/probe.py 的 B 已逐字覆盖 n + z * (h - n)，两状态完整20步及一次有效更新缺乏一致方向收益。其参考为CPU FP64、N01投影，未证明CUDA fused cell实际FMA或D权重效果。不能把历史证据外推为D业务失败；但当前没有足够新数值证据重新消耗完整固定权重验证。

D的冻结 npu_rnn.py 仍为 (1-z)*n+z*h；SSEQ E同式。FusedCell 将投影无偏置后交给原生 cell，包含门和偏置融合，无法隔离写回。ALSTM TorchAir仍展开；不能用其图封装认定FMA。公开v2.10 CUDA代码和RNN.cpp支持新数学组织，但闭源cuDNN内部规范未知。

未执行设备候选或全量验证。下一可改变决策的证据是现安装CUDA fused cell workspace中实际z/n/h与输出在同操作数下的写回关系，须核对布局与有效FMA。未经该数值见证，不枚举addcmul/lerp。历史B表达式本轮跳过，预算未消耗。
