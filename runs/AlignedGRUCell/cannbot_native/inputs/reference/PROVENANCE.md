公开CUDA参考：https://raw.githubusercontent.com/pytorch/pytorch/v2.10.0/aten/src/ATen/native/cuda/RNN.cu
核对函数：sigmoid、gru_cell_forward、gru_cell_backward、_thnn_fused_gru_cell_cuda、_thnn_fused_gru_cell_backward_cuda。
参考源在线可读；原文文件下载两次超时。供应商发行包实际编译翻译单元和设备数学实现缺失，禁止用公开源文本冒充其构建身份。
n_boundary.py 中 CUDA 辅助核是可复验的源级重算，不是原生 CUDA 内部状态。
现行源码和测试放在 inputs/source，已有误差、性能、历史恢复、原生内核样本和严格FMA原始统计在 reference。
