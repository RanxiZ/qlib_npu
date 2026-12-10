# N01 固定权重推理覆盖审计

本轮先冻结唯一的 B：沿用 N01 最佳模型和两层展开图，在调用 rnn_forward 时允许 matmul HF32，返回前恢复原设置。读出层继续使用 N01 设置。reset、update、候选态、偏置、取末态及索引规则照旧；所有样本相同。对照 A 直接取 N01 原 pred.pkl，REF 取已保存的 rank02b/pred64.pkl，以具名权重转 double 的内容指纹和全测试索引绑定。设备产物独立保存，不覆盖 recorder。

|历史路径|源码行为|已有覆盖|
|---|---|---|
|N01、协议 C 的 NPU|N01 的 matmul 许可关闭，C 有显式训练/推理检查|完整训练、预测、回测，与正式参考有 14 项原值|
|O02|hf32_train_candidate.py 在 train_epoch 开启、finally 恢复|仅优化器批次开启，预测仍按默认，完整回测|
|matmul_hf32_toggle|npu_hf32_probe.py 在 predict 前切换全局许可|N01 权重全量预测，包括标量读出在内的矩阵乘均允许；历史脚本只打印四项信号，无回测和保存预测|
|input_projection_hf32 / recurrent_projection_hf32|projection_screen.py 分别按三维输入或 192 输出的二维投影开启，调用后恢复|每条仅一类投影，读出排除；只保存信号摘要|
|局部融合 cell|fused_cell_variant、cell_validation 和历史 trace|改变 cell 的实现。有单元前反向和固定权重信号数据；不能据此认定整段融合或指定乘法精度|
|训练及推理均允许 HF32|32 个完整 recorder 中未找到从同一 N01 训练规范得到该条件的运行证据|该设置还改变训练，不能复用作本轮 B；无开关日志的旧 recorder 仅作观测，名称不足以归类|

数学依据是限定同一 GRU 子图的原生矩阵乘许可。输入投影整段一次、循环投影逐步一次，各自带 bias，再执行门运算；最终读出独立。FP32 输入、权重和输出张量仍是 FP32。A100 启用 TF32 的 Tensor Core 点积对乘法输入降精度，以 FP32 累加；冻结实验能证明 cuDNN 许可影响结果，未逐个核验 cuDNN 内部指令。CANN 描述 HF32 为 FP32 范围、较短尾数的内部计算格式。许可和设备 trace 可证实设备路径；单凭 torch 开关或 MatMulV3 名称无法恢复所选 kernel 每条乘加的操作数尾数、累加树、中间偏置融合或逐步舍入方式。二者数值等价性仍未证实。CPU FP64 只评价独立数值误差。历史关闭 TF32 的 CUDA 验证面板不充当原生同状态证据。

参考：[NVIDIA TF32 点积](https://developer.nvidia.com/blog/accelerating-ai-training-with-tf32-tensor-cores/)、[torch_npu 的 matmul 许可](https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/customapi/docs/en/custom_APIs/torch_npu-npu-matmul-allow_hf32.md)、[CANN HF32 支持范围](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/devaids/atctool/atlasatcparam_16_0077.html)。

scores.json 保存每个指标相对正式原值的有符号差、绝对差及四至八位的独立舍入结果。区间距离是到目标舍入区间的距离下确界；对不包含的边界点，距离为零仍需以实际 HALF_EVEN 判定为准。
