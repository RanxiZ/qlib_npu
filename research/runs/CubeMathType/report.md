# 950PR CubeMathType 审计

在 HiDeVLab Ascend 950PR、CANN 9.1.0 环境和 torch-npu 2.10.0.post4 上，Python 可设置并读回 0、3、4。实装 setter 分别写入 `CUBE_MATH_TYPE` 和 `ALLOW_MATMUL_HF32`。`FORCE_GRP_ACC_FOR_FP32` 与 `USE_FP32_ADD` 均为枚举值 4。在本地可查实验源码及回执中，历史 ALSTM FP32 对照使用 `allow_hf32=False`，未找到显式值 4 的运行证据。跨模型历史 Transformer 直接调用 `aclnnMm` 的实验覆盖 0–3。

8 个独立进程顺序运行，复用相同的真实首批投影操作数及实际 MSE 产生的上游梯度 G。权重和数据指纹核验通过。每个进程在计时前预热，报告后12次同步计时的中位数，profiler 独立运行。固定 G 的 autograd 见证覆盖 dX、dW、db。操作数及完整 trace 留在 HiDeVLab。

| 配置 | 带偏置 linear RMS | dX RMS | dW RMS | db RMS | 独立 mm RMS | linear / 反向 / mm 中位 µs |
|---|---:|---:|---:|---:|---:|---|
| 0，HF32关 | 4.09988e-8 | 7.47303e-13 | 2.66345e-10 | 1.45635e-10 | 3.83297e-8 | 38.6 / 93.0 / 35.4 |
| 3，HF32关 | 7.18603e-5 | 1.29850e-9 | 8.21469e-8 | 1.45635e-10 | 7.18603e-5 | 23.8 / 94.5 / 25.5 |
| 4，HF32关 | 4.09988e-8 | 7.47303e-13 | 2.66345e-10 | 1.45635e-10 | 1.89417e-8 | 37.5 / 100.2 / 90.2 |

表中误差均对相同操作数的 CPU FP64 数学参考。每组最大绝对误差、相对 RMS、12 次样本及完整 SHA256 在各 `*.result.json`。0 和 4 的独立 mm 最大差分别为 4.74752e-7、1.62743e-7。mm 单次面板改善伴随约 2.55 倍同步中位耗时，计时无法外推端到端成本。

显式 0 且 HF32 开与显式 0 且 HF32 关全指纹一致。显式 3 且 HF32 关与 cube 未设置且 HF32 开一致。显式 4 且 HF32 开，两种 setter 顺序与显式 4 且 HF32 关一致。上述优先关系限测试算子、dtype、形状和版本。

设备事件记录到前向 `aclnnAddmm_MatMulV3Common_MatMulV3`，反向两次 `aclnnMm_MatMulV3Common_MatMulV3` 及一次 `aclnnReduceSum_ReduceSumOpAiCore_ReduceSum`。独立 mm 也显示 `aclnnMm_MatMulV3Common_MatMulV3`。名称相同未阻止独立 mm 的完整输出指纹改变。各模式下这些事件名称相同，无法由名称确定内部累加实现或反向 API 收到的参数。

MSPEC-14 的 A100 H 臂为相同 X/W/b 下的受控 TF32 带偏置投影。完整操作数及共同参考哈希匹配。32 个固定点上，0 和 4 的 A100 配对 RMS 均为 7.52226697e-5，最大差均为 1.63763762e-4。3 的 RMS 为 5.06148329e-8，最大差为 1.19209290e-7。A100 N 臂归档没有配对坐标。没有同一上游 G 的 A100 原生反向，因此反向结果按数学参考判断。该投影实验的适用范围是受控 A100 分解路径。

完整训练晋级条件尚未满足。值 4 在已测带偏置投影与有效反向中均和普通 FP32 逐值一致，独立 mm 的数学改进尚无 A100 同算子方向证据。保持 MSPEC-07 正式底座、MSPEC-16 原生生产研究候选及第一阶段 7/8。新增完整训练、全量推理、回测各 0 次。

- [TorchNPU CubeMathType](https://www.hiascend.com/document/detail/zh/Pytorch/latest/apiref/customapi/docs/zh/custom_APIs/torch_npu-npu/torch_npu-npu-matmul-cubeMathType.md)
- [CANN 9.1 aclnnMm](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-nn/aclnnMm.md)
- [CANN 9.1 aclnnAddmm](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-nn/aclnnAddmm%26aclnnInplaceAddmm.md)

直调本机 aclnnMm 两段接口：模式0和4的workspace查询及执行均返回0，结果分别与torch.mm输出SHA256完全相同。受测FP32 ND矩阵形状为[16000,64]×[64,192]，右矩阵沿用转置stride。独立mm的变化可以复现到实装算子接口，具体内部实现未知。CANN 9.1公开文档称950PR值4无额外处理，本机受测实例存在实测差异。aclnnAddmm的950PR值4按文档不支持，PyTorch linear在全局设置4后可运行且与0逐值一致，未测到底层Addmm收到的实参。

交接已发布 ALSTM-CubeMathType-e5b8e3850488，接收并核实 GRU-CubeMathType-probe-20261130, TF-TSPEC20-cube-math-20261130。对方回执 []。复用固定梯度和独立进程方法，避免全局精度替换与重复完整训练。未签收方待接收。
