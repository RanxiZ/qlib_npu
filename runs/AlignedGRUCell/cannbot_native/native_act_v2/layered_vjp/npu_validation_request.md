# GRU L1 两路权重梯度 RNA 单次板测

## 已完成

- 官方项目 `ops-direct-invoke-flash` 生成了 Ascend950 Reg 源码、CMake 构建、包装层及回归入口。一次 Vector 调用分别写出两侧转换后的连续矩阵。当前矩阵乘仍为成熟普通 FP32。
- 官方源码的整数算法检查通过 104600 位字。HiDeVLab 实际 Python 3.12.13 导入并通过 B800×20 的 CPU 前向及 VJP 冒烟。CPU 参考仅验证模型接线。
- HiDeVLab CANN 9.1 主机编译和链接在 37 秒完成，报告四条主机侧地址属性警告和 Kineto 查找警告。共享库 SHA 为 `9b2ff6a0d5116553f6f84e2a3c153566b5a4e6238a884aa45e508f4c0721a39f`，源码 SHA 为 `f0f1065d26d2e7d8e50161ade7d0d7cf71d942726ed7c1fdf7d7dbb9024d994c`。

- 同一共享库在 HiDeVLab CPU 进程完成实际动态加载及公开算子 schema 注册，确认 NPU 初始化状态为 false。

## 待授权设备任务

在 950PR 的现有共享 FIFO 下运行一次。任务硬停 240 秒。现有产物正常时直接核验并加载，无需从头编译。命令从已通过预检的部署目录启动。

```bash
cd /workspace/gru_alignment/l1_dw_rna.niVjV4
/usr/local/python3.12.13/bin/python3.12 /workspace/.model_device_queue/v1/run.py \
    --kind npu --index 0 --model GRU --task l1-dw-rna-sequence --task-seconds 240 \
    -- bash fifo_task.sh
```

先检查算子特殊位字和真实形状输出，再用 GSPEC-16 实际捕获的两侧操作数比较基线、普通 FP32 和显式 RNA。对比受控 24 点、真实归档预定坐标、全量同机差值和预热同步耗时。真实 A100 内部操作数、未留全量参考与归约分区记为 UNKNOWN。

关联三臂从共同初态独立运行。A 为 GSPEC-16。C 为保持 A 的门控与前向、只换 L1 dW。D 为 C 加已有 NativeAct-V2 门控。沿用真实首两批、固定 Loss、裁剪及 Adam。首批固定上游 VJP 输出完整序列比较和全部可配对的参数梯度原值。两次实际更新跟踪 Loss、预测、10 组梯度、裁剪、参数、Adam m/v/step 与 RNG。所有日志回传仅含紧凑摘要、预定坐标和指纹。训练集评估、验证及生产路径不运行。正式 GSPEC-16、A100 参考和完整 qrun 预算保持冻结。
