# ALSTM 共享 GRU 修正版验证入口

MSPEC-07 保持正式底座，MSPEC-16 的训练/验证 MSE 四位 13/13 保留。成熟 ATen 与 MSPEC-17 的历史完整训练等价，独立新候选正式关闭。成熟 ATen 只作为四臂比较的冻结对照。当前共享原型只保留研究及已验证的性能，正式全量训练候选仍有条件。

## 接收及固定身份

接收真实发布的、可在 CANN 9.1 加载的 FP32 H64 reset-after 单 cell 包。将文件从已发布的 HiDeVLab 版本复制到 ALSTM 只读使用的独立版本目录，不修改 GRU 目录。人工核对 GRU 原生见证、实际 CUDA 源码或明确未知边界、实际执行记录、修改机制与偏置/前向保存/反向兼容范围。没有这类依据时不启动设备任务。

NPU 版本目录只包含 manifest.json 和声明的包装、库及必要算子源码。manifest 的 schema 为 1，scope 为 aten-gru-cell-fp32-h64。填写 version、wrapper（本目录内 Python 文件）、files（文件名到 SHA256）、changed_mechanism、native_evidence、execution_evidence、unknown。implementation 区分 manual-ascendc、cannbot-assisted、cannbot-generated 和 cannbot-tuned。入口要求 AlignedGRUCell.apply 接受 I/G/前态/双偏置并提供可观察的单一保存工作区及全部五项梯度。兼容 ABI 有变化时另行核对，不以旧工作区解释新 ABI。

## 第一步：单 cell 两组配对

1. 在 Mac 用 bash stage_host.sh <新暂存目录> 生成明确列出的 8 个 NPU 驱动、源码及输入身份文件。检查输出 SHA，按既有权限审批仅部署这些文件。A100 原生参考、坐标值和误差只在 Mac 使用。不上载数据、输入张量、模型、权重或 A100 回执。
2. 在接收审核及设备授权内于 950PR 执行 bash run_fifo.sh pair <版本manifest> <manifest SHA256>，收集 stdout 为 pair.log。入口固定公用 FIFO 和物理 PCI，30 秒检查由统一队列负责，锁覆盖任务及资源释放。任务预算 150 秒，排队单列。设备验证只执行修正版；三个对照复用同身份的既有独占结果。
3. 在 Mac 运行 python3 score_revision.py <pair.log> <已核对版本manifest> <manifest SHA256>。它重新校验 frozen_pair_manifest 和六项输入身份、布局及租约，报告四臂在 32 个冻结坐标上的最大值、MAE、RMS、相对 RMS、P99 及完整输出指纹。另列发布修正版之前冻结的 16 个奇数下标留出点。留出是 ALSTM 评估子集，未声称 GRU 在发布前从未观察已有回执。不要把参考坐标编入算子。完整指纹不相同的全量误差保留 UNKNOWN。

## 第二步：完整 ALSTM 整步

用完整前反向方向共同裁决，明确比较两个成熟基线及旧共享。只有修正版具备真实数值收益、无不可解释的反向退化时才进入本步。依前步有效回执，在授权内运行 bash run_fifo.sh system <版本manifest> <manifest SHA256> <pair.log> <已审 pair.log SHA256>。系统复核同版本和干净租约，重用已有整步验证函数。任务预算 210 秒从实际启动计算，禁止把数据准备移出。四臂使用相同的两批真实输入、正式初态、同步的 CPU/NPU RNG、原自然训练机制；每臂独立保留 Adam 连续两步，生产优化器不更新。保存外部 Linear/Tanh、两层 20 步 GRU、Attention、读出和 Loss，全部 15 组裁剪前后梯度、两步参数写回、Adam m/v/step 与 RNG。轮换独占测实际第二步，排队和任务计时分别归档。单步 CUDA 配对与完整 cuDNN 序列继续分列。完整训练必须另行申请，正式上限 418.008 秒。

## 本轮验证与进度

在 Mac 用既有真实 A100/950PR 回执构造旧共享作为修正版的测试夹具。成功复算同一四臂误差和留出统计，拒绝改动的 dY、污染租约、二进制 SHA 变更；Python 语法、shell 语法、8 文件暂存均通过。此夹具不计为修正版的设备证据。现有训练驱动和正式数据未修改。新增 A100、NPU、完整 qrun 均为 0。

已接收 GRU-CANNBot-A100-activation-boundary-20261130。在 GRU 的同参 B800 证据中，FMA 后 tanh 命中 51200/51200，拆分乘加命中 41679/51200，同参 tanh 抽查 25 点有 14 个不同。该回执未附修正版，保留 FMA，不在 ALSTM 重开原生算术辨识。交接 ALSTM-SharedRevisionEntry-948502a89b07 已发布待接收，前轮对方回执为 ALSTM-MatureATenReuse-b7a7927e4b70__GRU.json, ALSTM-MatureATenReuse-b7a7927e4b70__TCN.json。
