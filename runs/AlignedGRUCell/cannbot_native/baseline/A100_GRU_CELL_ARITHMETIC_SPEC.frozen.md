# A100 GRU fused cell 算术适配规范

## 参考身份及适用范围

实测参考为 NVIDIA A100-SXM4-80GB，PyTorch 2.10.0a0+b4e4ee81d3.nv25.12，CUDA 13.1。原始回执记录了 CUDA FP32 `gru_cell_forward<float,float,int,1>`、`gru_cell_backward<float,float,int,1>` 和 FP32 reduce kernel。B=800/16000/5207 的六个操作数指纹均与 950PR 相同。以下源码依据为 [公开 PyTorch v2.10.0 RNN.cu](https://raw.githubusercontent.com/pytorch/pytorch/v2.10.0/aten/src/ATen/native/cuda/RNN.cu)，发行包实际翻译单元、每文件编译参数、PTX/SASS 及 libdevice lowering 继续标记 UNKNOWN。公开标签与发行二进制的身份分开登记。该范围为 ATen 单步 CUDA fused cell，原生 A0 的 cuDNN 整段及 persistent 路径独立验证。

## 张量契约

连续行主序 FP32，H=64。输入门投影 I 和循环门投影 G 均为 [B,192]，门槽为 r/z/n。输入偏置 bi 和循环偏置 bg 各为 [192]，前态 h 及上游 dY 各为 [B,64]。投影不含偏置。CUDA 公开源 FP32 accscalar_t 保持 FP32。保存状态为每行五个 H 槽，直接观测的 [r,z,n,h, G_n+bg_n]，输出 [B,H]。投影精度策略由 GRU/ALSTM 调用方控制。

| 边界 | 公开 CUDA 源级语义及数值契约 | 当前原生证据及缺口 |
|---|---|---|
| r/z 合并 | RNN.cu 276–277。每门依次合并输入与循环投影，再加输入偏置、循环偏置。中间表达式使用 FP32。 | 同操作数受控输入为有界二进制定点，所涉四项加法可精确表示。该组加法重排不能解释 r 输出差。真实非受控输入的编译顺序 UNKNOWN。 |
| r/z 激活 | RNN.cu 77–82。取反后取 exp，再加一、求倒数。各子表达式类型为 FP32。 | B=800 r 1/7 抽查点与原型不同。CUDA exp 与倒数的具体设备指令、舍入及 libdevice 选择 UNKNOWN。RNN.cu 函数符号仅给出接口。 |
| 候选偏置 | RNN.cu 279。两路候选各自加偏置，循环候选加偏置保存到 workspace 第五槽。 | n 18点中的13点不同。循环候选加偏置 21个已采样点匹配，原生输入候选加偏置未单独暴露。 |
| 候选乘加、tanh | reset 乘循环候选，再加入输入候选，结果送入 tanh。原源表达式允许编译器融合，实际中间舍入和选择 UNKNOWN。 | NPU 原型的 FMA 路径验证 51200/51200，独立乘加 48712/51200，仅为 NPU 行为。CUDA 候选 preactivation 未暴露，真实 tanh 设备实现 UNKNOWN。 |
| 状态写回 | 已锁定 FP32 差值 h−n，再做单次 FP32 融合乘加，输出 FP32。 | GSPEC-11 CUDA 51200/51200 与 libm.fmaf 匹配。当前 Ascend C 6144/6144 个预定坐标匹配。保持这一组件。 |
| 保存态与 VJP | RNN.cu 305–327。把保存 r/z/n/h/hn 和 dY 作为独立输入。门导数使用保存的 r/z 的 logistic 导数、n 的 tanh 导数，输入与循环的 r/z 梯度相同。候选输入梯度以 tanh 导数与 dY、(1−z) 形成，候选循环梯度额外乘 r，直接 h 梯度为 dY 乘 z。 | 原生 VJP 内各乘法舍入、1−n² 是否融合及相同 workspace 对照 UNKNOWN。B800 样本 y、di、dg、dbi/dbg 的 RMS 比成熟 NPU 更大，dh 在两个 NPU 实现中全量指纹相同。|
| 两组偏置归约 | CUDA wrapper 对输入及循环门梯度各沿 B 归约。两组偏置分别输出，不共享最终归约结果。 | profiler 确认 FP32 reduce 内核，内部分块、归约树及精确顺序 UNKNOWN。先校验同状态 di/dg，再隔离 db。 |

CUDA 文档 [NVCC](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html) 的默认 FMA 收缩选项与 [libdevice tanhf](https://docs.nvidia.com/cuda/archive/13.1.1/libdevice-users-guide/__nv_tanhf.html) 的接口说明不能证明当前发行包选用了哪条设备实现，也不给出可直接移植的内部近似表。

## 实现及验证门禁

1. 使用既有三形状回执与完整输出指纹。B=800 优先，32点交错划分诊断和独立验证。只有相同六输入指纹才评分。用原始 FP32 位模式保留原生观测与辅助重算两列。
2. A100 单次诊断从真实 ATen workspace 取得 r/z/n/h/hn，原生 y 另读。辅助用同一已保存 r 验证融合与独立乘加得到的候选态，经成熟 CUDA tanh 对照原生 n。辅助输出未验证相同即保留 UNKNOWN。使用 CUDA 独立 exp/tanh 内核和明示 IEEE FP32 fmaf，避免从数学等价表达式推定原生实现。
3. 首个候选只准修改确认的差异边界。当前保持 r/z/n、双偏置、保存态、fmaf写回、有效反向路由，冻结 CANN9.1。若辅助确认同 tanh 入参但原生输出未能复现，先隔离数学库/内核，不能生成近似替换作为正式候选。
4. 配对原生、成熟 NPU、现有原型及适配版本分别记录 y/di/dg/dh/dbi/dbg 的哈希及样本 max/MAE/RMS/relative RMS/P99。不同完整哈希时全量误差仍 UNKNOWN。仅用局部 FP64 处理数学错误。固定同源 workspace 和 dY 的 VJP 验证在前向证据后执行。研发任务只对受控输入验证，接着再测真实 GRU/ALSTM 单步及双层20步，保持两工程投影各自作用域。
5. B800 性能基线为成熟 276.57 µs、原型 191.19 µs 前反向，同步端到端调用口径。先确定数值规则，再在同样口径下优化；正式全模型上限 453.141 秒，单独记录。所有板上操作走共用队列，冻结 GSPEC-16。
