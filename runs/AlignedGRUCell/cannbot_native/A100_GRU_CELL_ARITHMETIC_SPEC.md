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

## B=800 原机回执更新

- 共用队列 GPU 5 工单 1 正常获取、启动并释放租约。等待 0.365 秒，探针执行 3.624 秒，任务退出码及外层退出码均为 0，无超时或争用标记。
- 六组输入指纹及 CUDA 的 `y/workspace` 指纹与先前配对一致。CUDA 同源辅助重算的 r、z、循环候选偏置、FMA 后 tanh 和最终写回分别命中 51200/51200。保留相同保存 r 时，独立乘加加 tanh 命中 41679/51200。这支持该输入上的 FMA 计算组织，候选预激活仍为辅助重算值。
- 32 个跨设备预定坐标的 reset 预激活全部相同，辅助 exp 有 13 处差异，实际保存 r 有 7 处差异。原生 reset 的 exp 中间值及倒数未独立暴露。最早的直接可观察差异在 reset 激活输出。
- 25 个坐标同时满足保存 r、循环候选、输入候选加偏置及候选 FMA 输出逐位相同。tanh 输出差 14 处，其中独立留出组 8/12。950PR 固定操作数的辅助 tanh 在全部 32 个坐标命中本机保存 n。因此候选态误差存在独立的同入参 tanh 边界，合并偏置及候选 FMA 维持现有实现。
- 以高精度数学 tanh 向最近 FP32 舍入的离线检查为辅助，25 个可比坐标只命中 CUDA 13 个，不能将正确舍入数学函数直接作为 CUDA 兼容替换。下一步需要该发行构建在 SM80 的实际 tanh 实现或可独立核验的兼容映射，再按同入参及留出坐标验证替换。当前未新增 cell 内核、设备对照、有效反向结果或完整训练。

[原机回执](a100_boundary_receipt.log) · [逐位与分组比较](boundary_comparison.json)

## NativeAct-V2：Tanh 指令取证和回归组

Tanh 的可见输入及输出都是 FP32。25 个严格同输入坐标分别归入 13 个开发点和 12 个独立留出点，冻结旧 950PR 实现分别匹配 7/13 和 4/12，RMS 分别为 3.7252903e-8 和 5.0806186e-8。候选 FMA 及写回 FMA 都保留。Tanh 内部精度、指令序列、舍入、溢出和特殊值处理仍为 UNKNOWN。

只读脚本用已装 PyTorch 包的版本文件识别构建，并按原生 profiler 记录筛选 SM80 FP32 GRU cell 符号。它保留反汇编原件在 A100，仅打印符号、摘要和有限指令窗口。若能取得原机结果，先核对候选 FMA 到保存 n 的寄存器依赖，再决定兼容实现。Reset 和 Update 可复用同一反汇编确定 Exp、分母和倒数的实际边界。出现特定指令不代表其数值映射已经恢复。

CANNBot 输入清单保留旧 Ascend C、调用接口、验证入口及真实批形。开发点与留出点独立存档。现有 4.1.0 工作流处于 awaiting。独立 `cuda2ascend-simt` 和 `ops-direct-invoke` 的当前安装能力尚未实证。本轮生成、设备运行和整训为零。

[只读 SM80 取证](native_act_v2/a100_sm80_static_paste.sh) · [输入摘要清单](native_act_v2/intake.json) · [FP32 回归评分](native_act_v2/tanh_regression.py)

### 发行包 SM80 反汇编初步证据

原机只读取证退出 0。已取得 `float,float,int,1` 的 GRU 前向及反向符号和 SM80 指令摘要。前向包含 `MUFU.EX2`、`MUFU.RCP`、`FFMA`、按方向舍入的 FFMA 以及分支。该前向的指令清单没有 `MUFU.TANH`。

- 两条门控路径均出现两段指数换底 FMA、EX2、分母 FMA，以及 RCP 后的误差修正。精确分支条件、次正规数处理和每级舍入仍需按寄存器依赖验证。
- 候选激活附近已观察到绝对值与 9.010913848876953125 比较、`MUFU.EX2`、加一、`MUFU.RCP`、`FFMA` 和 `FSEL`。当前窗口省略了小值分支、指数参数形成、符号恢复及后续保存的部分指令。兼容算法仍需完整指令窗口和留出回归。
- 反向目前只有统计，尚无足够依赖关系推断有效梯度。暂不修改前向或后向算术。

原机已有完整 SASS。补读只核对其原始 SHA-256 并打印前向 `0x0870–0x0af0`，无需重新调用 cuobjdump 或 GPU。 [原机回执](native_act_v2/a100_sm80_static_receipt.log) · [同一 SASS 取片段脚本](native_act_v2/a100_sm80_slice_paste.sh)

### NativeAct-V2：候选 Tanh 已恢复的有限值计算链

补读回执匹配原 SASS 摘要，连续 41 条指令验证了候选 FMA（`08f0`）、生成并保存 n（`0a30/0af0`）及最终写回 FMA（`0a70`）的寄存器依赖。FP32 候选预激活记为 x。

- 小值域 `|x| < 0.6f` 使用 FP32 圆整的 x²，三个显式 FMA 组成 Horner 多项式，再分别计算 `fma(x², p, +0)` 和 `fma(x, correction, x)`。系数按 `08b0/0970/0990/09b0` 的位模式或原字面量复现。
- 其余有限输入由 `MUFU.EX2(FP32(|x| * 2.885390043258667))`、FP32 加一、`MUFU.RCP` 和 `fma(-2, reciprocal, 1)` 组成，再恢复符号。`|x| >= 9.010913848876953125f` 选取带原输入符号的 1。未对特殊值或输入全域给出匹配承诺。
- CPU 使用仓库 MIT 许可 SFU-Sim 的 EX2/RCP 模型，在冻结的同入参开发和独立留出组分别得到 13/13 和 12/12。其中小值 7+9、大值 6+3，均与 A100 位模式匹配。HiDeVLab 主机回放输入来自该机原先输出的 25 个稀疏相同操作数坐标，A100 期望值只在 Mac 上评分。
- Ascend C 小值候选只替换 Tanh 对应分支，其他输入保留原 `tanhf`。950PR 工单 19 退出 0、已释放；排队 461.782 秒，编译与验证共 15.031 秒。实机同入参开发 7/13→13/13，留出 4/12→11/12。其中实际走小值分支的 16/16 逐位匹配，唯一剩余失配属于原 `tanhf` 回退域。
- 三种批形的六组输入及上游梯度指纹与冻结 A100 回执一致。B800 相对旧共享 cell 的 32 点输出 RMS 由 3.30127e-8 降到 2.26601e-8，成熟 NPU 为 2.06288e-8。五组梯度相对旧共享 cell 四组 RMS 下降，一组持平；成熟 NPU 在 B800 仍有五项采样 RMS 更低，上一隐藏态梯度持平。B16000 的循环偏置梯度和 B5207 的输入偏置梯度较旧共享版退化。全量误差未取得，仅保留指纹。
- 同队列同进程预热同步中位数，B800 前向 28.568→28.803 µs，前反向 65.634→64.842 µs；B16000 前反向 220.000→228.884 µs，B5207 为 75.784→77.567 µs。该计量仅用于本轮两个 cell 的同口径比较。
- 大值域 EX2 与 RCP 的透明 CPU 移植分别对比固定 SFU-Sim 参考，各 8,388,608 个合成正正规输入零位差。两组输入分别覆盖 Tanh 的指数参数和正正规分母范围，设备移植与性能尚待验证。小值修复作为独立组件保留。Reset/Update 原生修正与同保存态的独立反向仍待完成。

[连续指令回执](native_act_v2/a100_sm80_slice_receipt.log) · [CPU 有限值参考](native_act_v2/sm80_tanh_reference.cpp) · [25 点回归](native_act_v2/sfu_cpu_regression.json) · [小值 Ascend C 候选](native_act_v2/small_tanh/aligned_gru.asc) · [950PR 全部采样指标](native_act_v2/small_tanh/device_regression.json)

### NativeAct-V2：完整有限值 Tanh 950PR 回归

950PR 手写 Ascend C 在原小值域外接入 EX2、FP32 加一、RCP、显式 FMA、符号恢复及饱和。原小值代码及候选/写回 FMA 保留。正负无穷返回带符号的 1，NaN 延用既有设备 tanhf 处理，当前不声明 A100 的 NaN payload 或次正规数逐位对齐。

- 工单 24 正常退出和释放，排队 62.721 秒，设备任务 18.034 秒（含编译和回归）。设备 EX2、RCP 各对 CPU 的透明实现检查 8,388,608 个合成位模式，零位差。每条路径扫过全部 23 位尾数组合一次，并轮换 EX2 的 5 个或 RCP 的 25 个指数；单一尾数与全部指数的笛卡尔积未全部枚举。CPU 透明实现曾按同一分布与固定 SFU-Sim 参考逐位对跑。
- 冻结 Tanh 25 点全部逐位相同，已知大值失配点已修复。该点参与了回归选题，整组属于已知回归。B16000/5207 采用未用于 Tanh 实现选择的另外两组受控操作数作整 cell 比较。
- B800 的 y/dI/dG 采样 RMS 小于成熟 NPU，dH 持平，两组偏置仍较大。B16000 循环偏置较旧共享版仍有退化；B5207 输入偏置恢复并优于旧共享版。两侧未证明同保存态时，不归因于独立 VJP 或归约。
- CANNBot 4.1.0 实际请求已创建并校验，CANN 9.1 下单 cell 实测由共用 FIFO 驱动。此版为手写适配，无自动生成或性能调优结果。当前优先精度；A100/950PR 至少 1.3 为后续完整端到端目标。

[完整 Tanh Ascend C](native_act_v2/full_tanh/activation.h) · [三批形回归](native_act_v2/full_tanh/device_regression.json) · [FIFO 回执](native_act_v2/full_tanh/npu_receipt.log) · [CANNBot 请求回执](native_act_v2/full_tanh/cannbot_intake.log)

### NativeAct-V2：Sigmoid 和固定保存态反向

- `0570–06b0`、`0730–0860` 两条门控路径都使用饱和 FMA、向下取整的缩放指数、两段换底 FMA、EX2、分母 FMA、近似 RCP 及倒数误差修正。Ascend C 用整数位运算保留缩放的向下取整，并给极大正分母提供次正规舍入路径。NaN payload 与极端输入全域仍未逐位验证。
- `03b0–0590` 的反向证据把候选导数指定为 `fma(-n,n,1)`。后续 dI/dG/dH 的乘加链与已冻结 cell 相同，保留逐元素 VJP。工单 32 在 B800、16000、5207 的六输入及完整保存态 SHA 与 A100 相同，y、dI、dG、dH 的完整 SHA 也相同。B800 的 r/z/n/y 各 32/32。两组偏置输出 SHA 仍不相同，完整 dI/dG 已相同，确认存在独立归约差异。
- 归约候选从已观测 CUDA `reduce_kernel<128,4,...>` 及 PyTorch 2.10 `Reduce.cuh` 导出。B800 有 4 个 y lane，每 lane 4 路 FP32 累加，再按 0+2、1+3 合并。B16000/5207 有 250/82 个 CTA 部分和，第二级同样按 y lane 合并。两个偏置分别计算，B800 优先与原生 SHA 核验。
- 工单 38 的归约阶段在 B800、16000、5207 上均得到 y、保存态及五组梯度 7/7 完整 SHA 匹配。B800 设备同步反向中位数 152.4935 µs，包含逐元素反向及新归约。该工单在后续模型源码身份检查处退出 1，单 cell 结果及租约释放完整，真实训练未更新。
- 工单 39 用仓库内精确冻结的 GRU_NPU 模块作进程内覆盖。两步夹具首次只完成基准臂的一个临时更新，随后因 Qlib 浅拷贝丢失私有运行标志而退出。修正仅限诊断对象的复制方式，重试从相同冻结初态和空 Adam 开始。
- 工单 40 退出 0 并释放。沿用原数据入口，首批特征、共同初态及两个空 Adam 检查通过。两臂均执行两层 20 步、全部 10 组有效梯度与连续两次参数更新。两步 RNG 一致，Adam step 分别为 1、2；两步分别记录 53 组张量和其统计。第二步插桩计时为 GSPEC-16 14.744 ms、候选 10.436 ms。对照是同机两步诊断，正式端到端和完整 cuDNN 精度仍待 qrun。

[SM80 门控及反向](native_act_v2/a100_sigmoid_backward_receipt.log) · [Sigmoid Ascend C](native_act_v2/native_sigmoid/sigmoid.h) · [联合激活四臂实测](native_act_v2/native_sigmoid/device_regression.json) · [偏置归约源码](native_act_v2/native_bias/bias_sum.h)

[联合单 cell 与两步证据](native_act_v2/native_bias/combined_regression.json) · [CANNBot 状态回执](native_act_v2/native_bias/cannbot_intake.log) · [ALSTM 发布清单](native_act_v2/native_bias/alstm_package.log) · [一次独立 qrun 申请](native_act_v2/native_bias/qrun_request.json)

## 实现及验证门禁

1. 使用既有三形状回执与完整输出指纹。B=800 优先，32点交错划分诊断和独立验证。只有相同六输入指纹才评分。用原始 FP32 位模式保留原生观测与辅助重算两列。
2. A100 单次诊断从真实 ATen workspace 取得 r/z/n/h/hn，原生 y 另读。辅助用同一已保存 r 验证融合与独立乘加得到的候选态，经成熟 CUDA tanh 对照原生 n。辅助输出未验证相同即保留 UNKNOWN。使用 CUDA 独立 exp/tanh 内核和明示 IEEE FP32 fmaf，避免从数学等价表达式推定原生实现。
3. 首个候选只准修改确认的差异边界。当前保持 r/z/n、双偏置、保存态、fmaf写回、有效反向路由，冻结 CANN9.1。若辅助确认同 tanh 入参但原生输出未能复现，先隔离数学库/内核，不能生成近似替换作为正式候选。
4. 配对原生、成熟 NPU、现有原型及适配版本分别记录 y/di/dg/dh/dbi/dbg 的哈希及样本 max/MAE/RMS/relative RMS/P99。不同完整哈希时全量误差仍 UNKNOWN。仅用局部 FP64 处理数学错误。固定同源 workspace 和 dY 的 VJP 验证在前向证据后执行。研发任务只对受控输入验证，接着再测真实 GRU/ALSTM 单步及双层20步，保持两工程投影各自作用域。
5. B800 性能基线为成熟 276.57 µs、原型 191.19 µs 前反向，同步端到端调用口径。先确定数值规则，再在同样口径下优化；正式全模型上限 453.141 秒，单独记录。所有板上操作走共用队列，冻结 GSPEC-16。
