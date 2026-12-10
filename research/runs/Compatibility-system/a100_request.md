# ALSTM 限定 A100 原生配对申请

申请一次零更新的 A100 配对，尚未运行。GRU 已覆盖三个可移植批形，本申请只补 ALSTM 的实际首批来源操作数及 Loss 上游。设备为冻结参考的物理 GPU 2，UUID GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202。

经审批后，在 A100 主机独立暂存 a100_pair.sh、native_pair.py、a100_probe.py，仅传验证源码。必须通过统一设备 FIFO，核对目标卡 PID、计算与内存占用、其他工程和独占锁。锁内再次确认空闲，运行期持续检查外部争用，只处置本任务。排队单独计时，进程启动后的安全预算为 120 秒。脚本的空闲断言只作第二道检查。设备锁需覆盖整个进程生命周期。

只回收控制台摘要。A100 与 HiDeVLab 间不交换原始张量、数据、模型或权重。两端独立重建第 0 层 step 1、第 1 层 step 19 的真实首批来源操作数；六个完整指纹任一不匹配即 UNKNOWN。读取冻结配置、原模型源码和版本。输出是受控 CUDA ATen fused 单步，原生 cuDNN 整段另行判定。

收到回执后运行 python3 compare_native.py --a100 <回执>。报告成熟 NPU 与共享实现的 y、dI、dG、dH、双 db 和可用 workspace，附完整指纹、32 点误差及实际 kernel。使用 CUDA 实际保存的 r 和循环候选项，检查独立乘加和 addcmul 后 CUDA tanh 的区分力。结果只决定对应算术修复，不含训练授权。

共用入口为设备主机同一份 device_queue/run.py。先以 --kind gpu --index 2 --inspect 查看统一队列，再按审批使用 --kind gpu --index 2 --model ALSTM --task ALSTM-native-pair --task-seconds 120 -- bash <独立目录>/a100_pair.sh。脚本拒绝直接运行。若主机没有统一入口或无法确认共用状态根，等待协调后再排队。
