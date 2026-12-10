# 定向续修记录

本轮由 CANNBot 角色直接修改复制的原 RNA 工程。没有把预写补丁登记为官方修复。
已读本工程 ops-direct-invoke-flash/SKILL.md：它明确排除现有算子修改；遵照用户续修契约，
采用“恢复之前的会话”与“阶段回退”的状态跟踪方式：恢复原定义/设计，回退 host 设计/实现，
补测试与验收记录，不执行从零骨架生成、设备探测或性能阶段。test_gate=off。
本轮源码检查由主角色完成，不把旧 STATE 的实现完成状态沿用为新修复验收。

## Host 提交与生命周期

调用线程在输入 device guard 下分配输出，获取该 device 当前 NPUStream，stream(false)
只获取句柄。RunOpApiV2(name, const PROC_FUNC&, false) 是冻结安装头声明与官方模板共同支持的入口；
launch 闭包返回 int，按值持有 s/g/os/og、cores、NPUStream 与 raw stream，没有引用栈变量。
提交在同一受 guard 保护的调用线程，故跟随该 stream 的框架生产者和后续 GEMM。
worker 内恢复 device guard，使用捕获的 raw stream 发射，不依赖 worker 的 current-stream TLS。
所有四个 storage 在发射前 recordStream；闭包持有覆盖 host 排队期，allocator stream 记录
覆盖异步设备期（同分配流依靠流内复用顺序，跨分配流依靠 allocator 的事件保护）。
调用方跨 stream 的生产者仍须使用正常 event/wait 关系，算子不隐式建立任意跨流依赖。
返回原 os/og，无 clone，无显式同步；运行时错误以 aclrtGetLastError(ACL_RT_THREAD_LEVEL)
返回给框架，不能代替设备执行后的错误验收。

官方模板只捕获 raw pointer，本修改增加 Tensor ownership，不能把模板本身当成生命周期证明。
冻结日志只提供 V2/V3 声明，未包含 PROC_FUNC typedef、队列复制/释放与 allocator 实现。
公开 v2.10.0 源码可核对 V2 的函数指针传参及 recordStream(DataPtr,NPUStream) 接口，
但不是已安装 post4 二进制证明。目标构建前必须核对安装头；验收时仍须核实队列将 PROC_FUNC
复制到队列所有权而非保存栈地址，并在任务释放后销毁闭包。当前明确保留此验证缺口。

公开上游参考（非冻结安装证据）：
- https://raw.githubusercontent.com/Ascend/pytorch/v2.10.0/torch_npu/csrc/framework/OpCommand.cpp
- https://raw.githubusercontent.com/Ascend/pytorch/v2.10.0/torch_npu/csrc/core/npu/NPUCachingAllocator.h
- https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/API/runtimeapi/aclpythondevg_01_1078.html

## 测试与命令（仅准备，目标命令未执行）

本机实际 CPU 检查：
```
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/private/tmp/gru_vjp_cpu_deps python3 offline_preflight.py
```
结果见 cpu_preflight.json；CPU torch 2.8.0，仅用于独立 Golden/位运算检查，不冒充冻结目标环境。
本机没有 CANN。pytest 缺失且 pip 安装遇 DNS 阻断；未伪造 pytest 运行。

目标机在另行授权后，从隔离的 implementation 副本进入已配置的 CANN9.1 环境：
```
bash build.sh -DPython3_EXECUTABLE="$(command -v python3)"
RNA_RUN_NPU=1 RNA_MATURE_MODULE=/absolute/path/to/frozen/l1_dw_rna.py python3 -m pytest -s -v test_queue.py
```
CMake 保留 ASC dav-3510 与原 tiling 依赖，显式链接 torch、torch_npu、ascendcl；build.sh
保留原配置入口。requirements-test.txt 仅列测试依赖；不自动安装或替换冻结 torch-npu。
新旧库分别设置 RNA_LIBRARY，分别运行上述 pytest 命令；每个用例独立子进程仅加载一个库，
原公开 namespace 不变。不允许同进程注册新旧两库。

A=input、B=recurrent、C=input→recurrent、D=反序、E=重复双路+临时对象压力；
每组覆盖默认/独立 stream、主要延迟读回/受控逐次读回。保留全部返回值，读回发生在
序列及成熟参考提交之后。输出、CPU exact、device mature 各自记录 SHA/非零数量及前32稀疏值，
失败前先打印记录。准确 dyadic 稀疏值只有两点，故全部保存。
每路设备成熟参考也必须符合独立 exact Golden，不能只凭 device equal bool 背书。
另对全形状 dense pack 做 CPU RNA oracle 检查覆盖所有 tile，含尾 tile。
CPU 负例覆盖错路绑定、零输出/漏写、错误形状返回与单点覆盖；不声称这些 CPU 负例已验证
目标故障注入。没有返回 clone 或全局同步来改变 candidate 行为。

## 计算主体与限制

source_proof.json 和 host_change.diff 给出原/新 SHA、device 段逐字相同及 wrapper 字节相同证据。
rna_vf、KernelRNA、2000 tile 循环和成熟 transpose/matmul 主体均未改变。
CMake 显式链接依赖是构建准备，尚未通过 ASC 编译。

固定U返回 RMS0.08535253662733808/循环0、收集同返回、受观测 realLoss 两路0保持历史事实；
它们不是本修复结果。此轮 A–E 不能替代真实生产 fixed-U/realLoss 的 raw/clip/Adam 输入回归；
原 evidence_entry.py 与生产依赖绑定，需要下一轮在授权目标环境接入新库并扩展双侧摘要。
该生产回归尚未交付为自包含 pytest，验收保持 OPEN，不能勾选完整交付完成。
