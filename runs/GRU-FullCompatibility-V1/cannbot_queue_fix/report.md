# CANNBot host任务队列与生命周期实际修复

## 实际产物与官方来源

通过原launch_cannbot.sh ascendc入口，官方ops-direct-invoke-flash角色续接已有RNA任务，完整过程session.jsonl/session.stderr。源码由该官方角色实际复制并修改，Codex没有预写算子修复。续修依据见implementation/CONTINUATION.md，原Flash从零skill对已完成算子不适用，因此没有重建RNA主体，按用户现有任务续修/阶段回退处理。

实际修改implementation/l1_dw_rna_reg.asc，原SHA f0f1065d26d2e7d8e50161ade7d0d7cf71d942726ed7c1fdf7d7dbb9024d994c，新SHA c246571ade451f1b7b38d734aa9e0941a0acd6a719c44d210ba9ebbbbe59f2f0。host使用RunOpApiV2(name, launch, false)入队；闭包按值持有s/g/os/og、cores、NPUStream/rawstream；worker内恢复设备guard，四个storage记录recordStream后发射，ACL_RT_THREAD_LEVEL读取launch错误。CMake明确准备torch/torch_npu/ascendcl链接。公开namespace和wrapper保持，未加入返回clone或全局同步。device RNA运算/2000 tile循环与原版逐字节相同。

Codex只读核对冻结安装OpCommand V2/V3声明、recordStream(DataPtr,NPUStream)及CANN9.1 aclrtGetLastError(level)声明，见frozen_*日志；与修改接口匹配。冻结post4二进制内部闭包复制/析构行为并未由头声明完全证明，保留目标构建/真实异步回归门禁，不把上游v2.10源码当成post4二进制证明。

## 已实际检查

CANNBot CPU预检：104600位模式、独立精确Golden SHA、4个绑定/错误返回/覆盖负例、Python语法及host源码检查通过。Codex再次运行offline_preflight并独立pytest，2 passed、20 NPU用例明确skipped。源码独立复核independent_review.json确认device体逐字节一致，无生产全局同步。Mac本机没有目标CANN/ASC，目标编译未执行、无新.so SHA，不能声称已编译或板上修复成功。官方cpu_preflight.json的pytest缺失记录是其当时真实状态，后来Codex安装/tmp独立pytest并运行的结果另见independent_pytest.log，没有追溯改写。

## 独立验收及模型入口

官方queue_checks/test_queue/queue_worker提供默认/独立流×原始延迟读回/受控读回×A-E共20个fresh-process用例；保留所有返回输出，E包含临时对象压力。输出、CPU Golden及成熟设备参考都记录SHA和非零值；设备成熟参考必须同时符合CPU exact。dense pack覆盖完整两矩阵与所有tile，用独立CPU位字oracle验证。新旧库进程隔离，不同进程只能加载一个同namespace库。

Codex新增model_regression.py和evidence_regression.py作为模型回归：仅将冻结入口的新库路径/SHA参数化，原始固定U先检查无两路全张量重复；另保留引用观测以真实同操作数成熟RNA逐路核查返回与收集，真实Loss在Adam前停；最后原自然train_epoch真实两批更新、十梯度/裁剪/Adam step1/2/RNG与指纹。原路径与保留引用观察分别记录；模型新增脚本仅AST通过，完整目标导入/设备结果未执行。不是算子修复源码贡献。

## 修复前后结论

|项目|修复前|修复后|裁决|
|---|---|---|---|
|host任务入队|stream(false)+直接launch|RunOpApiV2 async提交|源码已改，未板验|
|生命周期|raw指针直接发射|闭包Tensor持有+recordStream+device guard|源码已改，未板验|
|RNA计算主体|已冻结|逐字节相同|保留|
|固定U输入/循环返回对成熟RMS|0.08535253662733808 / 0|UNKNOWN / UNKNOWN|不可判已解决|
|真实Loss及两批更新|FIFO131仅受观测两路0；FIFO126两更新资格未恢复|UNKNOWN|待新库回归|
|设备运行耗时|FIFO13124.569秒|未运行|不能报告收益|

不提前认定旧队列缺陷是所有异常唯一根因；不修改FIFO126/131历史裁决，不申请完整qrun。

## 精确执行申请

13文件名称/完整SHA见deployment_manifest.json，目标/workspace/gru_alignment/fullcompat_queue_fix_20261201。请求限定上传、CPU预检及80秒硬停CPU编译，然后一次950PR共享FIFO180秒硬停设备回归（排队另计、最多两次参数更新）。编译耗时为上限申请不是实测，设备180秒为探索预算不是已验证足够；任何正确性/身份失败立即停止，不自动续跑。不得覆盖原库、改冻结软件栈或安装替换torch。20次独立worker存在导入成本，若预算到期按实际覆盖报告，不自动追加。用户批准前不导出本轮新源码、不构建远端、不执行设备。

交接：发布GRU-FullCompatibility-V1-CANNBot-HostQueue-SourceFix-20261202，对方回执待接收。本轮接收TCN-V102-StandardQrun-HostMigration-20261201, ALSTM-FullCompatibility-V1-LinkedCPU-Pass-20261201, ALSTM-A0-L1DW-Head-NativeResult-20261201, TF-RawA-FIFO132-Tainted-20261201, TF-RawA-Clean133-OperatorPass-20261201, TF-StrictProduct-RawAFusion-Source-TransferApproval-20261201。实际复用冻结接口、官方正确队列模板及独立Golden，避免额外设备、A100和完整qrun。
