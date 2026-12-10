# CANNBot原RNA任务续修：host队列及生命周期

用户明确要求CANNBot主导现有算子实际源码修复，不由Codex预写修复再让你登记。请在原官方ops-direct-invoke-flash工程续接此前RNA产物；这是缺陷修复，不重新执行从零算子开发，不接入正式性能调优。按官方已有任务续修流程和当前安装接口设计并实际修改host。若原Flash skill仅允许从零，不机械重新生成；按官方角色及已有工程续修契约处理，明确记录采用的流程。

唯一可写交付目录：/Users/zranxi/Projects/qlib-npu/z30084427/gru_phase2/runs/GRU-FullCompatibility-V1/cannbot_queue_fix/implementation。不得修改Transformer或其他工程，原GRU源码/库/FIFO125/126/131记录全部只读。请自行复制旧generated工程至implementation，不复制build或缓存。

读取：
- ../vjp_device_evidence/cannbot_host_fix_intake.md、board_report.md、result.json、cpu_exact_golden.json、evidence_entry.py、pair_probe.py。
- GRU runs/AlignedGRUCell/cannbot_native/native_act_v2/layered_vjp/cannbot_l1_dw/generated/{l1_dw_rna_reg.asc,wrapper.py,CMakeLists.txt,build.sh,STATE.md}。
- 官方模板 /Users/zranxi/Projects/qlib-npu/z30084427/Transformer_remigration/toolchain/upstream/cannbot/vendor/cannbot-skills/ops/ascendc-registry-invoke-template/references/add_example/tests/st/torch/torch_adapter.cpp。
- 官方队列语义资料 .../vendor/cannbot-skills/ops/ascendc-tiling-design/references/index/index_add.md 中stream(true)段。

冻结：Ascend950PR dav-3510，CANN9.1.0，Python3.12.13，torch-npu2.10.0.post4。原host stream(false)后直接raw launch，未OpCommand入队；冻结NPUStream.h说明stream(bool)可不清空taskQ。请核查真实OpCommand接口使用的参数/闭包和Tensor持有契约，不能仅将false替为true认定完成。保持正常异步能力，正确入框架队列，device/stream上下文正确，输入输出和必要参数在执行期间有效。保留rna_vf、KernelRNA、tile循环及成熟GEMM计算主体。不得加返回clone、全局同步或强制串行掩盖异常。

FIFO131：原始固定U出现跨用例dyadic内容；两活跃dW输出地址不重叠。保留引用路径input返回对成熟RMS0.08535253662733808，循环0，收集同返回；观测realLoss两路0。dyadic循环输出SHA其实符合CPU精确Golden但设备reference boolfalse，不能用污染的设备Golden自证。任务队列缺陷尚未经过修复回归证明为所有异常唯一根因。

请交付实际修改的.asc、构建入口/依赖、正常异步无额外同步的A-E pytest用例（CPU exact Golden和设备成熟参考分开）；两路输出/Golden均记录摘要和必要稀疏值；必要CPU/源码预检，host提交闭包生命周期说明，变更diff与RNA计算主体未改的证据，目标机编译命令。可使用本机/private/tmp/gru_vjp_cpu_deps作CPU依赖。Mac无CANN时如实记录，不假造编译。测试必须能发现绑定、覆盖及错误返回。请不要改算子公开namespace避免改变已有模型数学语义；测试进程隔离新旧库注册。

本轮没有新增远端源码上传、远端编译或NPU执行授权。禁止SSH/SCP、设备探测、入队、NPU任务。设备回归将由Codex在用户另批后执行。可在本机做真实可行CPU检查与编译准备。完整NPU验证未执行时不得勾选交付完成。
