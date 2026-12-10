# GRU研发阶段保存 — 2026-12-10

本分支精度尚未完成对齐，禁止将研究候选替换GSPEC-16。仅GRU工程快照；未新增训练、设备实验、编译或核心算子研发。原始研发记录保留原时点语义，当前权威状态见RESEARCH_STATUS.md。

- `source/`：冻结Qlib工程（MIT LICENSE保留），GRU模型、两层RNN、Weighted MSE、clip/Adam和初始化源码；正式配置`restore/npu.yaml`，seed **20261123**。
- `runs/GSPEC-16/formal.py`：验证底座完整入口。
- `runs/GRU-FullCompatibility-V1/qrun_request/run.py`：已完成FIFO144的完整研究入口，非未接通qrun的候选。
- `restore/native_act_v2/`：实际生产294add包装层及源码闭包；与历史native_bias目录旧包装层明确分离。
- `runs/GRU-FullCompatibility-V1/cannbot_queue_fix/implementation/`：RNA Host队列修复、CMake与原始worker；最新有效worker另在`worker_correction/queue_worker.py`。
- `runs/GRU-P02-I-20261202/project/precision_diagnosis/`：实际专业角色调用、证据、独立Reviewer与未完成契约规格。

环境：Linux Ascend950PR/dav-3510，Python3.12.13、PyTorch2.10.0、torch_npu2.10.0.post4、CANN9.1.0；torch_npu精确git5dd8ef3f9b375b5ae4a83538d5785754148c3302。通过`source/pyproject.toml`、`source/setup.py`恢复Qlib依赖；不自动升级冻结栈。数据为自备合法Qlib Alpha158中国股票数据，路径由正式YAML及原协议确定。数据、权重、优化器和内部张量不在Git。

构建、加载及恢复步骤见RESUME.md。二进制不能跨栈冒用，重建SHA可能不同，须保留原身份记录并经专业审核建立新的构建身份，不能静默修改历史入口常量。
