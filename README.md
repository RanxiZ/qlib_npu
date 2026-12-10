# GRU研发阶段保存 — 2026-12-10

本分支精度尚未完成对齐，禁止将研究候选替换GSPEC-16。仅GRU工程快照；未新增训练、设备实验、编译或核心算子研发。原始研发记录保留原时点语义，当前权威状态见RESEARCH_STATUS.md。

- `qlib/`：冻结Qlib工程（MIT LICENSE保留），GRU模型、两层RNN、Weighted MSE、clip/Adam和初始化源码；正式配置`restore/npu.yaml`，seed **20261123**。
- `runs/GSPEC-16/formal.py`：验证底座完整入口。
- `runs/GRU-FullCompatibility-V1/qrun_request/run.py`：已完成FIFO144的完整研究入口，非未接通qrun的候选。
- `restore/native_act_v2/`：实际生产294add包装层及源码闭包；与历史native_bias目录旧包装层明确分离。
- `runs/GRU-FullCompatibility-V1/cannbot_queue_fix/implementation/`：RNA Host队列修复、CMake与原始worker；最新有效worker另在`worker_correction/queue_worker.py`。
- `runs/GRU-P02-I-20261202/project/precision_diagnosis/`：实际专业角色调用、证据、独立Reviewer与未完成契约规格。

环境：Linux Ascend950PR/dav-3510，Python3.12.13、PyTorch2.10.0、torch_npu2.10.0.post4、CANN9.1.0；torch_npu精确git5dd8ef3f9b375b5ae4a83538d5785754148c3302。通过`pyproject.toml`、`setup.py`恢复Qlib依赖；不自动升级冻结栈。数据为自备合法Qlib Alpha158中国股票数据，路径由正式YAML及原协议确定。数据、权重、优化器和内部张量不在Git。

构建、加载及恢复步骤见RESUME.md。二进制不能跨栈冒用，重建SHA可能不同，须保留原身份记录并经专业审核建立新的构建身份，不能静默修改历史入口常量。

## 标准qrun交付入口（已通过完整验收）

默认实现为GRU_GSPEC16，复用冻结GRU_NPU与GSPEC-16训练/评估计算作用域；不是FullCompatibility-V1。配置完整包含SignalRecord、SigAnaRecord、PortAnaRecord，seed20261123、n_epochs200、patience10保持冻结。新交付适配已通过独立审核、新GitHub克隆wheel安装和FIFO214完整标准qrun验收。

基础Linux/Ascend950PR环境准备Python3.12.13、CANN9.1.0、Torch2.10.0、torch_npu2.10.0.post4及原合法Qlib cn_data。请遵守原数据权限；本仓不分发数据。冻结环境已有Qlib依赖时，可隔离安装：

```sh
source /usr/local/Ascend/cann-9.1.0/set_env.sh
git clone --single-branch --branch qlib_npu_GRU_wip_20261210 https://github.com/RanxiZ/qlib_npu.git /workspace/qlib
cd /workspace/qlib
python3.12 -m venv --system-site-packages .venv
. .venv/bin/activate
GRU_CLONE_ROOT="$PWD"
python -m pip wheel . --no-deps --no-build-isolation --wheel-dir ../gru-wheelhouse
python release/professional/verify_wheel.py ../gru-wheelhouse/*.whl
python -m pip install --no-deps --no-index --force-reinstall ../gru-wheelhouse/*.whl
unset PYTHONPATH
cd examples
qrun --delivery-check-only "$GRU_CLONE_ROOT"
cd ..
cd examples
qrun benchmarks/GRU/workflow_config_gru_Alpha158.yaml
```

Qlib主机Cython扩展需C++编译器、Cython、numpy和setuptools-scm；不需要为默认GSPEC-16构建研究RNA/NativeAct动态库。共享设备实际执行必须由现有FIFO守卫调度上述qrun，不能绕过守卫。依赖不齐时按pyproject.toml安装到隔离环境，禁止隐式升级冻结Torch/CANN。数据默认/root/.qlib/qlib_data/cn_data，可依据合法部署更正provider_uri，其他冻结参数不变。验收原始记录及标量摘要见release/DELIVERY_ACCEPTANCE.md。
