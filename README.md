# ALSTM MSPEC-07 标准qrun交付（研发阶段）

本分支业务精度尚未完成对齐。**默认标准qrun为已有完整运行证据的MSPEC-07**，不是普通原生baseline，也不是未晋升的FullCompatibility-V1。后者与NativeAct-V2、L1InputRNA、双路dW、恢复模型及原生证据完整留存于research/，不能因快而替换默认底座。

## 标准入口
准备基础CANN/Torch环境、恢复获许可数据并安装本分支后：
```sh
cd /workspace/qlib/examples
qrun benchmarks/ALSTM/workflow_config_alstm_Alpha158.yaml
```
完整训练→自然早停/最佳模型→预测→SignalRecord/SigAnaRecord/PortAnaRecord均由YAML与模型类调用。无需研发launcher或临时补丁。**已完成一次真实GitHub新目录克隆后的完整标准qrun验收**：FIFO211、退出0、自然13轮/最佳零基2、261207条预测/871日回测；22项相对MSPEC07八位保持，14项原值完全相同。详见DELIVERY_REPORT.md和DELIVERY_ACCEPTANCE.json。

## 基础环境及安装
目标Ascend950PR、CANN9.1.0、Python3.12.13、Torch2.10.0+cpu配合torch-npu2.10.0.post4；冻结版本在ENVIRONMENT.json。厂商wheel/CANN不随仓库，不默认升级。原数据cn_data从授权原端恢复，禁止经GitHub传数据或权重。
```sh
git clone --single-branch --branch qlib_npu_ALSTM_wip_20261210 https://github.com/RanxiZ/qlib_npu.git /workspace/qlib
cd /workspace/qlib
# 不继承原研发工作区的临时PYTHONPATH；基础环境按厂商说明激活
source /usr/local/Ascend/cann-9.1.0/set_env.sh
/usr/local/python3.12.13/bin/python3.12 -m venv --system-site-packages .venv-alstm
source .venv-alstm/bin/activate
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PYQLIB=0.9.9.dev3+npu.20261103 python -m pip install --no-deps --no-build-isolation .
cd examples
python ../tools/verify_standard_entry.py
qrun benchmarks/ALSTM/workflow_config_alstm_Alpha158.yaml
```
基础环境须已有原版numpy/Cython/setuptools/setuptools-scm及requirements-frozen.txt中的依赖；pip安装构建的是Qlib CPU数据扩展，默认MSPEC-07不需新自定义NPU共享库。NativeAct/FullCompatibility额外源码及原构建配方保留但不被默认qrun偷偷加载。配置保留Alpha158筛选20特征/T20、seed20261123、原分割/参数/自然早停及回测；只有model.module_path连接自包含MSPEC07适配类。

共享设备运行必须在现行FIFO独占租约中执行，上述qrun是任务体；普通用户不得绕过队列并发占卡。完整验收不是新精度候选、优化或新基准。

## 材料
- 根qlib/：实际完整Qlib与MSPEC07接入；examples/：标准冻结配置。
- runtime/：此前保存的原始实际源码、seeded.yaml与NativeAct release历史快照，非标准入口依赖。
- research/：此前有效研究、失败裁决、22业务原值/逐轮MSE及真实CPU/设备回执；rules/与AGENTS保留长期约束。
- RESEARCH_STATUS.md：底座/候选/精度/性能及未完成事项。RESUME.md：标准恢复和接续顺序。
- EXTERNAL_EVIDENCE.json、MANIFEST.sha256、THIRD_PARTY.md：禁传内容索引、文件身份及许可证。

### 数据准备边界
数据不是仓库依赖文件，也不随公开分支分发。使用获授权的冻结cn_data副本，恢复到`$HOME/.qlib/qlib_data/cn_data`（本次验收原机为`/root/.qlib/qlib_data/cn_data`），至少包含calendars/day.txt、instruments/csi300.txt及features/。不要用最新下载数据静默替代冻结样本；分割/20特征/处理器均以标准YAML为准，历史初态与真实首批指纹在research/runs/native_seed_20261123。基础依赖准备后，默认MSPEC07额外只需正常构建安装本分支Qlib的CPU扩展，无临时补丁或未声明自定义动态库。
