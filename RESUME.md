# 从GitHub恢复

```sh
git clone --single-branch --branch qlib_npu_GRU_wip_20261210 https://github.com/RanxiZ/qlib_npu.git gru-wip
cd gru-wip
python3 restore/check_snapshot.py
```

不要在恢复检查中运行训练脚本。主机静态检查不要求安装NPU，不构成设备正确性新证据。

1. 在合法950PR环境恢复冻结Python/Torch/torch_npu/CANN版本，按setup.py安装Qlib与依赖；正式YAML数据路径需已有授权数据，显式seed20261123。不得下载权重替代自然训练。
2. `python3 restore/layout.py /workspace/gru_alignment`仅构造源码目录映射，不构建、不加载NPU、不训练。先在临时目录试运行，并检查LAYOUT_MANIFEST.json。已有目标文件仅相同字节可复用，冲突立即停止。不要覆盖共享FIFO守卫或正式recorder。
3. NativeAct构建入口为restore/native_act_v2/build.sh，RNA为cannbot_queue_fix/implementation/build.sh和CMakeLists；未来编译需独立资源许可及CANNBot专业工作流，当前未执行。使用新环境编译不能承诺原二进制SHA复现。原库不上传，按专业身份变更审核更新研究副本加载身份；不能拿旧缓存冒充。
4. GSPEC-16：/workspace/gru_alignment/gspec16_trainonly/formal.py，加载source冻结模型及candidates.py；正式配置为GRU-N01_qf3bn2t1/npu.yaml。评估路径与原底座一致。
5. FullCompatibility：fullcompat_v1_qrun_20261202/run.py，cwd要求fullcompat_effective_20261201_v1，依赖candidate/effective_vjp/real_steps/real_sequence、frozen_qlib和native_bias。FIFO144真实入口保留原身份硬校验；实际执行必须独立输出recorder且通过共享FIFO批准预算，不能直接绕守卫运行。layout只恢复已明确的源码，不恢复数据/二进制。
6. 专业环境：从https://github.com/hicann/cannbot及https://github.com/hicann/cannbot-skills获取RESEARCH_STATUS固定commit，依据当时官方Quickstart恢复model-train-precision-diagnose1.0.0。实际角色/调用/Reviewer记录在runs/GRU-P02-I-20261202；不得将安装等同重新执行。恢复时核当前客户端能力并披露通用桥限制，不虚称原生hooks/msProbe。
7. 第一项研发任务：由CANNBot继续L0_VJP_contract_spec的相同保存前向状态S/相同真实Loss上游go生产者能力绑定；缺真实向量不得凭SHA重构。异步Host限定接入问题已具139/143/147板测，不机械重复。无新的执行预算。

外部证据按EXTERNAL_EVIDENCE.json记录位置/SHA在原端验证；不可把A100张量搬到HiDeVLab，也不可借本仓中转。若外部数据/库无法取得，明确恢复阻塞，不能声称完整设备恢复已验证。

## 默认标准入口

当前交付新增默认GRU_GSPEC16标准入口，操作命令见README“标准qrun交付入口”。恢复GSPEC正常使用不再要求执行历史formal.py或手动patch；历史launcher保留仅作原始证据。FullCompatibility-V1仍是未晋级研究候选，其原路径和构建要求与默认路径分开。新标准入口验收状态以release目录及最终交付回执为准。


## 2026-12-10最终交付验收

默认标准qrun已在实际GitHub新克隆中通过完整验收，使用完整wheel安装（不要采用历史editable方案）。准确步骤以README标准入口为准。FIFO213旧安装入口失败被保留，FIFO214纠正后完整通过。详见release/DELIVERY_ACCEPTANCE.md。
