# P04-Q1 FIFO144真实完整结果

**完整执行成功，业务精度全部14项绝对误差扩大，研发分流C，不晋级。** GSPEC16/唯一A100/全部历史裁决未改。没有编译、A100、额外上传或第二次qrun。

|项目|实测|
|---|---|
|获批入口SHA|66a5b3486a5ea8a2e6d262ea8e3b96893fcdb595ced06a29c1245a145605b2df，上传前后及标量导出时一致|
|已加载RNA新库SHA|ce8a8861e41a1fb31496b2e285aa11b087ef33cceb7d2a57cc585b2ca6e5d18e|
|Recorder|115bc9b201374fd4891e63d8f5351ecd，独立/workspace/gru_alignment/fullcompat_v1_qrun_20261202/mlruns|
|qrun端到端|306.5169302597642秒|
|FIFO含进程启动退出总任务|310.5058219851926秒|
|FIFO排队|1.3857580432668328秒|
|退出/设备|0，tainted=false，timed_out=false，物理0000:91:00.0，释放后无残留设备PID|
|自然训练|15轮，最佳零基4，9210实际参数更新；未指定15轮或epoch4，patience10/max200保持原配置|
|阶段|训练/逐轮评估/验证/最佳恢复/预测/回测全部完成|
|预测|261207条，871日，float32 score|
|回测|871个交易日，2017-01-03至2020-07-31|
|最佳恢复后的保存产物|params.pkl，515830B，SHA97b80cb525788fee8bac3ebaaa35b694b2465520e54d9baeefe89293f44edcbe；只读哈希，没有在FIFO外加载NPU模型|
|14指标4/5/6/7/8|8/5/0/0/0，GSPEC为10/10/3/2/2|
|四信号/十回测|0改善4退化 / 0改善10退化，相对A100绝对误差；原有IC6和两项drawdown7/8成果不保留|
|正式资格|没有达到完整精度，不建立P05精度底座，不做P06性能进化或正式稳定性验收|

训练实际使用FullCompatibility-V1组合：两层NativeAct-V2、既有投影、L1 FP32循环投影、双路RNA唯一权重梯度；每个训练batch均断言两路RNA调用。初始化权重/首批数据匹配冻结seed20261123，原Loss、Adam、clip3及自然选择不改；train_eval/valid/predict仍为GSPEC原D MixedProjection。层入口断言NPU FP32，原模型首更新日志确认设备/梯度为NPU，未见非预期CPU回退或替代训练路径；未运行Profiler，不宣称全算子trace级证明。

每批清理的是独立审计clone，在原train_epoch完成该步后执行；未修改原dW返回/参数槽位，未加同步。Host仍持有输入输出闭包并recordStream。完整9210步执行正常提供有限生产路径证据，不等同所有异步调度或每步数值对mature逐位证明。第二批独立参考缺口保持，不把业务退化单独归因于clear。

目标CPU预检通过。补充审计曾在inspect动态加载cell类时打印失败，批准脚本自身preflight已成功；保留cpu_audit_initial.log并完成原SHA脚本--preflight退出0，未用设备额度重跑纠正。Qlib在独立非Git输出目录自动git快照告警，但未中断；实际代码与库用SHA独立绑定。无新的数值/设备异常记录。

训练MSE四位区间15/15、五位15/15；验证四位15/15，五位13PASS/1FAIL/1UNKNOWN。A100/GSPEC未舍入MSE缺失，最大真实绝对误差UNKNOWN；candidate对A100最大误差包络：训练[3.369420263e-7,1.3369420263e-6]，验证[6.919972343e-7,1.6919972343e-6]。完整每轮六列原值/日志、误差包络及4至8位判定见TRAJECTORY.md/result.json，不能从六位舍入日志恢复真实六至八位一致性。

正式B仍377.617秒、GSPEC368.52604887261987秒，正式453.141硬限及A100/NPU≥1.3不改。本次单次研究T/B≈0.811714、A100单次/T≈1.639089、GSPEC/T≈1.202302，仅描述一次端到端观测，不构成正式性能或稳定性通过，更不能补偿精度退化。

CANNBot上一轮Host实际改源与成熟RNA继续复用；本轮没有新核、编译或性能调优。Codex完成单文件部署、身份/生命周期审核、实际CPU预检、一次完整qrun、标量及产物身份提取、独立冻结评分器复核。后续官方case恢复Scope/Numerical/Reviewer，对全部14项退化及真实计算边界提出最小证据申请，禁止以一次组合失败关闭全部已证实机制。

GRU-R1限定组件已向ALSTM发布，路径及SHA见../../GRU-R1-20261202/release_manifest.json；第二批参考、唯一历史根因strong candidate及ALSTM独立shape/Attention验收边界保留，不升级R2/R3资格。完整结果和本轮诊断另发交接事件。

## 官方后续诊断及具体新申请

已实际恢复同一官方插件，P04独立attempt完成Scope Reducer→Numerical→Reviewer，REVIEWED。旧P01-M最终裁决不改。结论仅确认组合业务退化，RNA、生命周期、L0或阶段混用的具体因果仍insufficient evidence。每批clear未见明确提前释放原梯度源码问题，但9210步及调用计数不替代逐步mature参考。

下一项是单条连续两步的观察取证，补第二批input/recurrent dW各自相对same-operand mature的误差和CPU-double原值RMS，同时记录raw/clip/Adam/m/v/param/RNG。所有比较在当前Adam后进行，失败禁止下一次更新；不冒称当前更新前阻断。持有Trace与循环局部变量、CPU读回均改变生命周期/时序，原始无观察行为仍UNKNOWN。

具体单文件second_batch_evidence.py SHA5e1af9619f74216b47f47edc38668a119a8b18ae427fb9ffc12b89d23ed21f33，目标/workspace/gru_alignment/fullcompat_queue_fix_20261201/second_batch_evidence.py，一次共享FIFO120秒、最多2隔离更新、零编译/A100/qrun。仅本地AST及独立源码/SHA审核完成，目标实际CPU导入/上传/设备均未执行；request.json待新授权。

官方Reviewer：/Users/zranxi/Projects/qlib-npu/z30084427/gru_phase2/runs/GRU-P02-I-20261202/project/precision_diagnosis/GRU-P01-M-20261202/attempts/P04-Q1-FIFO144/final_report.md。角色回执及原文SHA见同目录role_dispatch.json、numerical_role_receipt.json、reviewer_receipt.json。
