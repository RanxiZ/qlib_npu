# 当前真实研发状态

保存日期2026-12-10；最后本分支已有实证为2026-12-02 FIFO177。没有宣称此后新增设备成果。

1. 唯一A0 recorder `b4d9ae54eb4143b99a5f6449f3f05260`，seed20261123，历史502.408556秒。原始业务值、轨迹及比较见`runs/GRU-FullCompatibility-V1/qrun_request/{scalar_export.json,comparison.md,TRAJECTORY.md}`及历史runs；格式化MSE仅按区间判断，缺raw保持UNKNOWN。
2. GSPEC-16 recorder `de447b0b0e1f415989dd434e26eaaba1`，368.5260488726秒，信号连续位数6/5/5/5；14项4/5/6/7/8位10/10/3/2/2，自然15轮/best零基4。源码GRU_NPU SHA c1493c69421f8ff71c1df706969b4b050675a6dc0e824fa3a72ff74f61531594，npu_rnn c7ea94b3293ea04b390befa15f86eac1ee13ad0f381879ba021a63c59f4610eb。
3. FullCompatibility-V1是组合研究候选：NativeAct-V2、既有投影、L1 FP32循环投影、双RNA唯一有效dW边。训练改变，评估/验证/预测保留GSPEC。FIFO144完整qrun clean0，306.516930秒，自然15/best4/9210更新/261207预测/871交易日，recorder115bc9b201374fd4891e63d8f5351ecd。14项全部误差扩大，8/5/0/0/0，不晋级；性能研究值不重定义正式B377.617秒。
4. NativeAct-V2生产包装SHA294add41787b4392c4fcc3dcc7d70aee6d8d6e7cd22def2ea6b330bb6985b380，源码manifest73f039b5…；manifest实际标记manual-ascendc，不能把全部历史组件归为CANNBot新研发。门控ATen/SM80参考、数学Golden与cuDNN完整训练证据分开。实际torch_npu current_stream调用链已研究，不能类推旧RNA stream(false)缺陷。
5. CANNBot实际RNA Host修复l1_dw_rna_reg.asc SHA c246571ade451f1b7b38d734aa9e0941a0acd6a719c44d210ba9ebbbbe59f2f0，原库ce8a8861e41a1fb31496b2e285aa11b087ef33cceb7d2a57cc585b2ca6e5d18e。RNA主体未改，RunOpApiV2、Tensor闭包、Storage recordStream、worker device guard。FIFO135编译成功但worker cube_math_type(None)入口失败，后纠正保持配置、非擅改精度模式。
6. FIFO139 20/20设备用例、88份保留输出双参考匹配，181.5541816279秒用户接受；不重复。FIFO143正常fixedU input RMS从0.08535253662733808到0、recurrent0，初态Loss反向和2更新通过；不是全部历史唯一根因证书。
7. FIFO147 25.447345秒/2更新，同操作数两批4组returned/raw/matureRNA误差0，第2批输入原值RMS0.0014442088523900453；关闭限定参考缺口，历史0.000733唯一原因UNKNOWN，不等于A100训练梯度对齐。
8. FIFO163 23.525336秒/零更新，L0单因素影响完整序列/预测/9梯度，不能隔离局部导数因果。FIFO177 24.488263秒/零反向更新，B两层SHA门禁通过；顶层4点与A同值，native RMS1.2600040543e-5；末状态4点1.1400727696e-5，缺A对照，不判改善。此采样分支已关闭。
9. 专业训练诊断1.0.0已真实安装/加载4Skills，并执行Primary/Scope/Numeric/Reviewer；经披露generic Codex角色桥，非原生Claude hooks、非msProbe。CANNBot commit8f85393b0a1d3ffc547c28caa35a46a0298715f4；skills ac7e9c906b5b30a969f54e51f840ad94720864e6。实际报告保留；第三方插件源码按固定官方来源恢复，不上传未授权副本。ascendc-ops-perf-evolution未真实开展正式进化。
10. 未解：完整14项业务退化根因，native saved-state/真实Loss adjoint生产者绑定、完整L0局部导数与传播差异。下一项为专业`L0-B-NativePoints-Approved/L0_VJP_contract_spec.md`能力/生产者绑定准备，尚非执行就绪脚本，不盲改核。
11. 不重开：孤立HF32开关、已关闭独立L1循环投影完整训练路线、重复RNA数学反推、139/143/147/163/177旧实验、同候选144完整qrun。不能据组合失败否定所有组件。
12. 当前暂停新研发。全部历史设备额度已用完；0新增上传至设备/编译/A100/训练/qrun权限，GitHub保存授权不能转移。共享FIFO守卫不可改。
13. 外部原始证据与SHA见EXTERNAL_EVIDENCE.json。权重/预测张量仍在原合法存储；A100与HiDeVLab禁止交换。保留源代码与标量并不授权将数据经GitHub中转。正式性能约束T/B≤1.10目标、≤1.20及453.141秒上限、A100/NPU≥1.3，以正式中位数验收。


## 标准入口交付（2026-12-10）

默认GRU_GSPEC16已接标准Alpha158 YAML，完整wheel子包发现和真实CLI无训练身份门禁已修复。FIFO213训练前全局包误载失败；FIFO214在真实GitHub新克隆51963d3完成，exit0/343.169290秒/queue1.407567秒，15轮best4，261207预测/871日，recorder de4633ce1c0342cbbb5d207819445f6d。14业务对既存GSPEC16均八位截断一致（非对A100全部六位）。此为工程恢复验收，不是新精度/性能研发；未新增核或A100。
