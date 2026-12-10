# 标准qrun完整交付验收

结论：ENGINEERING_END_TO_END_PASS。实际GitHub新clone源码commit51963d336a7c03afceabd03627d9ff20f5dae050，默认GSPEC16；FullCompatibility-V1仍为不晋级研究候选。最终追加提交仅记录和文档，不改变已测计算源码/配置。

- 路径：/workspace/gru_delivery_acceptance_corrected_20261210/qlib
- 安装：冻结Python3.12.13/system-site-packages隔离venv，完整wheel（239源码+2主机Cython扩展）经核验安装，不升级Torch/CANN。
- 真实预检：examples cwd的qrun --delivery-check-only通过，全部已加载79模块归属和源码字节核验，NPU未初始化。
- 完整命令：cd上述目录/examples；激活.venv并source CANN后，由原共享FIFO守卫执行qrun benchmarks/GRU/workflow_config_gru_Alpha158.yaml。
- 工单FIFO214：exit0，task343.1692904923111秒/queue1.4075671592727304秒，无超时/争用，干净释放。
- 自然15轮，best零基4；完整训练、验证、预测、Signal/SigAna/Port分析完成；261207预测/871交易日。
- Recorder：de4633ce1c0342cbbb5d207819445f6d，experiment754093389226239560。
- 结果路径：上述目录/examples/mlruns/754093389226239560/de4633ce1c0342cbbb5d207819445f6d。权重/数据/优化器/预测表不入Git，身份与标量见recorder_summary.json。
- 14项业务对既存GSPEC16八位向零截断14/14，最大绝对差4e-15；不是相对A100六位新达标。

保留首次FIFO213入口失败（exit1/6.321254秒、无训练更新），并修正完整包发现/实际CLI加载门禁；不是模型数学修复。总执行343.169290+6.321254秒小于900秒，未新增候选、A100或研究算子编译。正式原生性能基准仍377.617秒，不能以此次验收耗时重定义。

证据：corrected_qrun_receipt.log、corrected_fresh_clone_cpu.log、recorder_summary.json、business_baseline_comparison.json及professional/final-delivery-review.md。逐样本预测预览脱敏边界、原件路径和SHA见RAW_LOG_BOUNDARY.json。

未完研发：A100完整业务六位尚未实现；FullCompatibility-V1退化根因OPEN。第一项恢复研发任务仍为CANNBot L0_VJP_contract_spec的saved-state/真实Loss上游生产者绑定准备；不重跑旧RNA/Host实验。当前新增研发暂停，无自动设备预算。
