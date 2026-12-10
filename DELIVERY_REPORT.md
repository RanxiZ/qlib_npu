# 标准qrun真实交付验收

PASS：从实际GitHub分支新目录clone、按README在独立venv构建安装完整Qlib wheel，examples标准qrun完整执行。不是新候选/调参/优化，不改变MSPEC07正式底座。

- 已验代码commit：c4d3053ff57017c82b3aad276b2e2bd9bb156775；后续仅文档/CPU验收汇总工具更新，qrun完整模型及兼容源码保持相同SHA。
- FIFO211，exit0/tainted=false/timed_out=false，排队1.3769302414730191秒，任务363.8596890438348秒，qrun进程363.80秒，释放后PIDs为空。
- 自然13轮，最佳零基2；预测261207条，回测871日。
- recorder `d97d9f81faac4b0e90c10ac3b969ce49`；产物 `/workspace/ALSTM_delivery_accept_20261210/qlib/examples/mlruns/580025804752640889/d97d9f81faac4b0e90c10ac3b969ce49/artifacts`。
- 原始完整日志 `/workspace/ALSTM_delivery_accept_20261210/full_fifo_qrun.log`；安装日志 `/workspace/ALSTM_delivery_accept_20261210/install.log`。
- 默认MSPEC07全阶段L0输入投影作用域，不是TrainOnly或141；下游两层GRU/Attention/输出/Loss/clip/Adam/自然选模未改。
- 原生A0完整精度仍未对齐；不以此次交付结果启动新性能进化。任务时间不替换正式历史基准。

## 22项业务原值与底座对照

|指标|历史MSPEC07原值|本次原值|精确相同|八位保护|
|---|---|---|---|---|
|IC|0.04180972834529634|0.04180972834529634|True|PASS|
|ICIR|0.32277822281099633|0.32277822281099633|True|PASS|
|Rank IC|0.05109445018442835|0.05109445018442835|True|PASS|
|Rank ICIR|0.4171484176835352|0.4171484176835352|True|PASS|
|1day.excess_return_without_cost.mean|0.00033474339164718054|0.0003347433916471806|False|PASS|
|1day.excess_return_without_cost.std|0.004065165231387343|0.004065165231387348|False|PASS|
|1day.excess_return_without_cost.annualized_return|0.07966892721202896|0.07966892721202898|False|PASS|
|1day.excess_return_without_cost.information_ratio|1.2703467714304804|1.270346771430479|False|PASS|
|1day.excess_return_without_cost.max_drawdown|-0.06233098574987889|-0.062330985749879025|False|PASS|
|1day.excess_return_with_cost.mean|0.0001574721514482507|0.0001574721514482507|True|PASS|
|1day.excess_return_with_cost.std|0.00406477930899767|0.004064779308997673|False|PASS|
|1day.excess_return_with_cost.annualized_return|0.03747837204468366|0.03747837204468366|True|PASS|
|1day.excess_return_with_cost.information_ratio|0.5976614833248558|0.5976614833248552|False|PASS|
|1day.excess_return_with_cost.max_drawdown|-0.08506257302913593|-0.08506257302913578|False|PASS|
|1day.ffr|1.0|1.0|True|PASS|
|1day.pa|0.0|0.0|True|PASS|
|1day.pos|0.0|0.0|True|PASS|
|1day.benchmark.mean|0.000477148947538808|0.000477148947538808|True|PASS|
|1day.benchmark.std|0.012295153923332691|0.012295153923332691|True|PASS|
|1day.benchmark.annualized_return|0.11356145143508911|0.11356145143508911|True|PASS|
|1day.benchmark.information_ratio|0.598698930195947|0.598698930195947|True|PASS|
|1day.benchmark.max_drawdown|-0.37047892808914185|-0.37047892808914185|True|PASS|

14项原值完全相同，8项回测统计有末位差异；不归因具体计算机制、不做新数值研究。八位规则为原始Decimal字符串ROUND_DOWN，非浮点乘整截断。

## 逐轮MSE记录边界

标准实现仅打印六位负MSE score；原始未舍入MSE没有新增保存，继续UNKNOWN，不能从显示值补造。

|零基epoch|训练MSE六位显示|验证MSE六位显示|未舍入原值|
|---:|---|---|---|
|0|0.992361|0.995013|UNKNOWN|
|1|0.988057|0.994384|UNKNOWN|
|2|0.983710|0.993116|UNKNOWN|
|3|0.980262|0.998336|UNKNOWN|
|4|0.976013|0.997791|UNKNOWN|
|5|0.970005|1.000354|UNKNOWN|
|6|0.964658|1.005879|UNKNOWN|
|7|0.958426|1.008226|UNKNOWN|
|8|0.950089|1.014863|UNKNOWN|
|9|0.943404|1.021126|UNKNOWN|
|10|0.936217|1.030065|UNKNOWN|
|11|0.929207|1.030341|UNKNOWN|
|12|0.920594|1.040191|UNKNOWN|

## 实际准备步骤及预检修正

仓库根cwd运行严格venv身份检查时，CANN基础PYTHONPATH的当前目录项使其选中同一克隆的源码，检查先行拒绝，没有初始化NPU。已将README/RESUME改为在实际examples目录执行检查；随后全部qrun/Qlib/适配类/基础模型来自本次venv，底层SHA匹配，npu_initialized=false。模型接口mock12项独立通过，随后唯一完整qrun通过。

结果汇总曾额外假定pred/label存储顺序相同、22项原值逐值相等而拒绝；实际逻辑索引经sort完全相同。汇总现保留原始差异和严格/八位双口径，不修改结果或重跑训练。原始产物留原端，GitHub仅元数据/业务标量，不含权重/数据/内部张量。

完整运行通过不等于模型可无限线程并发安全：兼容dispatch和flag为进程全局，沿原单线程模型计算约束。现有业务精度、正式性能/稳定性目标与未完成A100取证维持RESEARCH_STATUS中的边界。
