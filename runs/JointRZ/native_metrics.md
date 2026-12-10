# 原生 A100 对 N01 的误差

差值方向为 N01 减原生 A100。回测的 mean 和 std 取每日超额收益均值与样本标准差。每档 Decimal 单独舍入。

|指标|原生 A100|N01|有符号差|六/七/八位|
|---|---:|---:|---:|---|
| IC|0.029291602022519465|0.029288103739234385|-0.000003498283285080|FAIL/FAIL/FAIL |
| ICIR|0.2332399205313488|0.2332169055085696|-0.0000230150227792|FAIL/FAIL/FAIL |
| Rank IC|0.04088750658368071|0.040891080589377064|0.000003574005696354|FAIL/FAIL/FAIL |
| Rank ICIR|0.3335932839909357|0.3336727750050702|0.0000794910141345|FAIL/FAIL/FAIL |
| 1day.excess_return_with_cost.mean|0.00016320613088451243|0.00015288737128863665|-0.00001031875959587578|FAIL/FAIL/FAIL |
| 1day.excess_return_with_cost.std|0.004718138344300478|0.004710199515981037|-0.000007938828319441|FAIL/FAIL/FAIL |
| 1day.excess_return_with_cost.annualized_return|0.038843059150513955|0.036387194366695526|-0.002455864783818429|FAIL/FAIL/FAIL |
| 1day.excess_return_with_cost.information_ratio|0.533647251059|0.5007498047181094|-0.0328974463408906|FAIL/FAIL/FAIL |
| 1day.excess_return_with_cost.max_drawdown|-0.12958890361158812|-0.12958890361158812|0E-17|PASS/PASS/PASS |
| 1day.excess_return_without_cost.mean|0.00034662210290025195|0.00033630251683854935|-0.00001031958606170260|FAIL/FAIL/FAIL |
| 1day.excess_return_without_cost.std|0.004718581724902069|0.004710498589577238|-0.000008083135324831|FAIL/FAIL/FAIL |
| 1day.excess_return_without_cost.annualized_return|0.08249606049025997|0.08003999900757475|-0.00245606148268522|FAIL/FAIL/FAIL |
| 1day.excess_return_without_cost.information_ratio|1.133269628582748|1.1014168543563423|-0.0318527742264057|FAIL/FAIL/FAIL |
| 1day.excess_return_without_cost.max_drawdown|-0.10634137317468367|-0.10634137317468367|0E-17|PASS/PASS/PASS |

固定 A100 自然选模 params.pkl、原 seeded.yaml、261207 个相同索引、871 日。A 的预测逐值复现原生 recorder。B 单独关闭 cuDNN TF32，保留 cuDNN 及 matmul TF32；C 再关闭 matmul TF32。B、C 的 14 项结果相同，其中十项回测原值与 N01 一致，四项信号仍有残差。N01 采用设备展开的双层 FP32 GRU，matmul HF32 关闭。两端权重独立训练。

A100 同 checkpoint 的 B 对 A 有 9245 个股票日的名次改变，11 日 Top50 成员改变、66 日持仓成员改变，2019-06-19 首次持仓、订单和成交出现差异。每日组合收益改变量绝对值均值 4.619428807576385e-5，最大 0.0027145977471209615；每日成本对应为 6.010496789561506e-7 和 4.53225624819487e-5。此组逐日统计仅适用于 B 对 A。双端正式结果的收益和成本序列指纹不同，benchmark 序列指纹相同。首次持仓分歧当天 N01 换入 SH601211，原生 A100 换入 SZ002475。B 与 N01 的日内交易路径全同仍缺逐项证据。

八项回测汇总的数值变化在 A100 固定权重下即可重现。剩余信号差仍混有训练后权重和设备推理效应，不能从不同主机、不同权重的对照中唯一分摊。

证据见 gru/runs/GRU_PROTOCOL_ABC_01/a100.log、gru/tools/precision_abc.py、gru/baselines/decision_01.json、gru/baselines/npu_replay_summary.txt、NativeQualification/scores.json。
