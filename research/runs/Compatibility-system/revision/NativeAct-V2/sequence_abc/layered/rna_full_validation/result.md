# ALSTM L1InputRNA full numerical review

One authorized qrun, FIFO124, recorder 241086c4cf8a4616b41f96756a4f291a. Natural epochs 13, best zero-based epoch 2. All 26 training/training-evaluation sampler hashes match A0. Initial state, first batch, 15 gradients and optimizer checks passed; final COVERAGE present. Model, predictions and complete backtest artifacts exist.

**NOT PROMOTED; PERFORMANCE NOT QUALIFIED.** FIFO reported unknown_pids=[151102] at process exit, no external PID, then terminated task group. Exit -15, tainted=true, supervisor125. Transient stale npu-smi exit PID is plausible but not proven unique cause. Original collector terminated. Metrics recovered on CPU only from business logs and benchmark report, without reading params/pred/label contents. No retry, no shared queue modification.

All four signal absolute errors worsened vs NativeAct-V2. Only two backtest std errors improved; eight other model backtest errors worsened. Against MSPEC07, IC/ICIR improve slightly and both Rank metrics worsen; only without-cost information_ratio improves among ten backtest metrics. Six-digit count remains 8/22, entirely benchmark/trade; model metrics 0/14. Four-digit total 16->14; five-digit 12->10.

|指标|A100 A0|MSPEC-07|NativeAct-V2|RNA|RNA−A0|绝对误差|一致位数 MSPEC/V2/RNA|
|---|---|---|---|---|---|---|---|
|IC|0.04180606584538365|0.04180972834529634|0.04180926428465784|0.04180959987855789|0.00000353403317424|0.00000353403317424|5/5/5|
|ICIR|0.3227357231726083|0.32277822281099633|0.32277248789779245|0.3227735237545119|0.0000378005819036|0.0000378005819036|4/4/4|
|Rank IC|0.05109123076346863|0.05109445018442835|0.05109867377425056|0.051103415629215554|0.000012184865746924|0.000012184865746924|5/5/3|
|Rank ICIR|0.4171107223356375|0.4171484176835352|0.41718185714356|0.41721748682260135|0.00010676448696385|0.00010676448696385|4/4/3|
|1day.excess_return_without_cost.mean|0.0003379922442083021|0.00033474339164718054|0.00033833658472406366|0.0003424749653245172|0.0000044827211162151|0.0000044827211162151|5/5/4|
|1day.excess_return_without_cost.std|0.004052842041045352|0.004065165231387343|0.004072277070621571|0.004069706825261548|0.000016864784216196|0.000016864784216196|4/4/4|
|1day.excess_return_without_cost.annualized_return|0.08044215412157589|0.07966892721202896|0.08052410716432715|0.0815090417472351|0.00106688762565921|0.00106688762565921|1/3/2|
|1day.excess_return_without_cost.information_ratio|1.2865762668291245|1.2703467714304804|1.2817405396156762|1.2982376036468204|0.0116613368176959|0.0116613368176959|1/2/1|
|1day.excess_return_without_cost.max_drawdown|-0.062419967634753715|-0.06233098574987889|-0.06233098574987889|-0.062299397536914575|0.000120570097839140|0.000120570097839140|3/3/3|
|1day.excess_return_with_cost.mean|0.00016059621642260875|0.0001574721514482507|0.00016102446800557685|0.00016494027438113316|0.00000434405795852441|0.00000434405795852441|4/5/5|
|1day.excess_return_with_cost.std|0.00405235967719563|0.00406477930899767|0.0040719611521740345|0.00406942607922481|0.00001706640202918|0.00001706640202918|4/4/4|
|1day.excess_return_with_cost.annualized_return|0.03822189950858088|0.03747837204468366|0.03832382338532729|0.03925578530270969|0.00103388579412881|0.00103388579412881|2/3/2|
|1day.excess_return_with_cost.information_ratio|0.6113864404021587|0.5976614833248558|0.6100658648440597|0.625290783240568|0.0139043428384093|0.0139043428384093|0/2/1|
|1day.excess_return_with_cost.max_drawdown|-0.08369247274485625|-0.08506257302913593|-0.081519532500624|-0.08144836053714243|0.00224411220771382|0.00224411220771382|2/2/2|
|1day.benchmark.mean|0.000477148947538808|0.000477148947538808|0.000477148947538808|0.000477148947538808|0|0|all/all/all|
|1day.benchmark.std|0.012295153923332691|0.012295153923332691|0.012295153923332691|0.012295153923332691|0|0|all/all/all|
|1day.benchmark.annualized_return|0.11356145143508911|0.11356145143508911|0.11356145143508911|0.11356145143508911|0|0|all/all/all|
|1day.benchmark.information_ratio|0.598698930195947|0.598698930195947|0.598698930195947|0.598698930195947|0|0|all/all/all|
|1day.benchmark.max_drawdown|-0.37047892808914185|-0.37047892808914185|-0.37047892808914185|-0.37047892808914185|0|0|all/all/all|
|1day.ffr|1.0|1.0|1.0|1.0|0|0|all/all/all|
|1day.pa|0.0|0.0|0.0|0.0|0|0|all/all/all|
|1day.pos|0.0|0.0|0.0|0.0|0|0|all/all/all|

## MSE

A0 raw epoch values and exact errors remain UNKNOWN. A0 columns below are rounded six-digit displays only. Conservative four-place interval verdict: train13/13, valid13/13.

|epoch|A0 train display|RNA train raw|A0 valid display|RNA valid raw|stage train/valid|
|---|---|---|---|---|---|
|0|0.992361|0.992360953648046|0.995014|0.9950128656938659|PASS/PASS|
|1|0.988058|0.9880574873607396|0.994384|0.9943834549320552|PASS/PASS|
|2|0.983710|0.9837095941788792|0.993116|0.9931164531708888|PASS/PASS|
|3|0.980261|0.9802616257845503|0.998334|0.9983344956301848|PASS/PASS|
|4|0.976013|0.976012764657504|0.997789|0.9977917929288291|PASS/PASS|
|5|0.970005|0.970004812308126|1.000354|1.0003531833076555|PASS/PASS|
|6|0.964658|0.9646569913751227|1.005881|1.0058809673995688|PASS/PASS|
|7|0.958428|0.958426369793084|1.008226|1.0082284858189396|PASS/PASS|
|8|0.950094|0.9500884762855011|1.014862|1.0148657625043112|PASS/PASS|
|9|0.943410|0.9434051391861598|1.021126|1.0211283113069602|PASS/PASS|
|10|0.936226|0.9362200253050648|1.030049|1.0300747502587972|PASS/PASS|
|11|0.929214|0.9292041956423707|1.030344|1.030344994901337|PASS/PASS|
|12|0.920596|0.9205930756859244|1.040233|1.0402105961180965|PASS/PASS|

Epoch12 validation: A0 interval [1.0402325,1.0402335], RNA1.0402105961180965; both four-place prefix1.0402. This repairs the historical V2 stage failure, but does not satisfy business precision.

## Timing: observed, tainted; no performance acceptance

Queue 63.16382115799934s; qrun275.74s; FIFO task275.81459652166814s. Train total98.91641893237829s; training-set evaluation91.82700403686613s; validation32.49373661912978s; all remaining initialization/prediction/backtest/exit 52.50284041162581s. Data initialization log11.870s; best-model log to prediction-save log0.972s includes saving and is not isolated inference timing; backtest progress approximately8s. Other exact stage timings UNKNOWN.

Observed A100/RNA 1.495019382080771741495611808; MSPEC07/RNA 1.255312975991876405309349387; NativeActV2/RNA 1.012366722274606513382171611. Historical A100412.236644414952s, MSPEC07346.140s, V2279.150s. These tainted observations do not certify1.3x.

## Decision and next task

MSPEC07 remains formal base; preserve NativeActV2 and RNA evidence. Do not promote RNA. Close repeated isolated RNA switches. Start ALSTM-FullCompatibility-V1 evidence inventory: trace external Linear/Tanh -> L0 -> L1 -> attention/output -> loss -> effective gradients/Adam. Distinguish confirmed operand conversion from UNKNOWN accumulation and reduction, using only existing sources and archives first. Prepare minimal discriminators tied to 14 unresolved business metrics before any new operator request. CANNBot official workflow must lead necessary operator implementation; this turn generated no operator, build or board test. No automatic device experiment.

## Handoff

Published ALSTM-L1InputRNA-Qrun124-Result-20261201; receivers pending. Received GRU-FullCompatibility-V1-Inventory-20261201 with local evidence read and ALSTM receipt written. Adopt scope methodology, not GRU arithmetic.
