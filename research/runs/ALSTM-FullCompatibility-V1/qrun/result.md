# ALSTM FullCompatibility-V1 complete precision qrun141

Single approved qrun, clean0,taintedfalse,timed_outfalse; recorder c9197dfcb75e4b2e85d77e5a76ece955. All26 sampler hashes match formalA0; common initial state and first update verified, finalCOVERAGE present. Natural13 epochs,best zero-based2, matchingA0/MSPEC07/NativeActV2. No other device run or automatic retry.

## Decision

Do not promote. Six-digit business8/22, all benchmark/trade; model-related0/14. Signal digits5/4/3/4. Compared to historical RNA14 model metrics:11 absolute errors improve,3 worsen; vsNativeActV2 onlyIC/ICIR improve,11 worsen,1unchanged. VsMSPEC07 4improve,9worsen,1unchanged. Mature double-sided conversion and effective wiring are valid retained components, but sparse correctness did not close business gap. FormalMSPEC07/A0 and FIFO124taint unchanged.

|指标|A100 A0|MSPEC-07|NativeAct-V2|FullCompatibility-V1|FullCompatibility-V1−A0|绝对误差|一致位数 MSPEC/V2/FullCompatibility-V1|
|---|---|---|---|---|---|---|---|
|IC|0.04180606584538365|0.04180972834529634|0.04180926428465784|0.041808533553538724|0.000002467708155074|0.000002467708155074|5/5/5|
|ICIR|0.3227357231726083|0.32277822281099633|0.32277248789779245|0.32276597156222303|0.00003024838961473|0.00003024838961473|4/4/4|
|Rank IC|0.05109123076346863|0.05109445018442835|0.05109867377425056|0.051101350003438774|0.000010119239970144|0.000010119239970144|5/5/3|
|Rank ICIR|0.4171107223356375|0.4171484176835352|0.41718185714356|0.417191017870117|0.0000802955344795|0.0000802955344795|4/4/4|
|1day.excess_return_without_cost.mean|0.0003379922442083021|0.00033474339164718054|0.00033833658472406366|0.00034215278992968885|0.00000416054572138675|0.00000416054572138675|5/5/4|
|1day.excess_return_without_cost.std|0.004052842041045352|0.004065165231387343|0.004072277070621571|0.004075353136816615|0.000022511095771263|0.000022511095771263|4/4/4|
|1day.excess_return_without_cost.annualized_return|0.08044215412157589|0.07966892721202896|0.08052410716432715|0.08143236400326595|0.00099020988169006|0.00099020988169006|1/3/2|
|1day.excess_return_without_cost.information_ratio|1.2865762668291245|1.2703467714304804|1.2817405396156762|1.2952193292825671|0.0086430624534426|0.0086430624534426|1/2/1|
|1day.excess_return_without_cost.max_drawdown|-0.062419967634753715|-0.06233098574987889|-0.06233098574987889|-0.06233098574987889|0.000088981884874825|0.000088981884874825|3/3/3|
|1day.excess_return_with_cost.mean|0.00016059621642260875|0.0001574721514482507|0.00016102446800557685|0.00016478630701607046|0.00000419009059346171|0.00000419009059346171|4/5/5|
|1day.excess_return_with_cost.std|0.00405235967719563|0.00406477930899767|0.0040719611521740345|0.0040749751547943264|0.0000226154775986964|0.0000226154775986964|4/4/4|
|1day.excess_return_with_cost.annualized_return|0.03822189950858088|0.03747837204468366|0.03832382338532729|0.03921914106982477|0.00099724156124389|0.00099724156124389|2/3/2|
|1day.excess_return_with_cost.information_ratio|0.6113864404021587|0.5976614833248558|0.6100658648440597|0.6238563993713757|0.0124699589692170|0.0124699589692170|0/2/1|
|1day.excess_return_with_cost.max_drawdown|-0.08369247274485625|-0.08506257302913593|-0.081519532500624|-0.081419652721403|0.00227282002345325|0.00227282002345325|2/2/2|
|1day.benchmark.mean|0.000477148947538808|0.000477148947538808|0.000477148947538808|0.000477148947538808|0|0|all/all/all|
|1day.benchmark.std|0.012295153923332691|0.012295153923332691|0.012295153923332691|0.012295153923332691|0|0|all/all/all|
|1day.benchmark.annualized_return|0.11356145143508911|0.11356145143508911|0.11356145143508911|0.11356145143508911|0|0|all/all/all|
|1day.benchmark.information_ratio|0.598698930195947|0.598698930195947|0.598698930195947|0.598698930195947|0|0|all/all/all|
|1day.benchmark.max_drawdown|-0.37047892808914185|-0.37047892808914185|-0.37047892808914185|-0.37047892808914185|0|0|all/all/all|
|1day.ffr|1.0|1.0|1.0|1.0|0|0|all/all/all|
|1day.pa|0.0|0.0|0.0|0.0|0|0|all/all/all|
|1day.pos|0.0|0.0|0.0|0.0|0|0|all/all/all|

## MSE

A0 exact raw MSE/errors remainUNKNOWN. A0 columns are original rounded displays only. Conservative four-place log-interval verdict all26 PASS. Epoch12 valid1.0402174868290954 vsA0 interval[1.0402325,1.0402335], common prefix1.0402.

|epoch|A0 train display|Candidate train raw|A0 valid display|Candidate valid raw|four-place train/valid|
|---|---|---|---|---|---|
|0|0.992361|0.992361098002308|0.995014|0.9950129228584108|PASS/PASS|
|1|0.988058|0.988057781904953|0.994384|0.9943838390672964|PASS/PASS|
|2|0.983710|0.9837097757903096|0.993116|0.9931164877559441|PASS/PASS|
|3|0.980261|0.9802614566227745|0.998334|0.9983343546336632|PASS/PASS|
|4|0.976013|0.9760124073333808|0.997789|0.9977922663903809|PASS/PASS|
|5|0.970005|0.9700047111204776|1.000354|1.0003538287952884|PASS/PASS|
|6|0.964658|0.9646568991390182|1.005881|1.005881945366591|PASS/PASS|
|7|0.958428|0.9584248696126307|1.008226|1.0082287452816552|PASS/PASS|
|8|0.950094|0.9500881639247628|1.014862|1.014869358369738|PASS/PASS|
|9|0.943410|0.9434050991956515|1.021126|1.02113426871435|PASS/PASS|
|10|0.936226|0.9362180082409067|1.030049|1.030079287913566|PASS/PASS|
|11|0.929214|0.9292001906473282|1.030344|1.0303466986043892|PASS/PASS|
|12|0.920596|0.9205835412460571|1.040233|1.0402174868290954|PASS/PASS|

## Timing

End-to-end qrun500.21s; FIFOtask500.2633800627664s; queue1.36283047683537s. Train320.1768297366798s;training-set evaluation93.74111098609865s;validation33.48297709878534s;remaining initialization/prediction/backtest/exit52.8090821784362s. No isolated exact prediction/backtest wall available. Phase timers observational; leaf-hook zero-gradient checks include synchronization cost and remain correctness guards, not optimized production timing.

A100412.236644414952/candidate500.21=0.8241271554246256572239659343x;MSPEC07346.140/candidate=0.6919893644669238919653745427x;V2279.15/candidate=0.5580656124427740349053397573x. Clean single research runtime, not stability/performance acceptance; final1.3x unmet, first precision candidate was allowed slower runtime.

## Remaining actual work

Retain complete linked implementation and nativeRNA/dW evidence, but do not claim FullCompatibilityV1 business completion. Next source-first work targets actual uncorrected forward and upstream contributions: original externalLinear/Tanh, recurrent projection/data-gradient library boundaries and full Attention/output paths. Use officialLinear/Autograd/Blas/cuDNN chain plus existing paired real-H trace to choose linked scope; do not assume universalRNA or blame all onGRU. No isolated RNA toggle repeats, no new qrun or device request in this completion. No full-cuDNN-tree precondition. Only a demonstrated missing mature behavior becomes CANNBot module task. This roundCANNBot new source/build/tuning0; reused mature components and independent model integration. No new operator necessity proven from final metrics alone.

## Handoff

PublishedALSTM-FullCompatibility-V1-Qrun141-Result-20261202. ExistingGRU139 evidence reuse event received; no component arithmetic transplanted. Peer acknowledgement pending.
