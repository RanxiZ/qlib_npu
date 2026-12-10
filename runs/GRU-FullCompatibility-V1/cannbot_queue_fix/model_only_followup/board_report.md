# P01-M FIFO143 actual result and independent Reviewer decision

One approved task; clean exit0,taintedfalse,timedoutfalse; 50.812443188391626s; queue1.4413883984088898s. CPU actual import/library load PASS. Two real isolated updates; no compilation/A100/qrun; FIFO13920 cases reused.

|Boundary|input RMS|recurrent RMS|scope|
|---|---|---|---|
|FIFO131 observed fixedU vs paired mature|0.08535253662733808|0|historical verdict preserved|
|FIFO143 fixedU vs paired mature|0|0|returned and collected full tensors, retained refs|
|FIFO143 original fixedU|same full SHA as observed paired mature|same full SHA as observed paired mature|original path before retained observation|
|FIFO143 realLoss before Adam|0|0|returned and collected full tensors, initial-state batch|

## Two actual updates
|step|Loss|GSPEC16 Loss|first4 predictions|audited step seconds|
|---|---|---|---|---|
|1|1.0422556760900925|1.0422572134050554|[0.020488176494836807, 0.1940772831439972, 0.18562285602092743, 0.2188616544008255]|0.20328985061496496|
|2|0.9878546424002331|0.9878538410393363|[0.09438522160053253, -0.03885691985487938, -0.02646070532500744, 0.22441352903842926]|0.01377952378243208|

Both steps:10 raw/clip/m/v/param tensor groups archived as hashes/statistics; RNA edges2 unique, clip clamp3,Adam10 slots step1/2,RNG unchanged. No historical full tensor errors can be reconstructed from hashes. Summary .double on NPU was downgraded to FP32; these are approximate on-device summaries, not CPU FP64 errors. Paired RNA error stats explicitly copied tensors toCPU before .double and are valid.

FIFO126 comparison: step1 all53 hashes equal; step2 48/53 equal. Changed input-L1 raw/clip/m/v/param. Step2 raw RMS old~0.0007329816 vs new~0.0014442089, on-device FP32 summary only. Equal two Loss/predictions does not imply equal second Adam update: forward preceded that update. Historical run qualification is not retroactively changed. Second update did not capture a separate same-operand matureRNA result; no claim of such proof.

Current original fixedU outputs match observed reference full hashes, so evidence is stronger than merely differing role fingerprints. Still distinguish this bridge, retained-source/gate lifetime, CPU readback and existing candidate dW snapshots. h.step contains whole-step timing synchronization; no new sync or returned clone was introduced as a fix. Whole unobserved model scheduling and all possible asynchronous schedules are not proven.

## A100 archived four-coordinate error, not full tensor/same internal operands
|tensor|GSPEC16 RMS|FIFO126 RMS|FIFO143 RMS|
|---|---|---|---|
|sequence|2.0501896212344035e-05|1.260004054319717e-05|1.260004054319717e-05|
|final|2.236539655200051e-05|1.1398233688744366e-05|1.1398233688744366e-05|
|dX|5.221322687612614e-07|5.408494121692598e-07|5.408494121692598e-07|
|d.weight_ih_l0|0.00013298266293566775|0.00012942964389733218|0.00012942964389733218|
|d.weight_hh_l0|3.1599440172141455e-06|3.5209254562293283e-06|3.5209254562293283e-06|
|d.bias_ih_l0|0.00014864937950253174|0.00015123979623746055|0.00015123979623746055|
|d.bias_hh_l0|6.586810021989781e-05|6.779519741723261e-05|6.779519741723261e-05|
|d.weight_ih_l1|3.220184413774109e-05|0.17000065365228398|1.666192024920267e-05|
|d.weight_hh_l1|1.883961896700186e-05|6.608402146491913e-06|6.608402146491913e-06|
|d.bias_ih_l1|1.5191940203149018e-05|1.2536428842875729e-05|1.2536428842875729e-05|
|d.bias_hh_l1|1.301798633830331e-05|6.877093051617343e-06|6.877093051617343e-06|

8 GRU gradient sample groups:5 improved3 degraded vsGSPEC16;2head gradients have no fixedU A100 reference. All10 realLoss gradient A100 full tensor benefits UNKNOWN. No model CPU Golden was run; reuseFIFO139 CPU dyadic Golden only within its scope.

CANNBot actual previous source repair retained: RunOpApiV2 queue, captured Tensor/stream,allocator recordStream,worker deviceguard; RNA body unchanged. Current Codex work: single approved upload, restored correct launchcwd, actual CPU import and library identity, oneFIFO task,independent archive checks. No kernel source change or new binary.

Reviewer has completed the official workflow: tested P01-M scope PASS; Host contract defect and tested operator/fixedU/initialLoss integration closed within that scope. Full model schedule/second-step numerical correctness remains limited; causality for every old symptom is strong candidate, not verified unique root. Sufficient basis for one exploratory P04-Q1 application, not execution. See ../../../../GRU-P02-I-20261202/project/precision_diagnosis/GRU-P01-M-20261202/final_report.md and ../../../qrun_request/request.json.
