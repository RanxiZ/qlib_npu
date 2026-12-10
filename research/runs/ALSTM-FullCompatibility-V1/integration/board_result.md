# ALSTM FullCompatibility V1 FIFO140 result

One approved task only; clean exit0,taintedfalse,no timeout; physical0000:91:00.0. Queue1.3760903114452958s,leased task26.071798913180828s; fixed-U clone zero updates and candidate two actual updates. No baseline rerun,A100 or qrun.

Fixed-U returned slots/reference, retained output after A-B/B-A calls,nonoverlap passed. Four full192x64 dW outputs across two real updates exactly match independent numerical operand conversion plus mature local FP32MatMul,max error0. Original dW branch zero checked, unique role replacement reaches correct raw gradient. Both updates15 finite gradients,clip clamp3,Adam1/2 andCPU/NPU RNG pass. No extra synchronization/clone fix added. References include planned host readback for audit, so this is not proof of all unobserved async schedules.

## A0 raw point comparison

|metric|A0|V2|FullCompatibilityV1|absolute error|decimal prefix|
|---|---|---|---|---|
|first_prediction|-0.0039338618516922|-0.003914275672286749|-0.003932750318199396|0.000001111533492804|5|
|first_loss|1.0192515843997432|1.0192513069930393|1.0192516398054885|5.54057453E-8|6|
|gru1.H|-0.012240026146173477|-0.012239222414791584|-0.01224004290997982|1.6763806343E-8|7|
|grad.before.rnn.weight_ih_l1|-4.179097231826745e-05|-4.178583913017064e-05|-4.179362440481782e-05|2.65208655037E-9|8|
|grad.before.rnn.weight_hh_l1|2.0628047423087992e-05|2.0628474885597825e-05|2.0629640857805498e-05|1.593434717506E-9|8|

Loop dW point is worse vsV2 (4.27462509833e-10 ->1.593434717506e-9), but improves vs historicalRNA2.693923306652e-9; input dW improves vsRNA5.322362994775e-9 ->2.65208655037e-9. These few points do not describe whole A0 tensors; do not expand research merely to improve8-digit points.

## Full local archive comparison

First complete hidden sequences/prediction/Loss equal historicalRNA: zero difference, confirming forward preserved. After one actual update, step2 vsRNA H1 RMS1.8369206530489306e-6,max3.631412982940674e-5; prediction RMS6.64095696188199e-7,max2.086162567138672e-6; Loss0.9932714691113023 vsRNA0.9932715598975809. Same-device trajectory change is not an A0 gain claim. New full comparison toMSPEC07/V2 and15 raw gradients is in board_archive_comparison.json. Full A0 prediction/sequence/gradient error remainsUNKNOWN.

## Runtime and qrun decision

Audited update1=0.29742033779621124s,update2=0.10623668786138296s; includes independent reference,host readback and checks. Not production training speed or end-to-end acceleration. CANNBot new kernels/build/tuning0; matureRNA/MatMul suffice for verified operation. No new operator defect found. Full native accumulation unknown does not block exploratory natural training.

Ready to REQUEST one900s sharedFIFO complete precision qrun using identical linked modules, original evaluation/validation/predict,natural early stopping/best. Isolated qrun/run.py prepared with per-batch hook cleanup; syntax compiled,not deployed or executed. Must actual-import preflight before authorized launch. No22 business metrics yet. PreserveMSPEC07,A0,FIFO124taint and original native dispatch raw gate.

## Handoff

PublishALSTM-FullCompatibility-V1-FIFO140-CleanPass-20261202; peer acknowledgements pending. Reuse already approved archived baselines; do not repeat them.
