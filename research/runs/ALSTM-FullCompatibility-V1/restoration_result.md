# ALSTM FullCompatibility V1: restored complete foundation

## Actual recovery
Recovered pytorch_alstm_ts.py and npu_rnn.py with exact historical guard SHA24a7f59f... and c7ea94b3.... This restores external Linear/Tanh, two H64 GRU layers,20 steps, full Attention64->32->1/Tanh/Softmax/time sum, output128->1, effective autograd, loss, clip-value3, Adam, best-state reload and original prediction. It is a complete framework implementation, not a hidden historical custom precision kernel.

Historical18/22 eight-digit result is Protocol B: CUDA matmul/cudnn TF32 false and override0, NPU HF32 matmul false; same native Adam. Current formal A0 TF32 flags true and override1. Recomputed unrounded-prefix6/7/8 counts: historical pair20/19/18; B-A100 vs A0=8/8/8; B-NPU vs A0=8/8/8. A0 is never replaced. Prior C-Pilot modified both sides and Adam writeback, so not an A0-correct optimizer.

## Work actually executed
CPU synthetic production-size800x20x20, complete dual-layer sequence and Attention, two independent true Adam updates. Restored expanded GRU vs CPU native GRU: prediction maximum3.725290298461914e-8 then2.9802322387695312e-8; maximum gradient difference1.6763806343078613e-8 then1.4901161193847656e-8. Both have15 finite effective gradient groups and15 Adam states with step1/2. This verifies restored execution/gradient completeness; it does not establish A100 compatibility or business gains. No GPU/NPU work.

## Route choice
Restore the complete historical orchestration as source-pinned correctness foundation, keep NativeActV2 as reusable local component. The two routes share the non-cell model source, so restarting a separate historical framework does not avoid the A0 bridge. Historical restore cost is low and now paid; numerical A0 bridge cost remains UNKNOWN. Blindly dropping V2 or restoring whole FP32 Protocol B cannot solve14 unresolved metrics. No isolated RNA toggle, no candidate promotion.

## Epoch2 evidence
Actual source uses strict val_score>best_score, deepcopy(state_dict), load_state_dict(best_param) before torch.save; predict consumes the same model in eval/no_grad and original16000 chunks. qrun124 has13 epochs, best2, all26 sampler hashes match A0, final COVERAGE and artifacts. MLflow status3/FINISHED end1796110814966 matches07:40:14.966 async completion; group guard fires07:40:18.274. This rules in normal source selection/load flow, not tensor-level provenance. No epoch2 parameter snapshots with a matched production-load witness were archived. Actual weight-vs-predict causal split is therefore UNKNOWN. Old fixed-weight/FP64 studies concern Protocol B or C-Pilot and cannot silently become A0 attribution.

## FIFO investigation and narrow fix
Past live samples identify151102 as own PGID151062. Final npu-smi returned151102 while /proc lookup returnedNone. Driver/namespace timing, process exit and PID mapping are not fully recorded; historical NSpid is unavailable. Current reader NSpid has one ID, which does not prove historical host/container mapping. No external PID logged does not prove no interference. Retain taint.
Confirmed source defect: same PID is read independently in external and unknown comprehensions, allowing inconsistent identity observations. Added pid_observer.py with one read per PID, PGID/session/start_ticks and namespace evidence;4 local tests pass, vanished still rejects. It is a local fix proposal, NOT deployed to shared FIFO. It does not claim to cure the exit race or relabel124. Shared checks and queue remain unchanged.

## Mature modules and CANNBot
Mature whole-model autograd, Attention, Loss, clip/Adam and NativeActV2 cell can be reused. No new ALSTM operator currently has both a demonstrated necessity and sufficient native Golden. GRU FIFO125 verifies official conversion and production dW parity only in its explicit operands; its effective wiring remains unvalidated. No operator generation/build/board test this round. Future new operator requires native operand/reference pairing and discriminators; do not turn UNKNOWN reduction into requirements.

## Concrete next work / budget
Use restored source, original A0 trace and existing two-step regression as first foundation. Next discriminator must target the joint epoch0..2 weight-formation vs production-path gap; prepare an A0-scope native reference before any linked backward rewrite. No new full qrun request justified yet. Tentative future single zero-update A100 native bounded evidence request<=180s and one950PR integrated two-update request<=240s, each only after exact inputs/output fields and authorization. No device execution authorized or performed now; no repeat RNA qrun. First V1 prioritizes precision;1.3x is not an entry gate.

## Evidence
historical_bridge.json, restored/source_manifest.json, restore_cpu_check.py/log, inventory_v2.json, fifo_readonly.log, pid_observer.py. Model/tensor artifacts remain on owning hosts.
