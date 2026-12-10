# Numerical diagnosis — official numerical mismatch role

Disposition: E01, limited to archived finite initial-forward discrepancy. No verified ALSTM-specific numerical root cause is established. This is a completed offline numerical-role assessment, not a successful full Preflight, repeated stable R0 reproduction, new tensor compare, or business precision acceptance. Primary must obtain independent Reviewer disposition.

## Evidence contract and grade

Formal Golden remains A0 recorder `6a6385578a6b46b69c3ddfed80dcbd58`; Protocol B is not substituted. FIFO141 complete business failure is confirmed: 15/10/8/8/8 at 4–8 digits, 0/14 model metrics at six digits; unchanged candidate is not promoted. MSPEC-07 and historical tainted124 stay frozen. FIFO140 correctness evidence and141 natural13/best2 are usable at their documented scopes. A0 exact epoch MSE remains UNKNOWN.

Read official numerical role, numerical-mismatch SKILL and tool-semantics reference. Applied source/paired-evidence branches; no msProbe CLI/import/install/compare branch invoked because this local interpreter is neither actual runtime and no new dump is authorized. Referenced tool thresholds are not substituted for ALSTM business criteria. No remote/file transfer/compile/device/optimizer/qrun occurred. No new CPU wholemodel verification occurred. Syntax checking diagnostic Python is not operator/kernel compilation.

|Boundary|Actual evidence|Highest supported conclusion|Unclosed distinction|
|---|---|---|---|
|External Linear/Tanh|E09 actual upstream has three operand fingerprints, P/X32samples; `unsupported` explicitly states no strictly paired real950PR X; complete.cross_device_strict_real_input UNKNOWN because archivedX differs|P-beforeTanh is an observed sampled boundary, not established Linear rootcause|Exact inputs/W/b/layout pair; casting/multiply/accumulate/bias; independent same-P Tanh and backward|
|GRU forward/backward|E09 A100 dual/split identical H,dX,dh0,externalgrad/db but nonzero dW differences; E07 controlledRNA bothL1paths20/20|Native dW is path/shape sensitive; controlledL1 conversion confirmed|Not complete production accumulationtree; do not transferL1 rule toL0|
|Same-real-H wholehead|E07 sameH/weights and native replay; prediction RMS6.188359946201489e-8,max2.7567148208618164e-7,748/800unequal; U RMS6.690027988204497e-11,max6.693881005048752e-10|Measured native wholehead arithmetic sensitivity|Not isolated firstLinear/Tanh/softmax/reduction/readout cause, not NPU same-H defect, not business contribution|
|Attention+last branch|E14 fullsource cat(laststate,context), both paths differentiable; E05 linked140 correctness|Mathematical two-path relation and scoped actual wiring proven|Actual branch vectors/merge dtype,ordering,alias and paired native15grad behavior locally absent|
|Best2 train/predict|141 best2/source bestload/normalcompletion|Natural selection and complete precision failure confirmed|Byte-identical actual loadedweights and sameweight crosspath predictions not established|

No fingerprints were converted to nonexistent MAE/RMS/ULP. E09 raw archived records directly confirm `unsupported` and paired dual/split statistics; those are A100 architecture-path comparisons, not cross-NPU accuracy. No absence of a local tensor proves absence on the original host. E08 original false scope gate remains untouched; separately excluding `Memset(Device)` from associated compute-name sets is a collector analysis, not numerical equivalence.

## Highest-priority actual branch specification

Actual E14 graph: inputLinear20->64/Tanh, full two-layerGRU64,T20, Attention64->32/Tanh/32->1/SoftmaxT, context=sum(alpha*H,T), Z=cat(H[:,-1,:],context), Linear128->1, actualLoss. Thus mathematical U_total=U_attention+scatter_last(U_last). This equation establishes neither native addition order nor bitwise result.

Reviewed `joint_loss_probe.py`: hooks retain the actual same-forward H,alpha,Z; actualLoss generates dZ. Two selective seeds partition dZ at64, so no random/unit U or sumLoss replacement is present. Backward-to-H queries stop at H and do not intentionally traverse upstream linked parameter backward. The totalU parameter VJP is traversed exactly once. Zeroed sibling branches still execute; selective-VJP branch sums are not evidence of the original unpartitioned scheduling. A nonzero residual alone would not prove missing edges; compare finite rounding, observer effect and the original graph first.

Concrete diagnostic repair performed: added capture of the five head parameter gradients and a10upstream+5head count gate. Prior version only returned10upstream parameter gradients. Head-only autograd.grad is pruned at head parameter leaves and does not request GRU parameter gradients. Upstream prefix names `net.fc_in.` and `rnn.` match E14 restored model. Diagnostic compiled as source only; it has NOT run on actual data and is not Golden. It requires actual ALSTM module, exact Loss signature, mode and provenance; no synthetic fallback. Native engine behavior still requires approved execution validation.

DirectLoss-vs-totalU upstream parameter comparison remains UNKNOWN. Existing Role guards forbid a second parameter backward on the same forward. That pair must use separately qualified equivalent graphs with identical weights, input/order, RNG, mode, saved values and deterministic path; never bypass the guard. Head5+upstream10 collection is not proof that optimizer consumes identical values; use existing140 receipts for known consumption and later observe any changed candidate at approved scope.

## Actionable outcome

`repair_specs.json` contains six narrowed specifications C1/C2/D1/D2/D3/E1, each with actual operands, true upstream, native Golden scope, current NPU evidence, mature reuse, named CANNBot route, exact change boundary, validation and minimum evidence. `evidence_gap_matrix.json` maps all requested deliverables A–I. There is no evidence-supported ALSTM-specific production arithmetic replacement ready for immediate kernel generation. MatureRNA stays reused; publicGRU mechanisms stay with public owner. This is not a claim that every mechanism must be solved before a useful candidate is allowed.

Immediate authorized work completed is archive comparability/source audit and diagnostic/spec correction. Next most informative acquisition is samegraph trueLoss branch evidence D2. First inspect existing original-host artifact inventory through a separately approved access path; only absent paired fields justify new zero-update capture. Do not repeat140/141, run broad mode grids, deploy sharedGRU, or collect blanketnetwork tensors. Future requests must separately authorize access/upload/compile/device as actually needed. Full natural training becomes appropriate after a numerically useful ALSTM repair or accepted public component passes necessary true-forward/effective-backward/model integration; repeated unchanged141 has no basis.
