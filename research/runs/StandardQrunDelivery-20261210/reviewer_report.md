# MSPEC07 standard qrun independent review

Verdict: **PASS_FOR_DELIVERY_VALIDATION**. Review section: **not-applicable**. This is faithful packaging of an already measured calculation, not a new E01/E02/E04/E08 diagnosis, verified numerical root, operator audit or precision acceptance. The installed unchanged official Reviewer role was actually loaded through the approved Codex role bridge, not native permission hooks; no symptom Skill or symptom reviewer contract was loaded.

## Evidence and implementation scope

Reviewed the archived MSPEC07 run.py and first_layer implementation, new adapter/helper, frozen full model/rnn, seeded and standard YAML, dependency-free check and installed-entry identity tool. The helper is byte-identical to archived SHA36de0397a4bcc0c418626f508eb05af73776164066e5760bd7a27a4ab22748fe. Frozen pytorch_alstm_ts.py and npu_rnn.py remain byte-identical to runtime snapshots. Standard YAML is exactly seeded.yaml with only model.module_path changed to qlib.contrib.model.alstm_mspec07.

The original run activates the helper at first train_epoch and leaves it through subsequent evaluation and production prediction. New fit scope activates earlier, but no GRU invocation occurs before the same first batch. It covers training, train-set evaluation, validation, natural stopping and best restoration. Predict re-enters the identical scoped calculation; the gap between fit and predict contains no model forward. This preserves the actual numerical scope rather than converting it to TrainOnly. Only the owned rnn.weight_ih_l0 three-dimensional projection sets HF32; recurrent two-dimensional and L1 paths retain FP32. The original helper finally resets the global flag before backward.

No model parameters, RNG consumption, loader, Loss, clipping, Adam, early stopping, weight-selection or prediction/backtest implementation is overridden. No context, hook or lock is stored on the instance, so no new closure/lock serialization requirement is introduced. Prediction binds the restored wrapper instance's own RNN. Cleanup restores module dispatch and flag on normal return and exception. Non-NPU and globally enabled-HF32 environments fail closed rather than silently selecting another version. No old workspace absolute path or custom .so dependency is introduced by this adapter.

## Independent local validation

Independently executed python3 tools/delivery_validation/check_mspec07_adapter.py: PASS, 12 declared interface/flag/restoration/config/identity checks. This is dependency-free mocking, not real Torch autograd, model serialization, device arithmetic, successful CPU full-model test or complete training verification. Installed identity verifier reviewed: requires branch import under sys.prefix, original model/rnn SHA, seed/module and qrun path, and no initialized NPU. Its target environment execution is still required.

## Limits and acceptance gate

The module dispatch and matmul flag are process-global. RLock serializes adapter fit/predict operations only; unrelated direct module calls from another thread are not protected. The validated deployment remains the archived single-threaded model-operation scope (DataLoader workers are not model execution). Do not advertise unrestricted concurrent model safety. New native ops, HF32 correctness and asynchronous execution were not tested here.

Proceed only after private repository/branch publication or explicitly authorized isolated handoff, clean clone/wheel installation identity checks and the separately authorized single complete standard qrun. Root manages those operations. The reviewer did not run devices, SSH, uploads, builds, qrun or Git publication. Public push is not approved while repository privacy is unresolved. Complete natural training and business scores, rather than this review, determine delivered behavioral acceptance.

No source fix requested. Historical MSPEC07 reference and failed141 research candidate remain unchanged; this decision does not promote a new numerical candidate.
