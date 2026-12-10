# MSPEC07 standard-qrun delivery acceptance review

Verdict: **PASS_FOR_STANDARD_QRUN_DELIVERY**, limited to this single accepted run and its archived results. Official frozen Reviewer role resumed through the disclosed Codex bridge; Review section not-applicable, no symptom Skill, no new numerical diagnosis or operator claim.

## Actual checked evidence

Read acceptance_result.json, collect_acceptance.py, local standard_full_qrun_exit_20261210.log, standard_fifo_preflight_20261210.log, collection failure log, prior adapter review, published-source receipt and local Git commit contents. Independently recomputed all 22 Decimal comparisons: 14 original strings represent exactly equal values; all22 truncate identically at eight decimal places with ROUND_DOWN; largest absolute difference is 1.4E-15. Four signals are exactly equal. This is a comparison to MSPEC07, not formal A100 A0 acceptance.

Independently checked four installed-source SHA values in the collection result against local files and git show c4d3053ff57017c82b3aad276b2e2bd9bb156775: adapter, verbatim projection helper, frozen full model and frozen npu_rnn all match. No numerical-source drift was found in this checked closure.

Local raw FIFO tail confirms exit0, tainted=false, timed_out=false, task363.8596890438348 seconds, final physical0000:91:00.0 healthOK/PIDs[] and ticket211 lease release. Preflight raw records current guard and empty active/queue inventory. Collector result records queue1.3769302414730191 seconds and qrun363.80 seconds. Natural13 epochs/bestzero2,261207predictions/871days and full Signal/SigAna/PortAna artifacts are recorded in the collector summary.

## Evidence boundaries

After the first local tail review, root supplied existing raw text originals under local delivery/standard_acceptance_evidence_20261210/: full_fifo_qrun.log, install.log, import_identity_examples.json, qrun.seconds and full_qrun.exit. Reviewer actually read these, confirmed the single FIFO211 acquisition/exit/release, epochs0..12 and best2, installed wheel success and examples-cwd sys.prefix imports of branch Qlib/adapter/base/RNN plus qrun. The real installed-entry identity preflight reports NPU not initialized. The full raw text closes the earlier tail-only evidence limitation. Artifact vector contents were not independently deserialized by this reviewer; their counts/index and scalar exports remain supported by the actual CPU collector source/result. params.pkl was hashed as opaque bytes only; its differing archive SHA does not prove different or identical parameter tensors. Pred/label indices are logically equal after sorting; original storage order differs. It is incorrect to claim original ordering or serialized bytes identical.

Two CPU-side collection assertions originally assumed identical pred/label order and then exact equality of all22; retained failure logs are evidence of summary-tool corrections, not new device runs. Current collector preserves every actual scalar difference and does not assert all22 exact. No second qrun was requested by this review.

Per-epoch raw MSE remains UNKNOWN; six-place displayed negative score strings cannot become exact raw MSE or eight-place proof. This single run is neither multi-run stability nor formal performance/A100 precision promotion. Rounded/business equivalence to the protected MSPEC07 baseline supports functional packaging acceptance only. Existing warnings in logs are retained.

## Acceptance and remaining administrative work

The standard command and branch commit identify the delivered installed MSPEC07 path. The previously reviewed adapter scope remains unchanged. Accept one-run standard-entry functional delivery at checked commit; retain MSPEC07/A0 protections and separate remaining precision research. Later commits may add docs/results/tools only without invalidating the checked numerical closure; any numerical change needs new identity review. Root manages final publication/privacy and evidence transfer, not this reviewer.
