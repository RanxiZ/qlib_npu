# Single standard-qrun execution gate

RUN_GATE_PASS, limited to the one authorized standard qrun. This is the frozen official standalone general-verifier engineering role under the compatibility host, not native plugin support or E01 training diagnosis. No build/test/device probe was repeated by this review.

Direct evidence: read `target_cpu_preflight.log`, parsed its final actual JSON, and independently recomputed the three previously signed source SHA256 values. JSON reports passed, torch2.10.0+cpu, Qlib from `/workspace/gru_delivery_acceptance_20261210/qlib/qlib/__init__.py`, all clone/venv/qrun/frozen hash/full config/parameter/optimizer/RNG/CPU forward/pickle/phase checks and npu_execution false. The reviewed e414 script asserts NPU uninitialized after registration, after imports and before reporting success. These CPU operations have now actually passed; this does not establish NPU arithmetic.

Engineering identity evidence is explicitly attributed: root coordinator reports actual GitHub push, ls-remote and new clone all at `f3db8874d3820771ea30751504a0353900ffeb2f`, successful isolated editable host-Cython installation, fresh examples without old mlruns/records, and unchanged existing exclusive FIFO guard. Verifier did not independently query remote Git or inspect the physical guard. Root must preserve those already verified conditions through launch. Any identity mismatch, stale record, changed guard, CPU failure or occupied device outside FIFO is STOP; do not run another unguarded command.

Signed final sources:

- `delivery_gru_20261210/qlib/contrib/model/gru_gspec16.py`: `ab4ca9b43e37ac6dacfc8dedca073b999f24debec673517f0343ce1fff1e5e7e`
- `delivery_gru_20261210/examples/benchmarks/GRU/workflow_config_gru_Alpha158.yaml`: `3cb826bc0b938965cb6407c6d1cfdcfcb60fbc2b21b48136afdba2ee30c93757`
- `delivery_gru_20261210/release/professional/cpu_preflight.py`: `e414ea1ca978796b7d1a9f4155d8314bcd4ba7ee5ca362cc2049920b2065d715`

Use the existing authorized target environment and standard user qrun entry unchanged:

```sh
source /usr/local/Ascend/cann-9.1.0/set_env.sh
source /workspace/gru_delivery_acceptance_20261210/qlib/.venv/bin/activate
cd /workspace/gru_delivery_acceptance_20261210/qlib/examples
/workspace/gru_delivery_acceptance_20261210/qlib/.venv/bin/python /workspace/.model_device_queue/v1/run.py --kind npu --index 0 --model GRU --task gru-gspec16-standard-qrun-delivery --task-seconds 900 -- qrun benchmarks/GRU/workflow_config_gru_Alpha158.yaml
```

The root coordinator executes and archives the guard evidence. Exactly one authorized natural-training qrun with 900-second hard protection; no A100, new kernel, candidate, tuning or additional run. Default remains GSPEC16, not FullCompatibility. No override of training stopping, data or seed. If the guard cannot enforce the original exclusive resource and timeout contract, STOP. Complete NPU qrun, six-decimal business metrics and end-to-end acceptance remain PENDING/NOT_RUN. This limited gate does not supersede their acceptance requirements.

Final archived-engineering evidence addendum: independently read `git_remote_clone_receipt.json` and raw `target_identity_gate.log` before launch. Actual push exit0, GitHub clone exit0, remote/clone HEAD f3db8874d3820771ea30751504a0353900ffeb2f; all three target source hashes equal signed hashes. Raw identity gate prints NO_OLD_MLRUNS and guard SHA256 afb11c083f4daa4fd1844003d3ef3fa99241ea7b7d6f9bc999e359be1208f1d6. This upgrades the earlier coordinator-only attribution to actual reading of archived evidence; physical guard enforcement and launch remain coordinator responsibilities. RUN_GATE_PASS confirmed for the single specified command.
