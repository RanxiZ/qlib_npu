# GSPEC16 installable model engineering delivery

Status: executed; independent Verifier judgment pending. This task reuses only the frozen official generic `general-executor` engineering role at `plugins-official/ops-registry-invoke/skills/ops-registry-invoke/agents/general-executor.md` under the Codex compatibility host. It does not claim native client support, complete operator plugin execution, E01/E02 diagnosis, new numerical research, kernel development, NPU validation, or end-to-end acceptance. The official online checks and frozen 1.0.0 boundary are recorded in `official_online_check_20261210.json`; no plugin/stack upgrade was performed.

## Implementation and frozen semantic mapping

`qlib/contrib/model/gru_gspec16.py` exports `GRU_GSPEC16`. Parent `GRU_NPU` initializes parameters and Adam exactly once. A parameter-free network wrapper registers the same `rnn`, then the same `fc_out` objects, preserving names, order and optimizer parameter references. It does not allocate random tensors or reconstruct the optimizer. Frozen `GRU_NPU.py`, `npu_rnn.py` and `restore/npu.yaml` retain their exact SHA256 identities.

- `formal.py` phase tracking becomes per-model context state with exception-safe restoration. `train_epoch` explicitly enters `train`; successive `test_epoch` calls label `train_eval` and `valid`; `predict` enters `predict`. Training dispatch depends only on that explicit phase, never on the generic module training flag.
- Training uses `_mixed_fused_layer`, whose executable body is AST-identical to `Acceleration/candidates.py:mixed_fused_layer`: input projection has no bias and permits HF32 iff width is 64 (width 20 remains FP32); recurrent projection permits HF32; the previous false flag is restored before mature `aten._thnn_fused_gru_cell`, which receives both biases once. No FullCompatibility path is included.
- All nontraining phases execute the frozen `npu_rnn.gru_layer_forward` code object with a private `F.linear` namespace, exactly the construction used by formal.py. Projection allows HF32 iff `weight.shape[1] == 64`; elementwise gate order and expressions stay frozen. This binding never replaces the module global function.
- Before every NPU layer, assert HF32 is false. A `finally` block restores false. Readout is the original `fc_out` module after that restoration.
- Layer iteration and dropout placement reproduce `npu_rnn.rnn_forward`; CPU tensors use that original CPU path. Parent constructor still rejects absent NPU. CPU preflight is a wiring test, not a CPU training fallback or device evidence.
- Parent train clipping, Adam updates, data loading and shuffling, inference cache, natural best selection, state restore, and prediction lifecycle are inherited without override except bounded phase contexts. The wrapper stores no closures or FunctionType instances as model attributes; module-level evaluation function lookup supports normal model serialization.
- Standard `examples/benchmarks/GRU/workflow_config_gru_Alpha158.yaml` differs from the complete frozen YAML in precisely three fields: model class, model module, and provider URI `~/.qlib/qlib_data/cn_data`. All seed, feature order, workers, processors, segments and backtest records remain present. The restore file is unchanged.

## Self checks and limits

Actual local static checks passed: both new Python files compile, three frozen SHA identities match, mixed fused executable AST equals its historical candidate, and YAML text equals the exact three-field replacement. All source hashes are in `adapter-receipt.json`.

Actual `/usr/bin/python3` is Python 3.9.6. Without additional path, torch import fails with ModuleNotFoundError. With the suggested existing `/private/tmp/gru_vjp_cpu_deps`, torch resolves only as an incomplete namespace (no `__version__`) and PyYAML is missing. No actual complete model import/CPU tensor execution or pickle runtime success is claimed. No mock package substitution was used. No global dependencies were installed. This is a local dependency blocker, not an SSH/device failure.

`release/professional/cpu_preflight.py` is the supplied actual runtime gate for the isolated, installed clone: clone ownership of Qlib/CLI/adapter/base/helper modules, `.venv` prefix and textual executable path, activated qrun location/shebang/console entrypoint, NPU uninitialized assertions after backend registration and at completion, frozen hashes, full parsed YAML equality, same parameter objects/order, untouched optimizer state, no wrapper RNG consumption, original CPU path equality, state restoration, phase exception restoration, no global function mutation and whole model pickle roundtrip with optimizer references. It must pass under the real target installed dependencies before acceptance. The provided runtime gate has not passed locally.

## Unique new-clone acceptance entry

The coordinator owns the actual remote URL, new directory, installed frozen target dependencies, FIFO900s acquisition and single-run budget. From that authorized new clone only:

```sh
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -e . --no-deps --no-build-isolation
. .venv/bin/activate
python release/professional/cpu_preflight.py
cd examples
qrun benchmarks/GRU/workflow_config_gru_Alpha158.yaml
```

The final qrun command must be run only inside the coordinator's unchanged shared FIFO900s/exclusive device guard. This document does not prescribe an unverified guard syntax. No qrun, SSH/upload, build, push, A100 work or NPU evaluation was executed by this Executor. The independent Verifier must probe dispatch/identity and installed runtime before the coordinator's one authorized end-to-end acceptance.

Verifier-requested follow-up: only CPU gate/records were changed. The gate imports installed torch_npu and checks is_initialized without calling is_available/device_count or constructing the NPU-only model. New clone runtime remains pending; static compilation passed.
