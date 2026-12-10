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

## Packaging failure and repaired installation gate

The preserved `release/qrun_receipt.log` shows FIFO213 exiting with code 1 after 6.321254 seconds, before training updates. The actual traceback came from global `/usr/local/python3.12.13/lib/python3.12/site-packages/qlib/cli/run.py`, and the adapter could not be imported. The original `packages = ["qlib"]` omitted explicit subpackage discovery; an editable finder also competes with an already installed global regular package. Root-directory Python tests could mask this by importing the source checkout. Earlier installation acceptance was insufficient and is superseded by the following gate. Historical logs are retained.

`pyproject.toml` now discovers `qlib` and `qlib.*` with namespaces enabled. Existing setup.py still builds both Cython host extensions. The complete source inventory (241 files, 43 Python-containing directories at inspection) is `package-source-inventory.txt`. This is source inventory, not proof a target wheel was built. `verify_wheel.py` verifies every source Python file exists byte-identically inside the real wheel, the five GRU/helper modules, both compiled rolling/expanding extensions, and console entrypoint; its JSON output supplies the complete built wheel member inventory.

Actual `qrun --delivery-check-only <clone-root>` now follows the real console script's usual CLI import order, then takes an explicit nontraining branch in the loaded `qlib.cli.run.run`. It uses runpy without modifying sys.path. The gate requires all loaded Qlib/CLI/GRU/helper files inside this clone's `.venv`, hashes them against the clone, imports both host extensions from that venv, checks actual console sys.path[0], interpreter/shebang/entrypoint, and asserts torch NPU remains uninitialized. Default qrun workflow computation is unchanged. If the global package is loaded, this branch cannot silently pass. No PYTHONPATH, cwd source injection, wrapper, or alternate training entrypoint is used.

Local static compilation passed for CLI and both verification scripts. A bounded build-dependency presence check found local numpy/Cython/setuptools_scm unavailable; no local wheel build or target dynamic success is claimed. Target dependencies already exist according to the coordinator. This repair does not modify the GRU adapter, frozen kernels, or YAML numerical settings.

## Exact coordinator commands (new clone root)

Use the already created isolated venv and frozen target dependencies. Do not perform another editable install. Build a complete wheel without dependency resolution or build isolation, inspect that artifact, then install that exact wheel into the venv with force replacement. Venv-local regular packages precede global system-site packages.

```sh
. .venv/bin/activate
GRU_CLONE_ROOT="$PWD"
GRU_WHEEL_DIR=$(mktemp -d /tmp/gru-gspec16-wheel.XXXXXX)
python -m pip wheel . --no-deps --no-build-isolation --wheel-dir "$GRU_WHEEL_DIR"
python release/professional/verify_wheel.py "$GRU_WHEEL_DIR"/*.whl > release/professional/wheel-inventory.json
python -m pip install --no-deps --no-index --force-reinstall "$GRU_WHEEL_DIR"/*.whl
unset PYTHONPATH
cd examples
qrun --delivery-check-only "$GRU_CLONE_ROOT" > ../release/professional/actual-cli-preflight.log 2>&1
```

Proceed only if every command exits zero and the independent Verifier accepts the actual raw CLI gate. Optionally repeat that same check from `/tmp` (the explicit clone root remains the same); it performs no device initialization or training. The coordinator then executes only the standard command below through the unchanged shared FIFO/exclusive guard, using the remaining cumulative allowance (893 seconds as dispatched after the failed 6.321-second attempt):

```sh
cd "$GRU_CLONE_ROOT/examples"
qrun benchmarks/GRU/workflow_config_gru_Alpha158.yaml
```

No second model entrypoint, path injection, kernel change, global installation, dependency upgrade, device execution, SSH/upload, build or push was performed by this Executor. Wheel verification and actual CLI gate must produce their own target evidence; source/static checks are not substitutes.

Final CLI gate also enumerates every loaded `qlib` / `qlib.*` module after CPU execution, verifies every Python file is in the venv and byte-identical to the clone, separately records venv extension hashes, and explicitly lists namespaces without files as hash-skipped. Unexpected module formats fail closed. This covers late imports, beyond the seven initial identity modules. Static compilation passed; target execution remains pending.
