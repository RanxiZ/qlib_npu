# Corrected packaging independent review

STATIC_GATE_PASS. This is finite source review of packaging and actual-console installation checks, not target runtime or numerical acceptance. Frozen official standalone general-verifier role is reused under the compatibility host.

Actual FIFO213 raw receipt was read: global site-packages CLI loaded, adapter import failed, exit1 after6.321254s, no training updates, lease released. Earlier RUN_GATE_PASS was insufficient: checkout-root import concealed console package precedence. Preserve its report and failed run; that old gate does not authorize another launch.

Independent static observations: qlib and qlib.* namespace package discovery replaces root-only package configuration; setup preserves both host Cython extensions. Source inventory exactly matches239.py+2.pyx; discovered package list has43 entries. Wheel verifier checks every Python source byte, mandatory GRU/helper modules, both compiled host extensions and console entry. Three changed Python scripts compile and every Executor receipt SHA recomputed equal. Source review confirms no numerical adapter/YAML change.

Real qrun --delivery-check-only takes an explicit nontraining branch through installed CLI then runpy, without sys.path injection. CPU script enforces console sys.path[0], venv executable/shebang and installed file hashes versus clone. Final sys.modules sweep covers late-loaded Qlib .py files with venv ownership and clone SHA, .so files with venv ownership+recorded hash, and explicitly reports namespaces without files as hash-skipped. No availability/device-count/init call is introduced. NPU uninitialized assertions remain before and after CPU operations. Previously flagged seven-module-only limitation is fixed.

Target wheel build, wheel inventory and actual-console gate are NOT_RUN for this corrected revision. Only their actual logs can establish the next run gate. Source/static PASS alone does not authorize a device launch. Exact engineering sequence from the authorized fresh clone root, stopping on any failure:

```sh
source /usr/local/Ascend/cann-9.1.0/set_env.sh
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
GRU_CLONE_ROOT="$PWD"
GRU_WHEEL_DIR=$(mktemp -d /tmp/gru-gspec16-wheel.XXXXXX)
python -m pip wheel . --no-deps --no-build-isolation --wheel-dir "$GRU_WHEEL_DIR"
python release/professional/verify_wheel.py "$GRU_WHEEL_DIR"/*.whl > release/professional/wheel-inventory.json
python -m pip install --no-deps --no-index --force-reinstall "$GRU_WHEEL_DIR"/*.whl
unset PYTHONPATH
cd examples
qrun --delivery-check-only "$GRU_CLONE_ROOT" > ../release/professional/actual-cli-preflight.log 2>&1
```

Use the already created isolated venv if present rather than altering the global stack. Wheel installation is venv local. No numerical research, network, build or device action was executed by Verifier. Root alone owns device submission; remaining cumulative allowance893s. No new kernels/candidates/tuning/A100. Need corrected target logs and identity before any subsequent guarded standard training command. Final source hashes are signed in corrected-packaging-review-receipt.json.
