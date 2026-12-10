# Independent GSPEC16 adapter engineering verification

2026-12-10. Actual frozen official `general-verifier.md` was read and applied as a standalone engineering role through the compatibility host. This is not native client support, a full operator plugin invocation, or the training precision plugin symptom workflow. Plugin 1.0.0 stays frozen. Existing online verification is inherited from `official_online_check_20261210.json` (HTTP200 README/Quickstart, matching frozen bodies; incorrect generated role URLs returned404 and were corrected to tracked skills paths).

Status: STATIC_PASS_WITH_PREFLIGHT_GATE_FIX_PENDING. Source is ready conditionally for target preflight after the entry gates below. Final acceptance is not passed: target runtime and complete NPU qrun are NOT_RUN.

1. Arithmetic and phase dispatch: STATIC MET. Independently compared executable AST of `_mixed_fused_layer` with `runs/Acceleration/candidates.py:mixed_fused_layer`; exact equality excluding docstrings. Read `formal.py`, original `npu_rnn.py`, and adapter. Input width64 controls HF32, recurrent HF32 true, both biases passed once to mature fused cell; only phase train selects fused. Evaluation FunctionType retains original code/globals except private F.linear. Layer entry asserts false and finally restores false. Original fc_out executes after restoration. This proves source equivalence, not target numerical execution.
2. Integration and lifecycle: STATIC MET, DYNAMIC NOT_RUN. Parent constructor initializes and moves original network once and binds original parameters to Adam; wrapper reuses rnn/fc_out in original order without random operations. No global monkeypatch; phase belongs to each wrapper, with context finally restoration. Parent fit, data, loss, clipping, optimizer, natural early stopping, best-state restore and prediction remain inherited. Actual installed full-Qlib import and object-identity checks still require target preflight.
3. Configuration: MET. Independent stdlib script compared the entire YAML text with frozen restore after precisely class, module_path, provider_uri replacements; exact match. Seed20261123 and all remaining configuration preserved. Frozen restore SHA256 independently verified against receipt.
4. Serialization and provenance: STATIC MET, DYNAMIC NOT_RUN. FunctionType is module global, never an instance attribute. Counter uses getattr default for loaded instances; counter labels do not change nontrain dispatch. predict(dataset, segment="test") preserves parent interface. Module/state names remain rnn and fc_out. All receipt SHA256 values independently recomputed and matched, including formal/candidate/frozen model/kernel/restore. Runtime pickle and optimizer identity require target preflight.
5. CPU gate: NOT MET until actual target execution. Script intentionally uses GRUNPUModel on CPU and GRU_GSPEC16.__new__, avoiding the NPU-only constructor, qlib.init, availability and device queries. No local dependency mock used; complete import/CPU/pickle has not run. Required gate additions communicated to Executor: assert/report NPU is_initialized false after imports and at completion; verify interpreter, loaded adapter, qlib.cli.run, and installed qrun belong to new clone/.venv. qlib.__file__ alone cannot prove the shell qrun entry point.
6. Standard installed entry and end-to-end: NOT MET until target execution. Recommended isolated --system-site-packages venv and editable install --no-deps --no-build-isolation preserve frozen stack. A necessary host Cython build is distinct from kernel/device work. Do not bypass existing global qlib collision by PYTHONPATH and call that installed-entry success. Run actual target CPU gate before FIFO; only then coordinator may run one authorized complete qrun in unchanged exclusive FIFO900s guard. No target remote clone or NPU run was executed here; no six-decimal business acceptance or performance claim is made.

Observed independent command: Python stdlib AST comparison, whole-YAML exact replacement comparison, compile(source), SHA256 recomputation against adapter-receipt.json; exit0, output PASS. This review did not modify implementation, YAML, frozen resources, device guards, or dependencies, and performed no SSH/build/NPU/A100/push action.

Official-role strict verdict: fail (runtime acceptance outstanding); source review is suitable to progress to target preflight after gate additions. Do not promote this to complete delivery acceptance.

## Final preflight gate follow-up

READY_FOR_TARGET_CPU_PREFLIGHT. Independently reread the final CPU script and implementation record; executed compile/AST inspection and recomputed every final Executor receipt SHA (exit0). Both previously requested gate changes are implemented. Three is_initialized false assertions cover torch_npu registration, module/CLI imports and final CPU/pickle operations. There are no direct availability, device_count or init calls. Clone ownership is checked for qlib, CLI, adapter, base and helper. sys.prefix must match .venv; sys.executable is checked textually without resolving its symlink. Activated qrun must reside in .venv/bin, have an absolute interpreter there, import the expected run, and agree with the console entrypoint metadata. These are reviewed assertions, not observed target runtime outcomes.

From the actual new clone root, with the frozen target dependencies:

```sh
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -e . --no-deps --no-build-isolation
. .venv/bin/activate
python release/professional/cpu_preflight.py
cd examples
qrun benchmarks/GRU/workflow_config_gru_Alpha158.yaml
```

Stop if installation or CPU gate fails. Only the final qrun belongs inside the existing coordinator-owned unchanged FIFO900s guard; this command block grants no extra device budget. Target CPU/pickle and complete qrun remain NOT_RUN. This follow-up supersedes the earlier pending script fixes; the strict full-acceptance fail verdict remains until actual outstanding acceptance is evidenced.

Final signed SHA256:

- `delivery_gru_20261210/qlib/contrib/model/gru_gspec16.py`: `ab4ca9b43e37ac6dacfc8dedca073b999f24debec673517f0343ce1fff1e5e7e`
- `delivery_gru_20261210/examples/benchmarks/GRU/workflow_config_gru_Alpha158.yaml`: `3cb826bc0b938965cb6407c6d1cfdcfcb60fbc2b21b48136afdba2ee30c93757`
- `delivery_gru_20261210/release/professional/cpu_preflight.py`: `e414ea1ca978796b7d1a9f4155d8314bcd4ba7ee5ca362cc2049920b2065d715`
