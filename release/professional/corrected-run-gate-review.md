# Corrected actual-console running gate

CORRECTED_RUN_GATE_PASS. Independently read corrected_clone_receipt.json and corrected_fresh_clone_cpu.log, parsed actual wheel/CPU JSON, checked all loaded module ownership and matched loaded CLI/adapter/frozen GRU/kernel hashes to signed source receipt. Actual fresh GitHub remote and clone HEAD51963d336a7c03afceabd03627d9ff20f5dae050. Full regular wheel built, verified and installed; from examples the actual console check reports passed and NPU uninitialized. All loaded Qlib modules are in clone .venv; Python modules report clone source matched, compiled modules are venv local, namespace list empty. Wheel contains240 Python files, comprising239 reviewed tracked files plus setuptools_scm generated _version.py; both host Cython extensions present. No new numerical code or device probing occurred in this review.

FIFO213 failure and earlier insufficient RUN_GATE_PASS remain historical evidence; this corrected gate applies only to the new clone. Root must preserve fresh examples, exact reviewed revision, installed wheel, and unchanged exclusive FIFO guard. Root alone may submit the remaining authorized893-second standard natural-training run:

```sh
source /usr/local/Ascend/cann-9.1.0/set_env.sh
source /workspace/gru_delivery_acceptance_corrected_20261210/qlib/.venv/bin/activate
unset PYTHONPATH
cd /workspace/gru_delivery_acceptance_corrected_20261210/qlib/examples
/workspace/gru_delivery_acceptance_corrected_20261210/qlib/.venv/bin/python /workspace/.model_device_queue/v1/run.py --kind npu --index 0 --model GRU --task gru-gspec16-standard-qrun-delivery-corrected --task-seconds 893 -- qrun benchmarks/GRU/workflow_config_gru_Alpha158.yaml
```

No additional run, tuning, kernel, candidate, or A100 work. GSPEC16 remains default. This gate establishes packaging and actual-console CPU wiring only. NPU execution, numerical/business six-decimal accuracy and complete end-to-end acceptance remain pending actual training results.
