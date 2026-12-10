#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
mkdir -p baseline
test -r /workspace/.model_device_queue/v1/run.py
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
command -v bisheng > baseline/toolchain.log
py=/usr/local/python3.12.13/bin/python3.12
export PYTHONDONTWRITEBYTECODE=1
"$py" --version >> baseline/toolchain.log
"$py" tools/prepare_case_sets.py create-request --request optimization-request.json \
  --operator-name AlignedGRUCell --code-dir "$root/inputs/source" --target-soc Ascend950 \
  --performance-cases "$root/inputs/cases.csv" --functional-mode reuse_performance \
  --optimization-mode target --target-metric train800_forward_backward --target-comparison le \
  --target-value 191.1938 --target-unit us --max-rounds 1 \
  --python-executable "$py" --cann-env-command 'source /usr/local/Ascend/cann-9.1.0/set_env.sh' \
  --confirmed-by 'user AlignedGRUCell CANNBot stage; existing B800 retained as performance baseline' > baseline/request-create.log
"$py" tools/prepare_case_sets.py validate-request --request optimization-request.json > baseline/request-validation.log
"$py" tools/prepare_case_sets.py freeze --output-dir "$root" --request optimization-request.json > baseline/freeze.log
"$py" tools/workflow_state.py start --workflow-version 4.1.0 --state workflow-state.json --manifest run-manifest.json > baseline/workflow-start.log
"$py" tools/workflow_state.py decision --state workflow-state.json --awaiting \
  --question 'Await A100 profiled candidate-state witness under the validated shared GPU queue; no evidence-backed numeric edit yet.' \
  --safe-restore-point 'frozen case inventory and trusted NPU baseline source, baseline stage pending device gates' > baseline/workflow-decision.log
tar cf - optimization-request.json run-manifest.json workflow-state.json 性能调优报告.md baseline
