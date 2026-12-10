#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dest=${1:?new local staging directory required}
mkdir "$dest"
# Only NPU driver source and identities derived from prior NPU receipts leave this host.
cp "$here"/{identity.py,run_revision.py,run_fifo.sh,host_contract.json} "$dest"
cp "$here"/../{native_pair.py,train_step.py} "$dest"
cp "$here"/../../CANNBot-recovery/shared_cell.py "$dest"
cp "$here"/../../MSPEC-06/first_layer.py "$dest"
(
  cd "$dest"
  shasum -a 256 first_layer.py host_contract.json identity.py native_pair.py run_fifo.sh run_revision.py shared_cell.py train_step.py
)
