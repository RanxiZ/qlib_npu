#!/usr/bin/env bash
# Accept a source-only tar on stdin. Staging and preflight never use a device.
set -euo pipefail
work=$(mktemp -d /workspace/gru_alignment/l1_dw_rna.XXXXXX)
tar -xf - -C "$work"
cd -- "$work"
printf 'GRU_L1_DW_WORK %s\n' "$work"
mkdir -p native_bias
native=/workspace/gru_alignment/native_bias.cILeeL/share_native_act_v2.Q4bNbi
ln -s "$native/cell.py" native_bias/cell.py
ln -s "$native/activation_tables.py" native_bias/activation_tables.py
bash fifo_task.sh --preflight
