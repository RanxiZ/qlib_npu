#!/usr/bin/env bash
# Run manually after the one-batch A100 window is authorized.
set -euo pipefail
test "${MODEL_DEVICE_QUEUE_OWNER:-}" = ALSTM
source_file="$(cd "$(dirname "$0")" && pwd)/native_pair.py"
probe_file="${source_file%/*}/a100_probe.py"
printf '%s  %s\n' 21a644dab52bbd4a267118792a5d3ded3c3201e7fcad1fafb16f2878a0dce83b "$source_file" | sha256sum -c
printf '%s  %s\n' d224bda739df47f042d516eceb18189dc23ca20ebeb2cbaf0c5c43151e6b01e4 "$probe_file" | sha256sum -c
export CUDA_VISIBLE_DEVICES=GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202 ALSTM_PAIR_SIDE=a100
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
unset NVIDIA_TF32_OVERRIDE PYTHONOPTIMIZE
test "$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES"
test -z "$(nvidia-smi -i 2 --query-compute-apps=pid --format=csv,noheader,nounits)"
cd "$(mktemp -d /tmp/alstm_pair.XXXXXX)"
timeout 120 /usr/bin/python -u "$probe_file" > native_pair.log 2>&1
grep -E '^ALSTM_NATIVE_PAIR( |_[A-Z_]+$)' native_pair.log
