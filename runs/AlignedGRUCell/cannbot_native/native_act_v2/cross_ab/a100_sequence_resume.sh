bash <<'GRU_SEQUENCE_RESUME'
set -euo pipefail
echo GRU_CUDNN_SEQUENCE_BEGIN
trap 'printf "GRU_CUDNN_SEQUENCE_END status=%s\n" "$?"' EXIT
queue=/workspace/.model_device_queue/v1/run.py
work=/tmp/gru_cudnn_sequence.DE6UgG
uuid=GPU-ae9c7ba9-1d46-547f-775d-7b602db4391c
printf '%s  %s\n' cf840a456e7d0a169a6a555bbc4055876a331292eae46ce2eb39fea9ef96cdb3 "$queue" 3b43e22b6166c9e0afdb6e18125b7530b58389c583df5736b298f7a34abc469a "$work/probe.py" | sha256sum -c
[[ $(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader) == "$uuid" ]]
snapshot=$(python3 "$queue" --kind gpu --index 5 --inspect)
printf '%s\n' "$snapshot"
if ! printf '%s\n' "$snapshot" | python3 -c 'import json,sys; s=json.load(sys.stdin); rows=[s["active"],*s["queue"]]; sys.exit(any(r and r["ticket"]==2 and r["pid"]==629834 for r in rows))'; then
  printf '%s\n' '工单 2 仍在队列记录中。请由队列维护者按流程核实并恢复；本脚本未提交工单。' >&2
  exit 78
fi
export CUDA_VISIBLE_DEVICES="$uuid" PYTHONHASHSEED=20261123
cd /home/h60072769/qlib/examples
python3 "$queue" --kind gpu --index 5 --model GRU --task cudnn-sequence-abc --task-seconds 180 -- python3 -u "$work/probe.py" "$work" | tee "$work/receipt.log"
GRU_SEQUENCE_RESUME
