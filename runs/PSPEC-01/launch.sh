set -e
cd /workspace/gru_alignment
dst=$(mktemp -d pspec_XXXXXX)
cd "$dst"
echo "$PWD"
tar -xf -
source /usr/local/Ascend/cann-9.1.0/set_env.sh >/dev/null
root=/usr/local/Ascend/cann-9.1.0
bisheng -x asc --npu-arch=dav-3510 -O2 -fPIC -shared tile.asc -I"$root/asc/include" -L"$root/lib64" -lascendcl -lascendc_runtime -o libtile.so >build.log 2>&1 || { tail -35 build.log; exit 1; }
sha256sum libtile.so tile.asc
until npu-smi info | grep -q 'No running processes found in NPU 0'; do sleep 10; done
PYTHONPATH=/workspace/gru_publish_20261124 PYTHONHASHSEED=20261123 /usr/local/python3.12.13/bin/python3.12 -u probe.py >probe.log 2>&1 || { tail -16 probe.log; exit 1; }
grep -E '^(ties|panel|identity)' probe.log
