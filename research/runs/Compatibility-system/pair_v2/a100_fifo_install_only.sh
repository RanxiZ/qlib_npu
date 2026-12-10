bash <<'ALSTM_FIFO'
set -euo pipefail
echo 'A100_FIFO_BEGIN'
trap 'echo "A100_FIFO_END status=$?"' EXIT
test "$(uname -s)" = Linux && test -r /proc/self/stat
test "$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" = GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202
/usr/bin/python - <<'PY_INSTALL'
import base64, hashlib, os, tempfile, zlib
from pathlib import Path
dst = Path("/workspace/.model_device_queue/v1/run.py")
digest = "cf840a456e7d0a169a6a555bbc4055876a331292eae46ce2eb39fea9ef96cdb3"
source = zlib.decompress(base64.b64decode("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", validate=True))
assert hashlib.sha256(source).hexdigest() == digest
compile(source, str(dst), "exec")
if not dst.exists():
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".queue-install-", dir=dst.parent)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(source)
            file.flush()
            os.fsync(file.fileno())
        os.chmod(name, 0o644)
        try:
            os.link(name, dst)
        except FileExistsError:
            pass
    finally:
        Path(name).unlink()
assert hashlib.sha256(dst.read_bytes()).hexdigest() == digest, "Existing shared queue differs; leave unchanged"
print("SHARED_FIFO_VERIFIED", dst, digest)
PY_INSTALL
/usr/bin/python /workspace/.model_device_queue/v1/run.py --kind gpu --index 2 --inspect
ALSTM_FIFO
