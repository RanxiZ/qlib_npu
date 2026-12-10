bash <<'ALSTM_VJP_PREPARE'
set -euo pipefail
python3 - <<'PY'
import hashlib
import tempfile
from pathlib import Path

source = Path("/tmp/alstm_cudnn_sequence.Cne4Bs/probe.py")
raw = source.read_bytes()
if hashlib.sha256(raw).hexdigest() != "432efd26df6b168cab572a6d8584a581ac6463df8c80f9e40ffd547259244200":
    raise SystemExit("Original ALSTM probe SHA mismatch")
old = b"(net.fc_in.weight, net.fc_in.bias)"
new = b"(net.net.fc_in.weight, net.net.fc_in.bias)"
if raw.count(old) != 1:
    raise SystemExit("Expected exactly one external VJP parameter binding")
fixed = raw.replace(old, new)
compile(fixed, "probe.py", "exec")
dest = Path(tempfile.mkdtemp(prefix="alstm_cudnn_sequence_vjp_fix.", dir="/tmp")) / "probe.py"
dest.write_bytes(fixed)
print("ALSTM_VJP_PREPARED", dest, hashlib.sha256(fixed).hexdigest())
PY
ALSTM_VJP_PREPARE
