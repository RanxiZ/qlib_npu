python3 - <<'PY'
import hashlib, re
from pathlib import Path

print("GRU_SM80_SLICE_BEGIN", flush=True)
status = 1
try:
    raw = Path("/tmp/gru-sm80-27idj4yf/gru_sm80.sass").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != "4cd31d154d11ae765815b140bcdf9794bacd517125cc5fb325b624bab2905c40":
        raise ValueError(f"unexpected SASS sha256 {digest}")
    blocks = re.split(r"(?m)^\s*Function\s*:\s*(\S+)\s*$", raw.decode())
    [(symbol, code)] = [(s, b) for s, b in zip(blocks[1::2], blocks[2::2])
                       if "gru_cell_forwardIffiLi1E" in s]
    rows = [(int(pc, 16), instruction) for pc, instruction in
            re.findall(r"(?m)^\s*/\*([0-9a-f]+)\*/\s+([^;\n]+);", code)
            if 0x870 <= int(pc, 16) <= 0xAF0]
    if [pc for pc, _ in rows] != list(range(0x870, 0xB00, 0x10)):
        raise ValueError("missing or duplicate forward instruction in requested window")
    print("SASS", digest, symbol)
    for pc, instruction in rows:
        print(f"{pc:04x} {instruction.strip()}")
    status = 0
finally:
    print(f"GRU_SM80_SLICE_END status={status}", flush=True)
PY
