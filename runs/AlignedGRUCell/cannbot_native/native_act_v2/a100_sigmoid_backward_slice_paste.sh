python3 - <<'PY'
import hashlib, re
from pathlib import Path

print("GRU_SM80_GATE_BEGIN", flush=True)
status = 1
try:
    raw = Path("/tmp/gru-sm80-27idj4yf/gru_sm80.sass").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == "4cd31d154d11ae765815b140bcdf9794bacd517125cc5fb325b624bab2905c40", digest
    blocks = re.split(r"(?m)^\s*Function\s*:\s*(\S+)\s*$", raw.decode())
    for direction in ("forward", "backward"):
        [(symbol, code)] = [(s, c) for s, c in zip(blocks[1::2], blocks[2::2])
                            if f"gru_cell_{direction}IffiLi1E" in s]
        print("SASS", digest, symbol)
        for pc, op in re.findall(r"(?m)^\s*/\*([0-9a-f]+)\*/\s+([^;\n]+);", code):
            offset = int(pc, 16)
            if direction == "forward":
                include = 0x4d0 <= offset <= 0x870 or offset >= 0xb40
            else:
                include = bool(re.search(r"\b(?:FADD|FFMA|FMUL|MUFU|LDG|STG)\b", op))
            if include:
                print(pc, op.strip())
    status = 0
finally:
    print(f"GRU_SM80_GATE_END status={status}", flush=True)
PY
