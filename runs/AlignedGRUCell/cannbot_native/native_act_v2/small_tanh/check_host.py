"""Replay the actual polynomial header on the host against fixed A100 witnesses."""
import ctypes
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from tanh_regression import as_float, metrics


def raw_bits(value):
    return struct.unpack("<i", struct.pack("<f", value))[0]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "replay.cpp"
        lib_path = Path(tmp) / "replay.so"
        src.write_text('#include <cmath>\n#include "sm80_small_tanh.h"\n'
                       'extern "C" float replay(float x) { return sm80_small_tanh(x); }\n'
                       'extern "C" bool small(float x) { return uses_sm80_small_tanh(x); }\n')
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-shared", "-fPIC",
                        "-fno-fast-math", "-ffp-contract=off", "-I", str(here),
                        str(src), "-o", str(lib_path)], check=True)
        lib = ctypes.CDLL(str(lib_path))
        lib.replay.argtypes = lib.small.argtypes = [ctypes.c_float]
        lib.replay.restype = ctypes.c_float
        lib.small.restype = ctypes.c_bool
        assert not lib.small(0.6) and not lib.small(-0.6)
        assert lib.small(as_float(raw_bits(0.6) - 1))
        assert not lib.small(float("inf")) and not lib.small(float("nan"))
        results = {}
        for split in ("fit", "holdout"):
            rows = json.loads((here.parent / f"tanh_{split}.json").read_text())
            old, result, selected = [], [], []
            for row in rows:
                arg = as_float(row["input_bits"])
                prior, expected = row["old_npu_bits"], row["a100_bits"]
                actual = prior
                if lib.small(arg):
                    actual = raw_bits(lib.replay(arg))
                    selected.append({"coordinate": row["coordinate"], "before": prior,
                                     "replay": actual, "a100": expected})
                old.append((prior, expected))
                result.append((actual, expected))
            results[split] = {"old_npu": metrics(old),
                              "host_small_branch_with_archived_fallback": metrics(result),
                              "small_branch": selected}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
