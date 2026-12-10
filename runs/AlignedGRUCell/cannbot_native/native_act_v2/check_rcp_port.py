"""Extract RCP and EX2 coefficients from the pinned, MIT-licensed SFU-Sim object."""
import argparse
import hashlib
from pathlib import Path
import re
import struct
import subprocess


LIB_SHA = "cbd43a43a67463e3a8e3b69e944725ce9be4c5fee1588cefcbe972cec8e31d56"


def extract_coefficients(library):
    if hashlib.sha256(library.read_bytes()).hexdigest() != LIB_SHA:
        raise ValueError("unsupported SFU-Sim archive")
    dump = subprocess.check_output(["objdump", "-s", "-j", ".rodata", str(library)], text=True)
    raw = bytearray()
    for line in dump.splitlines():
        match = re.match(r"^\s*([0-9a-f]{4,}) ((?:[0-9a-f]{8} ){4})", line)
        if match:
            assert int(match[1], 16) == len(raw)
            raw.extend(bytes.fromhex(match[2]))
    # R_X86_64_PC32 relocation addends plus four for the next PC.
    return {
        "rcp": (struct.unpack_from("<128i", raw, 0x1620),
                struct.unpack_from("<128i", raw, 0x1820),
                struct.unpack_from("<128q", raw, 0x1A20)),
        "ex2": (struct.unpack_from("<64i", raw, 0x2220),
                struct.unpack_from("<64i", raw, 0x2320),
                struct.unpack_from("<64q", raw, 0x2420)),
    }


def emit_header(op, tables):
    print("// Derived from MIT SFU-Sim, 2026 SFU-Sim contributors. See the vendor LICENSE.")
    print("#pragma once\n#include <cstdint>")
    for label, table in zip(("curvature", "slope", "intercept"), tables):
        print(f"static constexpr int64_t {op}_{label}[{len(table)}] = {{")
        for i in range(0, len(table), 8):
            print("    " + ", ".join(str(x) for x in table[i:i + 8]) + ",")
        print("};")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--op", choices=("rcp", "ex2"), default="rcp")
    args = parser.parse_args()
    emit_header(args.op, extract_coefficients(args.model)[args.op])
