"""Check L1 weight-gradient operand conversion against the A100 VJP receipt."""
import argparse
import json
import struct
from pathlib import Path


def float32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def tf32(value, ties_away):
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    if bits & 0x7F800000 == 0x7F800000:
        return value
    increment = 0x1000 if ties_away else 0x0FFF + ((bits >> 13) & 1)
    rounded = (bits + increment) & 0xFFFFE000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def compare(rows):
    one = float32(1)
    mid = float32(1 + 2**-11)
    values = [
        one, float32(mid - 2**-23), mid,
        float32(mid + 2**-23), float32(1 + 2**-10),
    ]
    values = values + [-value for value in values]
    result = {}
    for name, convert in [
        ("fp32", float32),
        ("tf32_rne", lambda x: tf32(x, ties_away=False)),
        ("tf32_rna", lambda x: tf32(x, ties_away=True)),
    ]:
        matches = {"dW_ih": 0, "dW_hh": 0}
        for side in range(2):
            for j, value in enumerate(values):
                row = rows[side * len(values) + j]
                expected_coordinate = [128 + side * len(values) + j, 1]
                if row["coordinate"] != expected_coordinate or row["kind"] != ("H", "G")[side]:
                    raise ValueError(f"Unexpected controlled row at {expected_coordinate}")
                # The other operand is dyadic and unchanged by conversion.
                hh = float32(convert(value) * (0.25 if side == 0 else 1))
                ih = float32(2 * hh)
                matches["dW_ih"] += row["observed_ih"] == ih
                matches["dW_hh"] += row["observed_hh"] == hh
        result[name] = matches
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", nargs="?", type=Path,
                        default=Path(__file__).with_name("a100_layered_vjp_result.json"))
    args = parser.parse_args()
    paired = json.loads(args.result.read_text())
    controlled = paired["controlled_dw"]
    if not (controlled["carrier_valid"] and controlled["l0_final_valid"]):
        raise ValueError("Controlled carrier checks did not pass")
    observed = compare(controlled["rows"])
    print(json.dumps(observed, sort_keys=True))
    if observed != {
        "fp32": {"dW_ih": 8, "dW_hh": 8},
        "tf32_rne": {"dW_ih": 16, "dW_hh": 16},
        "tf32_rna": {"dW_ih": 20, "dW_hh": 20},
    }:
        raise SystemExit("Recorded L1 dW conversion witness was not reproduced")


if __name__ == "__main__":
    main()
