"""Freeze synthetic FP32 operand bits and affine-logit hypotheses, offline."""
import hashlib
import json
import struct
from fractions import Fraction

F = Fraction


def fp32(value):
    return F(struct.unpack("<f", struct.pack("<f", float(value)))[0])


def bits(value):
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def midpoint(rows, row, operand, sign, lower_is_odd):
    ulp = F(1, 1024)
    toward = sign * (1 + int(lower_is_odd) * ulp)
    away = toward + sign * ulp
    stimulus = (toward + away) / 2
    other = F(1, 8)
    x, w = (stimulus, other) if operand == "x" else (other, stimulus)
    rows.append(dict(row=row, kind="halfway", side=operand, sign=sign,
                     lower_magnitude_retained_lsb=int(lower_is_odd), k=0,
                     x_bits=bits(x), w_bits=bits(w),
                     logits={
                         "RNA": str(away * other),
                         "RNE": str((away if lower_is_odd else toward) * other),
                         "RTZ": str(toward * other),
                         "full_fp32": str(stimulus * other),
                     }))


def dot(rows, row, positions):
    # All operands are exactly representable after a TF32-style conversion.
    terms = [(F(1), F(1)), (F(1, 4096), F(1, 4096)), (F(-1), F(1))]
    products = [x * w for x, w in terms]
    serial = F(0)
    for product in products:
        serial = fp32(serial + product)
    rows.append(dict(row=row, kind="dot_group", k=list(positions),
                     x_bits=[bits(x) for x, _ in terms], w_bits=[bits(w) for _, w in terms],
                     logits={"serial_fp32": str(serial), "exact_then_fp32": str(fp32(sum(products)))}))


def bias(rows, row):
    # Product sum 1+2^-24 and bias -1 separate projection-writeback from a retained sum.
    x = [F(1), F(1, 4096)]
    w = list(x)
    exact = sum(a * b for a, b in zip(x, w))
    rows.append(dict(row=row, kind="projection_writeback_before_bias", k=[0, 1],
                     x_bits=list(map(bits, x)), w_bits=list(map(bits, w)), bias_ih_bits=bits(-1),
                     logits={"fp32_projection_then_bias": str(fp32(fp32(exact) - 1)),
                             "sum_retained_through_bias": str(fp32(exact - 1))}))


def build():
    rows = []
    for operand in ("x", "w"):
        for sign in (1, -1):
            for odd in (False, True):
                midpoint(rows, len(rows), operand, sign, odd)
    for positions in ((0, 1, 2), (0, 4, 8), (0, 15, 16)):
        dot(rows, len(rows), positions)
    bias(rows, len(rows))
    rounding = [r["logits"] for r in rows if r["kind"] == "halfway"]
    assert len({tuple(r[k] for r in rounding) for k in ("RNA", "RNE", "RTZ", "full_fp32")}) == 4
    assert all(len(set(r["logits"].values())) == 2 for r in rows if r["kind"] != "halfway")
    return dict(shape=[800, 20, 64], zero_h0=True,
                gates="r=z=0.5; use n-only stimulus and measured same-dispatch bias-only anchors.",
                value_format="exact rational affine n logits; compare native output using measured anchors",
                rows=rows,
                matrix_bits_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
