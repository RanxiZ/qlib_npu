"""Initialize the instruction coefficients and the shared square lookup on-device."""
from functools import lru_cache
from pathlib import Path
import re

import torch


@lru_cache(maxsize=None)
def activation_tables(device):
    coefficients = []
    here = Path(__file__).resolve().parent
    for op, width in (("ex2", 64), ("rcp", 128)):
        text = (here / f"{op}_tables.h").read_text()
        for kind in ("curvature", "slope", "intercept"):
            match = re.search(rf"{op}_{kind}\[{width}\] = \{{([^}}]+)\}}", text)
            values = [int(word) for word in re.findall(r"-?\d+", match[1])]
            assert len(values) == width
            coefficients.extend(values)
    x = torch.arange(32768, dtype=torch.int64)
    sums = torch.zeros_like(x)
    for bit in range(15):
        sums += torch.where(x & (1 << bit) != 0, (x & (0x7fff << (14 - bit))) << bit, 0)
    return torch.cat((torch.tensor(coefficients, dtype=torch.int64), sums >> 15)).to(device)
