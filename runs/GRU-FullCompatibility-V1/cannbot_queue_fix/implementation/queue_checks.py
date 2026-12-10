import hashlib
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
GOLD = json.loads((ROOT / 'cpu_exact_golden.json').read_text())
ORDERS = {'A': ('input',), 'B': ('recurrent',), 'C': ('input','recurrent'),
          'D': ('recurrent','input'), 'E': ('input','recurrent') * 8}


def digest(t):
    a = t.detach().cpu().contiguous().numpy()
    flat = a.reshape(-1)
    nz = np.flatnonzero(flat)
    return {'sha256': hashlib.sha256(a.tobytes()).hexdigest(),
            'shape': list(a.shape), 'nonzero_count': int(len(nz)),
            'nonzero_flat': {str(int(i)): float(flat[i]) for i in nz[:32]}}


def exact(role):
    t = torch.zeros(192,64)
    for i,v in GOLD[role]['nonzero_flat'].items():
        t.view(-1)[int(i)] = v
    return t


def check(got, golden):
    assert got.shape == golden.shape and got.dtype == golden.dtype
    assert torch.equal(got.cpu(), golden.cpu()), (digest(got), digest(golden))


def cpu_rna(t):
    a = t.numpy().view(np.uint32)
    b = np.where((a & 0x7f800000) == 0x7f800000, a,
                 (a + np.uint32(0x1000)) & np.uint32(0xffffe000)).copy()
    return torch.from_numpy(b.view(np.float32))


