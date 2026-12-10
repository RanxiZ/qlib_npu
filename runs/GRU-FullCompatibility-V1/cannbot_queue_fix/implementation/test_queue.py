"""Offline checker tests and opt-in NPU A-E regression. No NPU imports at collection."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
import pytest

from queue_checks import ROOT, GOLD, ORDERS, digest, exact, check, cpu_rna

def test_cpu_exact_and_fault_detection():
    for role in ('input','recurrent'):
        assert digest(exact(role))['sha256'] == GOLD[role]['sha256']
    for bad in (exact('recurrent'), torch.zeros(192,64), exact('input').T):
        with pytest.raises(AssertionError):
            check(bad, exact('input'))
    overwritten = exact('input'); overwritten[0,0] = 0
    with pytest.raises(AssertionError):
        check(overwritten, exact('input'))


def test_source_boundary():
    src = (ROOT/'l1_dw_rna_reg.asc').read_text()
    assert 'RunOpApiV2("l1_dw_rna_reg_pack", launch, false)' in src
    assert '[s, g, os, og, cores, launch_stream, stream]' in src
    assert src.count('NPUCachingAllocator::recordStream(') == 4
    assert 'synchronize' not in src.lower() and 'stream(true)' not in src
    assert json.loads((ROOT/'source_proof.json').read_text())['device_body_identical']


@pytest.mark.parametrize('case', list(ORDERS))
@pytest.mark.parametrize('custom_stream', [False, True])
@pytest.mark.parametrize('read_each', [False, True])
def test_npu_isolated(case, custom_stream, read_each):
    if os.environ.get('RNA_RUN_NPU') != '1':
        pytest.skip('explicit target execution opt-in required')
    # A fresh interpreter loads exactly one library: namespace stays frozen.
    subprocess.run([sys.executable, str(ROOT/'queue_worker.py'), case,
                    str(int(custom_stream)), str(int(read_each))], check=True)
