"""Real CPU checks, no pytest dependency and no torch_npu import."""
import json
from queue_checks import ROOT, GOLD, digest, exact, check
import torch
from host_check import words, oracle, candidate

assert all(oracle(u)==candidate(u) for u in words())
for role in ('input','recurrent'):
    assert digest(exact(role))['sha256']==GOLD[role]['sha256']
bad_values=[exact('recurrent'),torch.zeros(192,64),exact('input').T]
x=exact('input');x[0,0]=0;bad_values.append(x)
for bad in bad_values:
    try: check(bad,exact('input'))
    except AssertionError: pass
    else: raise AssertionError('negative escaped')
for f in ROOT.glob('*.py'): compile(f.read_text(),str(f),'exec')
src=(ROOT/'l1_dw_rna_reg.asc').read_text()
assert src.count('NPUCachingAllocator::recordStream(')==4
assert 'RunOpApiV2("l1_dw_rna_reg_pack", launch, false)' in src
assert '[s, g, os, og, cores, launch_stream, stream]' in src
assert 'synchronize' not in src.lower() and 'stream(true)' not in src
assert json.loads((ROOT/'source_proof.json').read_text())['device_body_identical']
print(json.dumps({'cpu':'PASS','rna_words':len(words()),'exact_sha':'PASS','negative_checks':4,
 'python_syntax':'PASS','host_source':'PASS','torch':torch.__version__,
 'pytest':'NOT RUN: unavailable locally','npu':'NOT RUN','target_compile':'NOT RUN'}))
