"""Independent scope/invariant checks; not a substitute for target build or board tests."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
GRU=ROOT.parents[1]
OLD=GRU/'AlignedGRUCell/cannbot_native/native_act_v2/layered_vjp/cannbot_l1_dw/generated'
NEW=ROOT/'implementation'


def main():
    old=(OLD/'l1_dw_rna_reg.asc').read_text()
    new=(NEW/'l1_dw_rna_reg.asc').read_text()
    # Includes can change for host API; device arithmetic and all tile loops must not.
    start='__simd_vf__ inline void rna_vf'
    stop='namespace op_l1_dw_rna_reg {'
    body=lambda s:s[s.index(start):s.index(stop)]
    assert body(old)==body(new),'Device arithmetic/tiling changed'
    forbidden=['aclrtSynchronizeDevice','aclrtSynchronizeStream','torch.npu.synchronize','cuda.synchronize']
    found=[f for f in NEW.rglob('*') if f.is_file() and f.suffix in ['.asc','.cpp','.py']
           for term in forbidden if term in f.read_text() and f.name not in ['run_regression.py'] and not f.name.startswith('test_')]
    # Tests may intentionally synchronize after a whole batch; production must not.
    assert not found,found
    for p in NEW.rglob('*.py'):ast.parse(p.read_text())
    result={'device_body_byte_identical':True,'device_body_sha256':hashlib.sha256(body(new).encode()).hexdigest(),
            'production_global_sync_scan':'PASS','python_AST':'PASS','target_build':'NOT_RUN','board':'NOT_RUN'}
    (ROOT/'independent_review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
