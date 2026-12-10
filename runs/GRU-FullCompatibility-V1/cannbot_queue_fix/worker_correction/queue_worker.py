"""Corrected worker: actual precision scope is also exercised by --preflight."""
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import torch
import torch_npu
from queue_checks import ROOT, ORDERS, exact, digest, check, cpu_rna
import wrapper


@contextlib.contextmanager
def precision_scope():
    policy = torch.npu.matmul
    saved_hf32, saved_cube = policy.allow_hf32, policy.cube_math_type
    # None is "not explicitly configured", not an accepted setter value.
    if saved_cube is not None:
        raise RuntimeError("Expected unchanged unspecified cube policy; refuse precision substitution")
    if not isinstance(saved_hf32, bool):
        raise TypeError("Unexpected allow_hf32 getter contract")
    try:
        policy.allow_hf32 = False
        if policy.allow_hf32 or policy.cube_math_type is not None:
            raise RuntimeError("Ordinary FP32 precondition not established")
        yield
    finally:
        policy.allow_hf32 = saved_hf32
        # This worker never writes cube_math_type. There is no justified None reset.
        if policy.cube_math_type is not saved_cube:
            raise RuntimeError("Cube policy changed unexpectedly; cannot restore unspecified state by setter")
        if policy.allow_hf32 is not saved_hf32:
            raise RuntimeError("allow_hf32 restoration failed")


def preflight():
    assert torch.__version__.startswith('2.10.0')
    assert torch_npu.__version__ == '2.10.0.post4'
    assert sys.version_info[:3] == (3, 12, 13)
    before = (torch.npu.matmul.allow_hf32, torch.npu.matmul.cube_math_type)
    # Exercise the actual configuration and exception-finally restoration path.
    with precision_scope():
        assert not torch.npu.matmul.allow_hf32 and torch.npu.matmul.cube_math_type is None
    try:
        with precision_scope():
            raise ValueError("intentional restoration check")
    except ValueError:
        pass
    assert (torch.npu.matmul.allow_hf32, torch.npu.matmul.cube_math_type) == before
    assert not torch.npu.is_initialized()
    print(json.dumps({'worker_config_preflight':'PASS','cube_policy':'untouched_unspecified',
                      'normal_and_exception_restore':True,'npu_initialized':False}),flush=True)


def main():
    with precision_scope():
        assert os.environ.get('RNA_RUN_NPU') == '1'
        assert torch.__version__.startswith('2.10.0')
        assert torch_npu.__version__ == '2.10.0.post4'
        assert sys.version_info[:3] == (3,12,13)
        lib = wrapper.load_library(os.environ.get('RNA_LIBRARY'))
        # Mature RNA is independently supplied, never registered under the candidate namespace.
        spec = importlib.util.spec_from_file_location('mature_rna', os.environ['RNA_MATURE_MODULE'])
        ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
        case, custom, read_each = sys.argv[1], bool(int(sys.argv[2])), bool(int(sys.argv[3]))
        stream = torch.npu.Stream() if custom else torch.npu.current_stream()
        held=[]; records=[]
        with torch.npu.stream(stream):
            for role in ORDERS[case]:
                scale = 1. if role == 'input' else -2.
                s=torch.zeros(16000,64,device='npu'); g=torch.zeros(16000,192,device='npu')
                s[:8,0]=scale; g[:8,0]=.25; g[:8,1]=.125
                value=wrapper.l1_dw(s,g)
                # No readback between submissions in primary path. Keep ALL results, not a role dict.
                held.append((role,value,s,g))
                if read_each: records.append({'controlled_immediate':digest(value)})
                if case == 'E':
                    # Release temporary pack inputs/outputs; subsequent same-stream consumers retain ordering.
                    for _ in range(4):
                        wrapper.l1_dw(s+0.,g+0.)
            refs=[ref.l1_dw(s,g,convert=True) for _,_,s,g in held]
            # Dense bit-pattern coverage crosses every tile, including final tile; CPU independent oracle.
            dense_s=torch.arange(16000*64,dtype=torch.float32).reshape(16000,64).mul_(1e-7)
            dense_g=torch.arange(16000*192,dtype=torch.float32).reshape(16000,192).mul_(-1e-7)
            ps,pg=wrapper.pack(dense_s.to('npu'),dense_g.to('npu'))
        # Readback is only after complete sequences and device references have been submitted.
        for (role,value,s,g),gold in zip(held,refs):
            cpu=value.cpu(); mature=gold.cpu(); independent=exact(role)
            records.append({'role':role,'output':digest(cpu),'cpu_exact':digest(independent),
                            'device_mature':digest(mature),'pointer':value.data_ptr()})
            # Log both sides before assertions, including when device reference itself is polluted.
        print(json.dumps({'case':case,'custom_stream':custom,'read_each':read_each,
         'library':str(lib),'library_sha256':hashlib.sha256(lib.read_bytes()).hexdigest(),
         'source_sha256':hashlib.sha256((ROOT/'l1_dw_rna_reg.asc').read_bytes()).hexdigest(),
         'records':records},sort_keys=True),flush=True)
        for (role,value,_,_),gold in zip(held,refs):
            check(value,exact(role)); check(gold,exact(role)); check(value,gold)
        for i,(_,v,_,_) in enumerate(held):
            for _,w,_,_ in held[i+1:]:
                assert v.data_ptr()+v.numel()*4 <= w.data_ptr() or w.data_ptr()+w.numel()*4 <= v.data_ptr()
        check(ps,cpu_rna(dense_s));check(pg,cpu_rna(dense_g))


if __name__ == '__main__':
    if sys.argv[1:] == ['--preflight']:
        preflight()
    else:
        main()
