"""Add candidate-state attribution to the frozen ALSTM CUDA pair receipt."""
import ctypes
import ctypes.util

import torch

import native_pair as core

original_execute, original_pack = core.execute, core.pack
last_values = None
libm = ctypes.CDLL(ctypes.util.find_library('m'))
fmaf = libm.fmaf
fmaf.argtypes = [ctypes.c_float] * 3
fmaf.restype = ctypes.c_float


def capture(values, cell=None):
    global last_values
    last_values = values
    return original_execute(values, cell)


def packed(native):
    out = original_pack(native)
    i,g,_,bi,bh,_ = last_values
    r,_,n,_,hn = native['workspace'].detach().chunk(5,dim=1)
    ic = i[:,128:] + bi[128:]
    hn_matches = int((hn == (g[:,128:] + bh[128:])).sum())
    split = ic + (r * hn)
    fused = torch.addcmul(ic, r, hn)
    flat_idx = torch.linspace(0, n.numel()-1, 32, dtype=torch.long)
    rs,hs,cs,fs = [t.detach().cpu().flatten()[flat_idx].tolist() for t in (r,hn,ic,fused)]
    fused_verified = sum(u==fmaf(a,b,c) for a,b,c,u in zip(rs,hs,cs,fs))
    a,b = split.tanh(),fused.tanh()
    discriminate = a != b
    counts = dict(elements=n.numel(), distinguishable=int(discriminate.sum()),
                  split_only=int(((n==a)&discriminate).sum()),
                  fused_only=int(((n==b)&discriminate).sum()),
                  neither_on_discriminating=int(((n!=a)&(n!=b)&discriminate).sum()),
                  same_pre_activation_outcome=int((~discriminate).sum()),
                  neither_on_shared_outcome=int(((n!=a)&~discriminate).sum()),
                  hn_plus_bias_matches=hn_matches, fmaf_sample_confirmed=fused_verified)
    out['candidate_probe'] = dict(counts=counts, coordinates=original_pack({
        'r':r, 'hn_plus_bias':hn, 'input_candidate_plus_bias':ic,
        'pre_split':split, 'pre_addcmul':fused, 'cuda_tanh_split':a, 'cuda_tanh_addcmul':b,
    }))
    return out


if __name__ == '__main__':
    assert core.A100
    core.execute, core.pack = capture, packed
    try:
        core.main()
    except core.Done:
        print('ALSTM_NATIVE_PAIR_DONE_NO_UPDATE',flush=True)
    else:
        raise RuntimeError('First batch boundary missing')
