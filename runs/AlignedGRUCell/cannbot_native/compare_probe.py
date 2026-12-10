"""Adapt the compact A100 probe schema to the already frozen 950PR comparator."""
from collections import Counter
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
lines = Path(sys.argv[1]).read_text().splitlines()
start = lines.index('GRU_N_BOUNDARY_BEGIN')
assert lines[start+2] == 'GRU_N_BOUNDARY_END'
row = json.loads(lines[start+1])
assert any('gru_cell_forward' in k for k in row['kernels'])
columns = ("reset_arg","exp_aux","r_aux","in_bias","hn_bias_aux","mul_fixed_r",
           "fma_fixed_r","tanh_fma_fixed_r","split_fixed_r","tanh_split_fixed_r","z_aux","y_aux")
assert row['aux_columns'].split() == 'reset_arg exp r in_bias hn_bias mul fma tanh_fma split tanh_split z y'.split()
assert row['native_columns'].split() == 'r z n prev hn_bias y'.split()
assert len(row['native']) == len(row['aux']) == len(row['coords']) == 32
n_alias = dict(r_aux='r',z_aux='z',hn_bias_aux='hn_bias',tanh_fma_fixed_r='n_fma',
               tanh_split_fixed_r='n_split',y_aux='y')
normal = dict(platform='cuda', rows=800, environment={'device':'A100 profiled fused cell'},
              inputs=row['inputs'], native_hashes=row['native_hashes'], coords=row['coords'],
              native_observed_columns=('r','z','n','previous','hn_bias','y'),
              auxiliary_columns=columns, native_fp32_bits=row['native'], auxiliary_fp32_bits=row['aux'],
              match_counts_out_of_51200={a:row['counts'][b] for a,b in n_alias.items()})
# The compact CUDA helper uses saved r for both tanh arms. The old comparator's
# n_aux label denotes a separately reconstructed full path, so it is omitted.
nlog=(here.parent/'candidate_n/npu_boundary.log').read_text().splitlines()
n=json.loads(nlog[1])
native=next(json.loads(s) for s in (here.parent/'a100_native_receipt.log').read_text().splitlines() if s.startswith('{'))
assert normal['inputs']==n['inputs']==native['inputs']
assert normal['native_hashes']==dict(y=native['outputs'][0]['sha'],workspace=native['outputs'][1]['sha'])
assert normal['coords']==n['coords']
stats={}
for i,k in enumerate(row['coords']):
    a=dict(zip(columns,row['aux'][i]))
    b=dict(zip(n['auxiliary_columns'],n['auxiliary_fp32_bits'][i]))
    av=dict(zip(normal['native_observed_columns'],row['native'][i]))
    bv=dict(zip(n['native_observed_columns'],n['native_fp32_bits'][i]))
    same_input=all(av[f]==bv[f] for f in ('r','hn_bias')) and all(a[f]==b[f] for f in ('in_bias','fma_fixed_r'))
    stats[k]=dict(split='fit' if i%2==0 else 'holdout',
        native_mismatches=[f for f in av if av[f]!=bv[f]],
        reset_argument_match=a['reset_arg']==b['reset_arg'],
        reset_exp_match=(a['exp_aux']==b['exp_aux']) if a['reset_arg']==b['reset_arg'] else None,
        same_saved_reset_and_fma_tanh_input=same_input,
        cuda_fma_tanh_reproduces_native=a['tanh_fma_fixed_r']==av['n'],
        npu_fixed_tanh_reproduces_native=b['tanh_fma_fixed_r']==bv['n'],
        matched_tanh_input_fp32_bits=a['fma_fixed_r'] if same_input else None,
        cuda_n_fp32_bits=av['n'],
        npu_n_fp32_bits=bv['n'],
        fixed_argument_tanh_matches_across_devices=(a['tanh_fma_fixed_r']==b['tanh_fma_fixed_r']) if same_input else None)

def summarize(records):
    return dict(
        coordinates=len(records),
        native_mismatches=dict(Counter(field for r in records for field in r['native_mismatches'])),
        same_reset_argument=sum(r['reset_argument_match'] for r in records),
        unequal_reset_exp_on_same_argument=sum(r['reset_exp_match'] is False for r in records),
        comparable_tanh_coordinates=sum(r['same_saved_reset_and_fma_tanh_input'] for r in records),
        unequal_tanh_on_same_argument=sum(r['fixed_argument_tanh_matches_across_devices'] is False for r in records),
        npu_fixed_tanh_matches_saved_n=sum(r['npu_fixed_tanh_reproduces_native'] for r in records),
    )

groups = dict(all=summarize(list(stats.values())))
for split in ('fit', 'holdout'):
    groups[split] = summarize([r for r in stats.values() if r['split']==split])
print(json.dumps(dict(cuda_matches_native=row['counts'],summary=groups,coordinate_results=stats),indent=2))
