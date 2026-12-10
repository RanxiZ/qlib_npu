"""Compare two actual single-cell boundary receipts and classify sampled stages."""
import json
from pathlib import Path
import struct
import sys

here = Path(__file__).resolve().parent

def read(path):
    start, row, end = Path(path).read_text().splitlines()
    assert (start,end)==("GRU_N_BOUNDARY_BEGIN","GRU_N_BOUNDARY_END")
    return json.loads(row)

def as_float(word):
    return struct.unpack("<f",struct.pack("<i",word))[0]

def field(row, source, field_name, i):
    cols = row["native_observed_columns" if source=="native" else "auxiliary_columns"]
    return row[f"{source}_fp32_bits"][i][cols.index(field_name)]

def main(path):
    a, n = read(path), read(here/"npu_boundary.log")
    assert a["platform"]=="cuda" and n["platform"]=="npu"
    assert "A100" in a["environment"]["device"]
    ref = next(v for l in (here.parent/"a100_native_receipt.log").read_text().splitlines()
               if l.startswith("{") for v in (json.loads(l),) if v["rows"]==800)
    assert a["inputs"]==n["inputs"]==ref["inputs"]
    assert a["native_hashes"]==dict(y=ref["outputs"][0]["sha"],workspace=ref["outputs"][1]["sha"])
    assert a["coords"]==n["coords"] and len(a["coords"])==32 and a["rows"]==n["rows"]==800
    out=[]
    for i,k in enumerate(a["coords"]):
        a0 = {f:field(a,"native",f,i) for f in a["native_observed_columns"]}
        n0 = {f:field(n,"native",f,i) for f in n["native_observed_columns"]}
        common = [f for f in a["auxiliary_columns"] if field(a,"auxiliary",f,i)==field(n,"auxiliary",f,i)]
        source_ok = all(field(a,"auxiliary",f,i)==a0[k] for f,k in
                        [("r_aux","r"),("n_aux","n"),("z_aux","z"),("hn_bias_aux","hn_bias"),("y_aux","y")])
        same_fma_input = a0["r"]==n0["r"] and a0["hn_bias"]==n0["hn_bias"] and "in_bias" in common
        same_tanh_input = same_fma_input and "fma_fixed_r" in common
        out.append(dict(index=k, partition="diagnostic" if i%2==0 else "holdout",
            native_different=[key for key in a0 if a0[key]!=n0[key]],
            cuda_auxiliary_agrees_with_native=source_ok,
            same_fixed_r_fma_operands=same_fma_input,
            same_recomputed_tanh_argument=same_tanh_input,
            same_argument_aux_tanh_delta=as_float(field(n,"auxiliary","tanh_fma_fixed_r",i))-
                as_float(field(a,"auxiliary","tanh_fma_fixed_r",i)) if same_tanh_input else None))
    print(json.dumps(dict(
        counts_a100=a["match_counts_out_of_51200"],counts_npu=n["match_counts_out_of_51200"],
        cuda_native_direct_scope="r,z,n,previous,hn+bias,y",
        auxiliary_scope="candidate input and FMA/split/tanh results are recomputed, not native observations",
        coordinates=out),indent=2,allow_nan=False))

if __name__=="__main__":
    main(sys.argv[1])
