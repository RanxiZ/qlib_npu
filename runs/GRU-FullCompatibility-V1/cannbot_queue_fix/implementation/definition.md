# Definition
Target: user-specified Ascend950PR / dav-3510; not hardware-detected.
For each FP32 word u: exponent==0x7f800000 -> u, else ((u+0x1000) mod 2^32)&0xffffe000.
This is equivalent to l1_dw_rna.py arithmetic-shift/increment/shift, including signed zero, subnormals, and overflow to signed infinity. NaN payloads remain unchanged. No float cast or HF32 substitution.
Inputs source [16000,64], gate [16000,192], same NPU device, FP32 contiguous. Converter returns separate contiguous tensors of the same shapes; final Python candidate returns gate_RNA.T @ source_RNA [192,64]. Both ih/hh paths use independently supplied paired operands. Other GRU boundaries are outside scope. cuDNN internal operands and reduction order UNKNOWN.
