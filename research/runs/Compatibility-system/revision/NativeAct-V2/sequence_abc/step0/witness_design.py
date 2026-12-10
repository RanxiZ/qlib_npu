"""Validate numerical separation of proposed synthetic cases without CUDA."""
import json
import math
import struct

def fp32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]

def tf32_rne(value):
    bits, = struct.unpack("<I", struct.pack("<f", value))
    rounded = (bits + 0xFFF + ((bits >> 13) & 1)) & 0xFFFFE000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]

def output(candidate_logit):
    # Only for selecting well-separated signatures, not a reference for native tanh.
    return fp32(0.5 * math.tanh(candidate_logit))

small = 2.0 ** -24
half_reset = 0.5
input_bias, recurrent_bias = 1.0, -2.0
input_then_recurrent = fp32(fp32(small + input_bias) + half_reset * recurrent_bias)
combine_biases_first = fp32(small + fp32(input_bias + half_reset * recurrent_bias))
assert input_then_recurrent == 0.0 and combine_biases_first == small

x, w = 1.0 + 2.0 ** -12, 2.0 ** -3
assert tf32_rne(x) == 1.0 and tf32_rne(w) == w
input_signatures = [output(fp32(x * w)), output(fp32(tf32_rne(x) * w))]
weight_signatures = [output(fp32(w * x)), output(fp32(w * tf32_rne(x)))]
assert input_signatures[0] != input_signatures[1]
assert weight_signatures[0] != weight_signatures[1]
assert fp32(fp32(1 + small) - 1) == 0
assert fp32(fp32(1 - 1) + small) == small

print(json.dumps({
    "candidate_dot": {
        "left_to_right": output(0.0),
        "small_term_retained": output(small),
    },
    "bias_only_candidates": {
        "input_bias_n_quarter": output(0.25),
        "recurrent_bias_n_half_reset_half": output(0.25),
        "recurrent_bias_n_half_reset_omitted": output(0.5),
    },
    "dual_relay_note": "The second layer applies another candidate nonlinear transform and may round the relay input. Use this arm for propagation controls, not to read the split reference values directly.",
    "candidate_bias_order": {
        "input_then_recurrent": output(input_then_recurrent),
        "combine_biases_first": output(combine_biases_first),
    },
    "candidate_projection": {
        "x_only_fp32_then_tf32_rne": input_signatures,
        "w_only_fp32_then_tf32_rne": weight_signatures,
    },
}, indent=2))
