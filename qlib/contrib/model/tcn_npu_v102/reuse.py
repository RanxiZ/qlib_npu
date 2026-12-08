from .ops_loader import library_path
"""Step-scoped reuse of the two V102 K7 weight layouts."""
import ctypes
from contextlib import contextmanager
from pathlib import Path


class WeightReuse:
    def __init__(self, base, *, scale=False, activation_pack=False, audit=False):
        self.base = base
        self.scope = base["scope"]
        self.torch = base["torch"]
        self.activation_pack = activation_pack
        self.audit = audit
        self.entries = {}
        self.activations = {}
        self.stream_id = None
        library = ctypes.CDLL(str(library_path(f"libv102_reuse_{int(scale)}.so")))
        ptr = ctypes.c_void_p
        integer = ctypes.c_int
        self.pack_weight = library.launch_pack_weight
        self.pack_weight.argtypes = [ptr]*3 + [integer, ptr]
        self.pack_weight.restype = None
        self.pack_activation = library.launch_pack_activation
        self.pack_activation.argtypes = [ptr]*2 + [integer]*2 + [ptr]
        self.pack_activation.restype = integer
        self.launch = library.launch_v102_k7
        self.launch.argtypes = [ptr]*5 + [integer]*6 + [ptr]
        self.launch.restype = integer

    @contextmanager
    def step(self):
        assert self.stream_id is None and not self.entries
        self.stream_id = self.base["stream"]()
        try:
            yield
        finally:
            self.entries.clear()
            self.activations.clear()
            self.stream_id = None

    def checked_stream(self):
        stream = self.base["stream"]()
        assert self.stream_id == stream, "Packed buffer used outside its update or on a different stream"
        return stream

    def prepare(self, weight, stream):
        channels = weight.shape[1]
        fw = weight.new_empty((32, 7, channels))
        dx = weight.new_empty((channels, 7, 32))
        self.pack_weight(weight.data_ptr(), fw.data_ptr(), dx.data_ptr(), channels, stream)
        if self.audit:
            q, sha = self.base["q"], self.base["sha"]
            assert sha(fw) == sha(q(weight.permute(0, 2, 1)))
            assert sha(dx) == sha(q(weight.permute(1, 2, 0)))
        return fw, dx

    def conv(self, x, weight, bias, dilation, coords, *, backward=False, stream):
        n, ci, _ = x.shape
        if self.activation_pack and x.is_contiguous():
            key = (n, ci, x.device)
            packed = self.activations.get(key)
            if packed is None:
                packed = self.activations[key] = x.new_empty((n, 20, ci))
            assert self.pack_activation(x.data_ptr(), packed.data_ptr(), n, ci, stream) == 0
            if self.audit:
                assert self.base["sha"](packed) == self.base["sha"](self.base["q"](x.transpose(1, 2)))
        else:
            packed = self.base["q"](x.transpose(1, 2))
        channels = weight.shape[0] if backward else weight.shape[2]
        times = 20 if coords is None else coords.numel()
        make = self.torch.empty if times == 20 else self.torch.zeros
        output = make((n, channels if backward else 32, 20), device=x.device, dtype=x.dtype)
        assert self.launch(packed.data_ptr(), weight.data_ptr(), None if backward else bias.data_ptr(),
                           output.data_ptr(), None if coords is None else coords.data_ptr(),
                           n, times, channels, dilation, int(backward), 48, stream) == 0
        return output

    @staticmethod
    def version(module):
        return (id(module.weight_g), module.weight_g._version,
                id(module.weight_v), module.weight_v._version)

    def forward(self, x, module):
        if module.kernel_size[0] == 1:
            return self.base["old_fw"](x, module)
        stream = self.checked_stream()
        assert module not in self.entries
        weight = self.scope["weight"](module).contiguous()
        fw, dx = self.prepare(weight, stream)
        self.entries[module] = (self.version(module), weight, fw, dx)
        return self.conv(x, fw, module.bias, module.dilation[0],
                         self.base["fwd_positions"].get(module), stream=stream)

    def backward(self, g, module):
        if module.kernel_size[0] == 1:
            return self.base["old_dx"](g, module)
        stream = self.checked_stream()
        version, _, _, dx = self.entries[module]
        assert version == self.version(module), "WeightNorm parameters changed within an update"
        return self.conv(g, dx, None, module.dilation[0], self.base["bwd_positions"].get(module),
                         backward=True, stream=stream)


class ReferenceWeightReuse(WeightReuse):
    """Isolation control using the original operators for everything except layout reuse."""
    def prepare(self, weight, stream):
        rounded = self.base["q"](weight)
        return rounded.permute(0, 2, 1).contiguous(), rounded.permute(1, 2, 0).contiguous()

    def conv(self, x, weight, bias, dilation, coords, *, backward=False, stream):
        return self.base["conv"](self.base["q"](x.transpose(1, 2)), weight, bias, dilation,
                                 backward=backward, coords=coords, already_packed=True)


class ReferenceLayoutScaledConv(WeightReuse):
    """Test the T26 scale form with the original weight and activation packing."""
    prepare = ReferenceWeightReuse.prepare
