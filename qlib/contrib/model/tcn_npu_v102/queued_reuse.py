from .ops_loader import library_path
"""Submit the exact K7 operations in Torch NPU task order."""
from contextlib import contextmanager
from pathlib import Path
from .operand_reuse import PooledOperandReuse


class QueuedReuse(PooledOperandReuse):
    def __init__(self, base):
        super().__init__(base)
        self.torch.ops.load_library(str(library_path("v102_queued.so")))
        self.queued = self.torch.ops.v102_queued

    def prepare(self, weight, stream):
        return self.queued.weights(weight)

    def conv(self, x, weight, bias, dilation, coords, *, backward=False, stream):
        packed = self.pack(x)[:-1].view(x.shape[0],20,x.shape[1])
        return self.queued.convolve(packed,weight,bias,coords,dilation,backward)

    def weight_grad(self, x, g, dilation, schedule):
        offsets, addresses = schedule
        return self.queued.wgrad(self.pack(x),self.pack(g),offsets,addresses,dilation)

    @contextmanager
    def fixed_evaluation(self):
        with self.step():
            stream = self.checked_stream()
            modules = [m for block in self.base["model"].tcn.network
                       for m in (block.conv1,block.conv2)]
            packed = {m:self.prepare(self.scope["weight"](m).contiguous(),stream)[0] for m in modules}
            versions = {m:self.version(m) for m in modules}

            def forward(x,module):
                if module.kernel_size[0]==1:
                    return self.base["old_fw"](x,module)
                self.checked_stream()
                return self.queued.convolve(self.base["q"](x.transpose(1,2)),packed[module],
                                            module.bias,self.base["fwd_positions"].get(module),
                                            module.dilation[0],False)

            yield forward
            assert all(self.version(m)==version for m,version in versions.items())
