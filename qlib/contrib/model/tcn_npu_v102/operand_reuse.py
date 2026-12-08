from .ops_loader import library_path
"""Share exact padded RNA operands between the compatible convolution kernels."""
import ctypes
from pathlib import Path

from .reuse import ReferenceWeightReuse


class OperandReuse(ReferenceWeightReuse):
    def __init__(self, base):
        super().__init__(base)
        self.operands = {}
        self.partials = {}
        self.d1_tile = {}
        self.hits = self.misses = 0
        self.bytes = 0
        ptr = ctypes.c_void_p
        root = library_path(".")
        d1 = ctypes.CDLL(str(root/"libv102_d1.so")).launch_v102_d1
        d1.argtypes = [ptr]*5+[ctypes.c_int]*2+[ptr]
        d1.restype = ctypes.c_int
        deep = ctypes.CDLL(str(root/"libv102_deep_zero.so")).launch_v102_wgrad_address
        deep.argtypes = [ptr]*6+[ctypes.c_int]*4+[ptr]
        deep.restype = ctypes.c_int
        self.d1, self.deep = d1, deep

    def pack(self, tensor):
        self.checked_stream()
        key = id(tensor)
        if key in self.operands:
            source, version, padded = self.operands[key]
            assert source is tensor and tensor._version == version
            self.hits += 1
            return padded
        n, channels, times = tensor.shape
        assert (n,times)==(2000,20) and channels in (20,32)
        padded = tensor.new_empty((n*times+1,channels))
        padded[:-1].copy_(self.base["q"](tensor.transpose(1,2)).reshape(-1,channels))
        padded[-1].zero_()
        self.operands[key] = (tensor,tensor._version,padded)
        self.misses += 1
        self.bytes += padded.numel()*padded.element_size()
        return padded

    def end_step(self):
        self.operands.clear()

    def conv(self, x, weight, bias, dilation, coords, *, backward=False, stream):
        # A one-row zero sentinel follows the real NTC rows for address gathers.
        packed = self.pack(x)[:-1].view(x.shape[0],20,x.shape[1])
        return self.base["conv"](packed,weight,bias,dilation,backward=backward,
                                 coords=coords,already_packed=True)

    def weight_grad(self, x,g,dilation,schedule):
        stream = self.checked_stream()
        channels = x.shape[1]
        gx, xx = self.pack(g), self.pack(x)
        offsets, addresses = schedule
        out = x.new_empty((32,channels,7))
        tile = self.d1_tile.get(channels,0) if dilation==1 else 4
        if not tile:
            rc = self.d1(gx.data_ptr(),xx.data_ptr(),out.data_ptr(),offsets.data_ptr(),
                         addresses.data_ptr(),channels,256,stream)
        else:
            split = 1 if dilation==1 else 28
            key = (channels,x.device,stream,split)
            part = self.partials.get(key)
            if part is None:
                part = self.partials[key] = x.new_empty((split,32,channels,7))
            rc = self.deep(gx.data_ptr(),xx.data_ptr(),part.data_ptr(),out.data_ptr(),
                           offsets.data_ptr(),addresses.data_ptr(),channels,split,tile,48,stream)
        assert rc==0
        return out


class PooledOperandReuse(OperandReuse):
    """Write each packed operand in-place, reusing its zero-sentinel allocation."""
    def __init__(self, base):
        super().__init__(base)
        self.pool = {}
        self.used = {}

    def end_step(self):
        super().end_step()
        self.used.clear()

    def pack(self, tensor):
        stream = self.checked_stream()
        key = id(tensor)
        if key in self.operands:
            source, version, padded = self.operands[key]
            assert source is tensor and tensor._version == version
            self.hits += 1
            return padded
        n, channels, times = tensor.shape
        assert (n,times)==(2000,20) and channels in (20,32) and tensor.dtype==self.torch.float32
        bucket = (n,channels,tensor.device,stream)
        pool = self.pool.setdefault(bucket,[])
        slot = self.used.get(bucket,0)
        if slot == len(pool):
            padded = tensor.new_empty((n*times+1,channels))
            padded[-1].zero_()
            pool.append(padded)
        padded = pool[slot]
        self.used[bucket] = slot+1
        packed = padded[:-1].view(n,times,channels)
        packed.copy_(tensor.transpose(1,2))
        bits = packed.view(self.torch.int32)
        bits.add_(4096)
        bits.bitwise_and_(-8192)
        self.operands[key] = (tensor,tensor._version,padded)
        self.misses += 1
        self.bytes += padded.numel()*padded.element_size()
        return padded
