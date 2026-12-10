"""Dependency-free arithmetic check; never opens an NPU device."""
import json
import random
import struct
from pathlib import Path

def oracle(u):
    if u & 0x7f800000 == 0x7f800000:
        return u
    signed = u if u < 0x80000000 else u - 0x100000000
    return (((signed >> 13) + ((u & 0x1fff) >= 0x1000)) << 13) & 0xffffffff

def candidate(u):
    return u if u & 0x7f800000 == 0x7f800000 else ((u + 0x1000) & 0xffffffff) & 0xffffe000

def words():
    out = [0,0x80000000,1,0x80000001,0x7f800000,0xff800000,0x7fc12345,0xff812345,0x7f7fffff,0xff7fffff]
    for sign in [0,0x80000000]:
        for exponent in range(255):
            for mantissa in [0,0x2000,0x7fe000]:
                for low in [0xfff,0x1000,0x1001]:
                    out.append(sign | (exponent << 23) | mantissa | low)
    rng=random.Random(950)
    return out+[rng.getrandbits(32) for _ in range(100000)]

if __name__ == '__main__':
    w=words()
    assert all(oracle(u)==candidate(u) for u in w)
    print(json.dumps({'status':'PASS','words':len(w),'device_executed':False}))
