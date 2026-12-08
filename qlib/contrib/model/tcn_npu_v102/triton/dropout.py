import triton
import triton.language as tl
@triton.jit
def dropout(X,Y,M,N:tl.constexpr,T:tl.constexpr,OFF,B:tl.constexpr,SEED0:tl.constexpr,SEED1:tl.constexpr):
 q=tl.program_id(0)*B+tl.arange(0,B)
 c0=(q//T+OFF//4).to(tl.uint32);c1=tl.full((B,),0,tl.uint32);c2=(q%T).to(tl.uint32);c3=tl.full((B,),0,tl.uint32)
 k0=tl.full((),SEED0,tl.uint32);k1=tl.full((),SEED1,tl.uint32)
 for r in tl.static_range(10):
  t0=(c0&65535)*8019;t1=((c0>>16)&65535)*8019+((t0>>16)&65535);t2=(c0&65535)*53841+(t1&65535)
  ul=(t2<<16)|(t0&65535);uh=((c0>>16)&65535)*53841+((t1>>16)&65535)+((t2>>16)&65535)
  s0=(c2&65535)*36183;s1=((c2>>16)&65535)*36183+((s0>>16)&65535);s2=(c2&65535)*52638+(s1&65535)
  vl=(s2<<16)|(s0&65535);vh=((c2>>16)&65535)*52638+((s1>>16)&65535)+((s2>>16)&65535)
  c0=vh^c1^tl.full((),(SEED0+r*2654435769)&4294967295,tl.uint32);c1=vl;c2=uh^c3^tl.full((),(SEED1+r*3144134277)&4294967295,tl.uint32);c3=ul
  k0=k0+2654435769;k1=k1+3144134277
 for lane in tl.static_range(4):
  u=c0 if lane==0 else (c1 if lane==1 else (c2 if lane==2 else c3))
  keep=((((u>>16)&65535).to(tl.float32)*65536.0+(u&65535).to(tl.float32))*2.3283064365386963e-10+1.1641532182693481e-10)<0.5
  ix=q*4+lane;x=tl.load(X+ix,ix<N,0)
  tl.store(Y+ix,x*keep.to(tl.float32)*2,ix<N);tl.store(M+ix,keep,ix<N)
