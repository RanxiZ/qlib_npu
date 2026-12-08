import triton
import triton.language as tl
@triton.jit
def fprop(X,W,Bias,O,N:tl.constexpr,CI:tl.constexpr,K:tl.constexpr,D:tl.constexpr,B:tl.constexpr):
 i=tl.program_id(0)*B+tl.arange(0,B);n=i//640;oc=(i//20)%32;t=i%20
 acc=tl.full((B,),0,tl.float32)
 for j in range(K):
  src=t+j*D-(K-1)*D
  for g in range(CI//4):
   cb=acc.to(tl.int32,bitcast=True);em=tl.where(acc!=0,((cb>>23)&255)-127,-1000)
   a0=tl.load(X+(n*CI+g*4+0)*20+src,(i<N*640)&(src>=0)&(src<20),0)
   b0=tl.load(W+(oc*CI+g*4+0)*K+j,i<N*640,0)
   ab0=(a0.to(tl.int32,bitcast=True)+4096)&-8192;bb0=(b0.to(tl.int32,bitcast=True)+4096)&-8192
   a0=ab0.to(tl.float32,bitcast=True);b0=bb0.to(tl.float32,bitcast=True);p0=a0*b0
   pe0=((ab0>>23)&255)+((bb0>>23)&255)-254
   em=tl.maximum(em,tl.where((a0!=0)&(b0!=0),pe0,-1000))
   a1=tl.load(X+(n*CI+g*4+1)*20+src,(i<N*640)&(src>=0)&(src<20),0)
   b1=tl.load(W+(oc*CI+g*4+1)*K+j,i<N*640,0)
   ab1=(a1.to(tl.int32,bitcast=True)+4096)&-8192;bb1=(b1.to(tl.int32,bitcast=True)+4096)&-8192
   a1=ab1.to(tl.float32,bitcast=True);b1=bb1.to(tl.float32,bitcast=True);p1=a1*b1
   pe1=((ab1>>23)&255)+((bb1>>23)&255)-254
   em=tl.maximum(em,tl.where((a1!=0)&(b1!=0),pe1,-1000))
   a2=tl.load(X+(n*CI+g*4+2)*20+src,(i<N*640)&(src>=0)&(src<20),0)
   b2=tl.load(W+(oc*CI+g*4+2)*K+j,i<N*640,0)
   ab2=(a2.to(tl.int32,bitcast=True)+4096)&-8192;bb2=(b2.to(tl.int32,bitcast=True)+4096)&-8192
   a2=ab2.to(tl.float32,bitcast=True);b2=bb2.to(tl.float32,bitcast=True);p2=a2*b2
   pe2=((ab2>>23)&255)+((bb2>>23)&255)-254
   em=tl.maximum(em,tl.where((a2!=0)&(b2!=0),pe2,-1000))
   a3=tl.load(X+(n*CI+g*4+3)*20+src,(i<N*640)&(src>=0)&(src<20),0)
   b3=tl.load(W+(oc*CI+g*4+3)*K+j,i<N*640,0)
   ab3=(a3.to(tl.int32,bitcast=True)+4096)&-8192;bb3=(b3.to(tl.int32,bitcast=True)+4096)&-8192
   a3=ab3.to(tl.float32,bitcast=True);b3=bb3.to(tl.float32,bitcast=True);p3=a3*b3
   pe3=((ab3>>23)&255)+((bb3>>23)&255)-254
   em=tl.maximum(em,tl.where((a3!=0)&(b3!=0),pe3,-1000))
   em=tl.maximum(em,-100);unit=((em+103)<<23).to(tl.float32,bitcast=True)
   total=(acc/unit).to(tl.int32)+(p0/unit).to(tl.int32)+(p1/unit).to(tl.int32)+(p2/unit).to(tl.int32)+(p3/unit).to(tl.int32)
   f=total.to(tl.float32);back=f.to(tl.int32);over=(tl.abs(back)>tl.abs(total)).to(tl.int32)
   acc=(f.to(tl.int32,bitcast=True)-over).to(tl.float32,bitcast=True)*unit
 bias=tl.load(Bias+oc,i<N*640,0);tl.store(O+i,acc+bias,i<N*640)
@triton.jit
def dgrad(Y,W,O,N:tl.constexpr,CI:tl.constexpr,K:tl.constexpr,D:tl.constexpr,B:tl.constexpr):
 i=tl.program_id(0)*B+tl.arange(0,B);n=i//(CI*20);ic=(i//20)%CI;t=i%20
 acc=tl.full((B,),0,tl.float32)
 TILE:tl.constexpr=16 if D<=2 else 32
 for base in range(32//TILE):
  for j in range(K):
   src=t+(K-1)*D-j*D
   for g in range(TILE//4):
    cb=acc.to(tl.int32,bitcast=True);em=tl.where(acc!=0,((cb>>23)&255)-127,-1000)
    a0=tl.load(Y+(n*32+base*TILE+g*4+0)*20+src,(i<N*CI*20)&(src<20)&(src>=0),0)
    b0=tl.load(W+((base*TILE+g*4+0)*CI+ic)*K+j,i<N*CI*20,0)
    ab0=(a0.to(tl.int32,bitcast=True)+4096)&-8192;bb0=(b0.to(tl.int32,bitcast=True)+4096)&-8192
    a0=ab0.to(tl.float32,bitcast=True);b0=bb0.to(tl.float32,bitcast=True);p0=a0*b0
    pe0=((ab0>>23)&255)+((bb0>>23)&255)-254
    em=tl.maximum(em,tl.where((a0!=0)&(b0!=0),pe0,-1000))
    a1=tl.load(Y+(n*32+base*TILE+g*4+1)*20+src,(i<N*CI*20)&(src<20)&(src>=0),0)
    b1=tl.load(W+((base*TILE+g*4+1)*CI+ic)*K+j,i<N*CI*20,0)
    ab1=(a1.to(tl.int32,bitcast=True)+4096)&-8192;bb1=(b1.to(tl.int32,bitcast=True)+4096)&-8192
    a1=ab1.to(tl.float32,bitcast=True);b1=bb1.to(tl.float32,bitcast=True);p1=a1*b1
    pe1=((ab1>>23)&255)+((bb1>>23)&255)-254
    em=tl.maximum(em,tl.where((a1!=0)&(b1!=0),pe1,-1000))
    a2=tl.load(Y+(n*32+base*TILE+g*4+2)*20+src,(i<N*CI*20)&(src<20)&(src>=0),0)
    b2=tl.load(W+((base*TILE+g*4+2)*CI+ic)*K+j,i<N*CI*20,0)
    ab2=(a2.to(tl.int32,bitcast=True)+4096)&-8192;bb2=(b2.to(tl.int32,bitcast=True)+4096)&-8192
    a2=ab2.to(tl.float32,bitcast=True);b2=bb2.to(tl.float32,bitcast=True);p2=a2*b2
    pe2=((ab2>>23)&255)+((bb2>>23)&255)-254
    em=tl.maximum(em,tl.where((a2!=0)&(b2!=0),pe2,-1000))
    a3=tl.load(Y+(n*32+base*TILE+g*4+3)*20+src,(i<N*CI*20)&(src<20)&(src>=0),0)
    b3=tl.load(W+((base*TILE+g*4+3)*CI+ic)*K+j,i<N*CI*20,0)
    ab3=(a3.to(tl.int32,bitcast=True)+4096)&-8192;bb3=(b3.to(tl.int32,bitcast=True)+4096)&-8192
    a3=ab3.to(tl.float32,bitcast=True);b3=bb3.to(tl.float32,bitcast=True);p3=a3*b3
    pe3=((ab3>>23)&255)+((bb3>>23)&255)-254
    em=tl.maximum(em,tl.where((a3!=0)&(b3!=0),pe3,-1000))
    em=tl.maximum(em,-100);unit=((em+103)<<23).to(tl.float32,bitcast=True)
    total=(acc/unit).to(tl.int32)+(p0/unit).to(tl.int32)+(p1/unit).to(tl.int32)+(p2/unit).to(tl.int32)+(p3/unit).to(tl.int32)
    f=total.to(tl.float32);back=f.to(tl.int32);over=(tl.abs(back)>tl.abs(total)).to(tl.int32)
    acc=(f.to(tl.int32,bitcast=True)-over).to(tl.float32,bitcast=True)*unit
 tl.store(O+i,acc,i<N*CI*20)
