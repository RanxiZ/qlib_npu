import triton
import triton.language as tl
@triton.jit
def partial(X,Y,O,B:tl.constexpr):
 i=tl.program_id(0)*B+tl.arange(0,B);n=i//640;oc=(i//20)%32;ic=i%20
 acc=tl.full((B,),0,tl.float32)
 for g in range(5):
  cb=acc.to(tl.int32,bitcast=True);em=tl.where(acc!=0,((cb>>23)&255)-127,-1000)
  a0=tl.load(Y+(n*32+oc)*20+g*4+0,i<2000*640,0)
  b0=tl.load(X+(n*20+ic)*20+g*4+0,i<2000*640,0)
  ab0=(a0.to(tl.int32,bitcast=True)+4096)&-8192;bb0=(b0.to(tl.int32,bitcast=True)+4096)&-8192
  a0=ab0.to(tl.float32,bitcast=True);b0=bb0.to(tl.float32,bitcast=True);p0=a0*b0
  pe0=((ab0>>23)&255)+((bb0>>23)&255)-254
  em=tl.maximum(em,tl.where((a0!=0)&(b0!=0),pe0,-1000))
  a1=tl.load(Y+(n*32+oc)*20+g*4+1,i<2000*640,0)
  b1=tl.load(X+(n*20+ic)*20+g*4+1,i<2000*640,0)
  ab1=(a1.to(tl.int32,bitcast=True)+4096)&-8192;bb1=(b1.to(tl.int32,bitcast=True)+4096)&-8192
  a1=ab1.to(tl.float32,bitcast=True);b1=bb1.to(tl.float32,bitcast=True);p1=a1*b1
  pe1=((ab1>>23)&255)+((bb1>>23)&255)-254
  em=tl.maximum(em,tl.where((a1!=0)&(b1!=0),pe1,-1000))
  a2=tl.load(Y+(n*32+oc)*20+g*4+2,i<2000*640,0)
  b2=tl.load(X+(n*20+ic)*20+g*4+2,i<2000*640,0)
  ab2=(a2.to(tl.int32,bitcast=True)+4096)&-8192;bb2=(b2.to(tl.int32,bitcast=True)+4096)&-8192
  a2=ab2.to(tl.float32,bitcast=True);b2=bb2.to(tl.float32,bitcast=True);p2=a2*b2
  pe2=((ab2>>23)&255)+((bb2>>23)&255)-254
  em=tl.maximum(em,tl.where((a2!=0)&(b2!=0),pe2,-1000))
  a3=tl.load(Y+(n*32+oc)*20+g*4+3,i<2000*640,0)
  b3=tl.load(X+(n*20+ic)*20+g*4+3,i<2000*640,0)
  ab3=(a3.to(tl.int32,bitcast=True)+4096)&-8192;bb3=(b3.to(tl.int32,bitcast=True)+4096)&-8192
  a3=ab3.to(tl.float32,bitcast=True);b3=bb3.to(tl.float32,bitcast=True);p3=a3*b3
  pe3=((ab3>>23)&255)+((bb3>>23)&255)-254
  em=tl.maximum(em,tl.where((a3!=0)&(b3!=0),pe3,-1000))
  em=tl.maximum(em,-100);unit=((em+103)<<23).to(tl.float32,bitcast=True)
  total=(acc/unit).to(tl.int32)+(p0/unit).to(tl.int32)+(p1/unit).to(tl.int32)+(p2/unit).to(tl.int32)+(p3/unit).to(tl.int32)
  f=total.to(tl.float32);back=f.to(tl.int32);over=(tl.abs(back)>tl.abs(total)).to(tl.int32)
  acc=(f.to(tl.int32,bitcast=True)-over).to(tl.float32,bitcast=True)*unit
 tl.store(O+i,acc,i<2000*640)
@triton.jit
def ordered(P,O,B:tl.constexpr):
 i=tl.program_id(0)*B+tl.arange(0,B)
 a=tl.full((B,),0,tl.float32)
 for n in range(2000):
  a=a+tl.load(P+n*640+i,i<640,0)
 tl.store(O+i,a,i<640)
