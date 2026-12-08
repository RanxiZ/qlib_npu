import triton
import triton.language as tl
@triton.jit
def wgrad(X,Y,O,CI:tl.constexpr,D:tl.constexpr,SPLIT:tl.constexpr,B:tl.constexpr):
 i=tl.program_id(0)*B+tl.arange(0,B)
 part=tl.program_id(1)
 oc=i//(CI*7);ic=(i//7)%CI;j=i%7;L=20+6*D
 acc=tl.full((B,),0,tl.float32)
 for group in range((2000*L+32*SPLIT-1)//(32*SPLIT)*8):
  cb=acc.to(tl.int32,bitcast=True);em=tl.where(acc!=0,((cb>>23)&255)-127,-1000)
  pos0=(group//8*SPLIT+part)*32+(group%8)*4+0;n0=pos0//L;t0=pos0%L;s0=t0+j*D-6*D
  a0=tl.load(Y+(n0*32+oc)*20+t0,(i<32*CI*7)&(n0<2000)&(t0<20),0)
  b0=tl.load(X+(n0*CI+ic)*20+s0,(i<32*CI*7)&(n0<2000)&(s0>=0)&(s0<20),0)
  ab0=(a0.to(tl.int32,bitcast=True)+4096)&-8192;bb0=(b0.to(tl.int32,bitcast=True)+4096)&-8192
  a0=ab0.to(tl.float32,bitcast=True);b0=bb0.to(tl.float32,bitcast=True);p0=a0*b0
  pe0=((ab0>>23)&255)+((bb0>>23)&255)-254
  em=tl.maximum(em,tl.where((a0!=0)&(b0!=0),pe0,-1000))
  pos1=(group//8*SPLIT+part)*32+(group%8)*4+1;n1=pos1//L;t1=pos1%L;s1=t1+j*D-6*D
  a1=tl.load(Y+(n1*32+oc)*20+t1,(i<32*CI*7)&(n1<2000)&(t1<20),0)
  b1=tl.load(X+(n1*CI+ic)*20+s1,(i<32*CI*7)&(n1<2000)&(s1>=0)&(s1<20),0)
  ab1=(a1.to(tl.int32,bitcast=True)+4096)&-8192;bb1=(b1.to(tl.int32,bitcast=True)+4096)&-8192
  a1=ab1.to(tl.float32,bitcast=True);b1=bb1.to(tl.float32,bitcast=True);p1=a1*b1
  pe1=((ab1>>23)&255)+((bb1>>23)&255)-254
  em=tl.maximum(em,tl.where((a1!=0)&(b1!=0),pe1,-1000))
  pos2=(group//8*SPLIT+part)*32+(group%8)*4+2;n2=pos2//L;t2=pos2%L;s2=t2+j*D-6*D
  a2=tl.load(Y+(n2*32+oc)*20+t2,(i<32*CI*7)&(n2<2000)&(t2<20),0)
  b2=tl.load(X+(n2*CI+ic)*20+s2,(i<32*CI*7)&(n2<2000)&(s2>=0)&(s2<20),0)
  ab2=(a2.to(tl.int32,bitcast=True)+4096)&-8192;bb2=(b2.to(tl.int32,bitcast=True)+4096)&-8192
  a2=ab2.to(tl.float32,bitcast=True);b2=bb2.to(tl.float32,bitcast=True);p2=a2*b2
  pe2=((ab2>>23)&255)+((bb2>>23)&255)-254
  em=tl.maximum(em,tl.where((a2!=0)&(b2!=0),pe2,-1000))
  pos3=(group//8*SPLIT+part)*32+(group%8)*4+3;n3=pos3//L;t3=pos3%L;s3=t3+j*D-6*D
  a3=tl.load(Y+(n3*32+oc)*20+t3,(i<32*CI*7)&(n3<2000)&(t3<20),0)
  b3=tl.load(X+(n3*CI+ic)*20+s3,(i<32*CI*7)&(n3<2000)&(s3>=0)&(s3<20),0)
  ab3=(a3.to(tl.int32,bitcast=True)+4096)&-8192;bb3=(b3.to(tl.int32,bitcast=True)+4096)&-8192
  a3=ab3.to(tl.float32,bitcast=True);b3=bb3.to(tl.float32,bitcast=True);p3=a3*b3
  pe3=((ab3>>23)&255)+((bb3>>23)&255)-254
  em=tl.maximum(em,tl.where((a3!=0)&(b3!=0),pe3,-1000))
  em=tl.maximum(em,-100);unit=((em+103)<<23).to(tl.float32,bitcast=True)
  total=(acc/unit).to(tl.int32)+(p0/unit).to(tl.int32)+(p1/unit).to(tl.int32)+(p2/unit).to(tl.int32)+(p3/unit).to(tl.int32)
  f=total.to(tl.float32);back=f.to(tl.int32);over=(tl.abs(back)>tl.abs(total)).to(tl.int32)
  acc=(f.to(tl.int32,bitcast=True)-over).to(tl.float32,bitcast=True)*unit
 tl.store(O+part*(32*CI*7)+i,acc,i<32*CI*7)
