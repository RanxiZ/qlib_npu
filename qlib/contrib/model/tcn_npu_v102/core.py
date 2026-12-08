import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from .triton import fprop as cfmod, dropout as dfmod, wgrad as tfkm, fused as mod

def sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()

def numeric_hash(v):
    a=np.asarray(v,dtype=np.float64)
    return {k:hashlib.sha256(x.tobytes()).hexdigest() for k,x in
            (("raw",a),("round6",np.round(a,6)),("round8",np.round(a,8)))}

def fma(a,b,c):
    ah=(a.contiguous().view(torch.int32)&-4096).view(torch.float32);al=a-ah
    bh=(b.contiguous().view(torch.int32)&-4096).view(torch.float32);bl=b-bh
    p=a*b;e=((ah*bh-p)+ah*bl+al*bh)+al*bl;s=p+c;bb=s-p
    err=(p-(s-bb))+(c-bb);t=e+err;z=t-e;lo=(e-(t-z))+(err-z)
    bits=t.contiguous().view(torch.int32)
    direction=torch.where((t>0)==(lo>0),torch.ones_like(bits),-torch.ones_like(bits))
    return s+torch.where(((bits&1)==0)&(lo!=0),(bits+direction).view(torch.float32),t)

def tree256(a):
    a=a.reshape(32,-1);a=F.pad(a,(0,256-a.shape[1]))
    for width in (128,64,32,16,8,4,2,1):a=a[:,:width]+a[:,width:2*width]
    return a[:,0].reshape(32,1,1)

def weight(m):
    if not hasattr(m,"weight_v"):return m.weight
    return (m.weight_g*m.weight_v)*(1/torch.sqrt(tree256(m.weight_v*m.weight_v)))

def conv(x,m):
    w=weight(m);n=x.shape[0];ci=w.shape[1];k=w.shape[2];d=m.dilation[0]
    out=torch.empty((n,32,20),device=x.device)
    cfmod.fprop[((n*640+127)//128,)](x.contiguous(),w.contiguous(),m.bias,out,n,ci,k,d,128,enable_fp_fusion=False)
    return out

def conv_dx(dy,m):
    w=weight(m);n=dy.shape[0];ci=w.shape[1];k=w.shape[2];d=m.dilation[0]
    out=torch.empty((n,ci,20),device=dy.device)
    cfmod.dgrad[((n*ci*20+127)//128,)](dy.contiguous(),w.contiguous(),out,n,ci,k,d,128,enable_fp_fusion=False)
    return out

def conv_dw(inp,dy,d):
    ci=inp.shape[1];split=1 if d==1 else 28
    partial=torch.empty((split,32,ci,7),device=inp.device)
    tfkm.wgrad[((32*ci*7+63)//64,split)](inp.contiguous(),dy.contiguous(),partial,ci,d,split,64,enable_fp_fusion=False)
    out=torch.zeros((32,ci,7),device=inp.device)
    for part in range(split):out=out+partial[part]
    return out

def q(t):
    return ((t.contiguous().view(torch.int32)+4096)&-8192).view(torch.float32)

def exponent(t):
    bits=t.contiguous().view(torch.int32)
    return torch.where(t!=0,((bits>>23)&255)-127,torch.full_like(bits,-1000))

def mma4(aa,bb,acc):
    em=exponent(acc)
    for a,b in zip(aa,bb):
        em=torch.maximum(em,torch.where((a!=0)&(b!=0),exponent(a)+exponent(b),torch.full_like(em,-1000)))
    unit=((em.clamp(min=-100)+103)<<23).contiguous().view(torch.float32)
    total=(acc/unit).to(torch.int32)
    for a,b in zip(aa,bb):total=total+((a*b)/unit).to(torch.int32)
    f=total.to(torch.float32);back=f.to(torch.int32)
    return (f.contiguous().view(torch.int32)-(back.abs()>total.abs()).to(torch.int32)).view(torch.float32)*unit

def dw_one(inp,dy):
    a=q(dy);b=q(inp.transpose(1,2));partial=torch.zeros((2000,32,20),device=inp.device)
    for start in range(0,20,4):
        partial=mma4([a[:,:,j,None] for j in range(start,start+4)],
                     [b[:,None,j,:] for j in range(start,start+4)],partial)
    out=torch.zeros((32,20),device=inp.device)
    for n in range(2000):out=out+partial[n]
    return out[:,:,None]

def conv_db(dy,p):
    a=F.pad(dy,(0,p)).permute(1,0,2).reshape(32,-1);C=14 if p>=48 else 1;stride=512*C
    ids=torch.arange(C,device=dy.device)[:,None]*512+torch.arange(512,device=dy.device)[None,:]
    acc=[torch.zeros((32,C,512),device=dy.device) for _ in range(4)]
    for lo in range(0,a.shape[1],4*stride):
        for j in range(4):
            ix=ids+lo+j*stride;valid=ix<a.shape[1]
            chunk=a[:,ix.clamp(max=a.shape[1]-1).long()]
            acc[j]=acc[j]+torch.where(valid[None,:,:],chunk,torch.zeros_like(chunk))
    z=(((acc[0]+acc[1])+acc[2])+acc[3]).reshape(32,C,16,32)
    for w in (16,8,4,2,1):z=z[:,:,:,:w]+z[:,:,:,w:2*w]
    z=z[:,:,:,0]
    for w in (8,4,2,1):z=z[:,:,:w]+z[:,:,w:2*w]
    z=z[:,:,0]
    if C==1:return z[:,0]
    z=F.pad(z,(0,32-C))
    for w in (16,8,4,2,1):z=z[:,:w]+z[:,w:2*w]
    return z[:,0]

def drop(x):
    global offset
    x=x.contiguous();N=x.numel();T=min((N+255)//256,864)*256
    out=torch.empty_like(x);mask=torch.empty_like(x,dtype=torch.bool)
    dfmod.dropout[((N+1023)//1024,)](x,out,mask,N,T,offset,256,seed_key & 0xffffffff,(seed_key >> 32) & 0xffffffff,enable_fp_fusion=False)
    offset+=((N+T*4-1)//(T*4))*4
    return out,mask

def linear(h):
    a=torch.zeros((8,h.shape[0]),device=h.device)
    for k in range(4):a=fma(h[:,k::4].T.contiguous(),model.linear.weight.reshape(8,4)[:,k,None],a)
    for w in (4,2,1):a=a[:w]+a[w:2*w]
    return a[0]+model.linear.bias[0]

def loss_fn(pred,label):
    delta=pred[~torch.isnan(label)]-label[~torch.isnan(label)]
    terms=delta*delta
    if terms.numel()!=2000:raise RuntimeError("Unexpected masked loss length")
    v=F.pad(terms,(0,48)).reshape(2,256,4);v=v[0]+v[1]
    a=((v[:,0]+v[:,1])+v[:,2])+v[:,3]
    for w in (128,64,32,16,8,4,2,1):a=a[:w]+a[w:2*w]
    return a[0]*(1.0/2000)

def predict_eval(features):
    for block in model.tcn.network:
        residual=features if block.downsample is None else conv(features,block.downsample)
        features=torch.relu(torch.relu(conv(torch.relu(conv(features,block.conv1)),block.conv2))+residual)
    return linear(features[:,:,-1])

def report(*args):pass

def quiet_print(*args,**kwargs):pass

def one_step(features,labels):
    global x,label,states,h,pred,dp,up,dx42,dw42,db42,real_grads,training_step
    training_step+=1;x=features;label=labels;real_grads={}
    with torch.no_grad():
        states=[]
        for block in model.tcn.network:
            inp=x;c1=conv(x,block.conv1);a1,m1=drop(torch.relu(c1))
            c2=conv(a1,block.conv2);a2,m2=drop(torch.relu(c2))
            residual=x if block.downsample is None else conv(x,block.downsample)
            x=torch.relu(a2+residual);states.append((inp,c1,a1,m1,c2,m2,x))
        h=x[:,:,-1];pred=linear(h)
    pred=pred.detach().requires_grad_();loss=loss_fn(pred,label);dp=torch.autograd.grad(loss,pred)[0]
    with torch.no_grad():
        up=torch.zeros_like(x);up[:,:,-1]=dp[:,None]*model.linear.weight
        common=torch.where(x>0,up,torch.zeros_like(up))
        dc2=torch.where(c2>0,common*m2*2,torch.zeros_like(common))
        dx42=conv_dx(dc2,model.tcn.network[4].conv2)
        dw42=conv_dw(states[4][2],dc2,16);db42=conv_db(dc2,96)
    exec(BACK_CORE,globals())
    with torch.no_grad():
        zz=torch.arange(8,device=x.device)[:,None];ll=torch.arange(32,device=x.device)[None,:]
        acc=torch.zeros((8,32,32),device=x.device)
        for kk in range(8):
            local=ll*4+(kk//4)*128+kk%4;ix=zz*250+local
            valid=local<250;safe=ix.clamp(max=1999).long()
            aa=torch.where(valid[:,:,None],h[safe],torch.zeros_like(acc))
            bb=torch.where(valid,dp[safe],torch.zeros((8,32),device=x.device))[:,:,None]
            acc=fma(aa,bb,acc)
        for w in (16,8,4,2,1):acc=acc[:,:w]+acc[:,w:2*w]
        ldw=torch.zeros(32,device=x.device)
        for kk in range(8):ldw=ldw+acc[kk,0]
        ldb=F.pad(dp,(0,48)).reshape(2,256,4);ldb=ldb[0]+ldb[1]
        ldb=((ldb[:,0]+ldb[:,1])+ldb[:,2])+ldb[:,3]
        for w in (128,64,32,16,8,4,2,1):ldb=ldb[:w]+ldb[w:2*w]
        real_grads["linear.weight"]=ldw.reshape(1,32);real_grads["linear.bias"]=ldb
        old={n:p.clone() for n,p in model.named_parameters()}
        for n,p in model.named_parameters():p.grad=real_grads[n].reshape_as(p).clamp(-3,3)
        optimizer.step()
        for n,p in model.named_parameters():
            st=optimizer.state[p]
            den=torch.sqrt(st["exp_avg_sq"])/torch.tensor((1-.999**training_step)**.5,device=x.device)+1e-8
            p.copy_(torch.addcdiv(old[n],st["exp_avg"],den,value=-1e-4/(1-.9**training_step)))

def digest(kind="parameter"):
    h=hashlib.sha256()
    for n,p in sorted(model.named_parameters()):
        t=p if kind=="parameter" else optimizer.state[p][kind]
        h.update(n.encode()+b"\0");h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()

BACK_CORE="param_refs={\"tcn.network.0.conv1.bias\":\"25f960ecd32a5c72215d0de39df033cf980806db41ac21a6cb04919fc41e49ba\",\"tcn.network.0.conv1.weight_g\":\"fe3d4c0672e8b9d65dabec994f6b527b28c0b6558e20ebf52866d925d5e641fd\",\"tcn.network.0.conv1.weight_v\":\"b5343b0922fac1c38046c874e3333b4864c5adeacb0d69a1b635f6e4b865cfeb\",\"tcn.network.0.conv2.bias\":\"8e8f33268e08ac71d121d047a7527c646f10cea1026020062500e4e68c1b7e90\",\"tcn.network.0.conv2.weight_g\":\"de710911862810a70278ee3202b184f78013559c4aff49fda44567af7eeaa773\",\"tcn.network.0.conv2.weight_v\":\"6632f3471a839248b1cc8a0393f868b0a4fde8663aac5488326c82b920e6e16e\",\"tcn.network.0.downsample.weight\":\"d0aeca4425254e390c936d404fbc977823575a949ff82e6fbb4321a75b829120\",\"tcn.network.0.downsample.bias\":\"ba720143aca30ed49c192d7453c30dc992b6909600f355c9939bfe6672644fe4\",\"tcn.network.1.conv1.bias\":\"75a5dddaa5c61a53d0f1ea6715ea7d7d022da233ee456a26530d697912ccdc18\",\"tcn.network.1.conv1.weight_g\":\"c8f1cb531b0bcf2ec094e0a1d37ac51103ce506551e017561cc2d149d7fd7a21\",\"tcn.network.1.conv1.weight_v\":\"dad4b7a6e3f278cba0075a4ba347fe92558dd7cc80b82430f65aa0f58b26f64e\",\"tcn.network.1.conv2.bias\":\"1af0c47378970494e27a628d717bd508260224911c0d6b06922725e046a4662f\",\"tcn.network.1.conv2.weight_g\":\"1e87d79b4c217b9af4d80fbb71d70e381ead9d4911e52a780726efc2502f02e5\",\"tcn.network.1.conv2.weight_v\":\"10c6eeecdb7dc2b16fd25eb64791eb3bbfe7acefcd83ca5dd5fdeb16e515ec61\",\"tcn.network.2.conv1.bias\":\"5066e8ad7b82688358c64ca9d1409f4ef17c97d1f6874ba373ded0907bb72270\",\"tcn.network.2.conv1.weight_g\":\"b74cdb36d2cbb7ebd7f2bdd3670fecfc9b9e3c1791fe0178ec6931573ebb5542\",\"tcn.network.2.conv1.weight_v\":\"8349c805f11973537ffab7540c6b2b6abec7309c711bd3cbcde796c4aa43a02f\",\"tcn.network.2.conv2.bias\":\"c7d84121dc8ffb4a52e52b5201cb24fde45e91a63832698b04cd997afdfe96e2\",\"tcn.network.2.conv2.weight_g\":\"edbd610d99f73f079b3ef1d6e4c977d67ea0e61f8d9be4b10c265902d8aa9478\",\"tcn.network.2.conv2.weight_v\":\"7467d3a3f81dcf4a39d8b0514fe17f145a8c076b11a63f566d81fc7347b83324\",\"tcn.network.3.conv1.bias\":\"2277e7b99e53a3a68016708e79a460393a8e1018762c5048ea938bed958555a5\",\"tcn.network.3.conv1.weight_g\":\"b870fe9dda73430601617a3f4003cdf3b0caf7c9815916e77b26af523e5eac35\",\"tcn.network.3.conv1.weight_v\":\"e7f49ef8c686cdbddf91b96641ab5f791a6bb007938a52962d79801db8585642\",\"tcn.network.3.conv2.bias\":\"3f3708f036bec77a2772ebdb688a28f428597e4eb3534c959735e1e5788ce8e8\",\"tcn.network.3.conv2.weight_g\":\"ac78bb502b3fa8d34dcc57df37eae492282188a4bc3d48c214659d033cf390fc\",\"tcn.network.3.conv2.weight_v\":\"f37cb6cc34590ad63bb8c377a478cd93c280f18d3ca122fcc0c8d210f182497a\",\"tcn.network.4.conv1.bias\":\"0f6c3973f6c46e4c1ad09951c2a970ce5d17cfcb7cb16c02ac7f0c7a2287323a\",\"tcn.network.4.conv1.weight_g\":\"3b4352c701678f68a94f48a9411abe84153de4d30e76a4b7c7b23a8f631fceec\",\"tcn.network.4.conv1.weight_v\":\"41e818b1cffebdf3ae77507ee940401d50bd8d66d48cb84ce1aa9950c584fce5\",\"tcn.network.4.conv2.bias\":\"63cd1e666d99c745a1ac039eb428943598333d2c93a3e75e4faefc865851d306\",\"tcn.network.4.conv2.weight_g\":\"38ad86e814129e811c15669dcd3c3d8c19e282a3bf1cc26db808c86587c76007\",\"tcn.network.4.conv2.weight_v\":\"c6dcda7bfecc2fe82a4657bc00bd915b86704e8b87f5b02b12fc175936d122c6\"}\n\ndef norm_backward(m,dw):\n v=m.weight_v;g=m.weight_g;rn=1/torch.sqrt(tree256(v*v));dot=tree256(dw*v);rn3=(rn*rn)*rn\n return dot*rn,g*fma(rn,dw,-((rn3*v)*dot))\nwith torch.no_grad():\n for k in (4,3,2,1,0):\n  block=model.tcn.network[k];inp,c1,a1,m1,c2,m2,out=states[k];common=torch.where(out>0,up,torch.zeros_like(up))\n  g2=torch.where(c2>0,common*m2*2,torch.zeros_like(common))\n  if k==4:dx2=dx42;dw2=dw42;db2=db42\n  else:dx2=conv_dx(g2,block.conv2);dw2=conv_dw(a1,g2,block.conv2.dilation[0]);db2=conv_db(g2,block.conv2.padding[0])\n  dg2,dv2=norm_backward(block.conv2,dw2)\n  for suffix,t in ((\"bias\",db2),(\"weight_g\",dg2),(\"weight_v\",dv2)):\n   name=\"tcn.network.\"+str(k)+\".conv2.\"+suffix;real_grads[name]=t;report(name,t,param_refs[name])\n  g1=torch.where(c1>0,dx2*m1*2,torch.zeros_like(dx2));dw1=conv_dw(inp,g1,block.conv1.dilation[0]);db1=conv_db(g1,block.conv1.padding[0]);dg1,dv1=norm_backward(block.conv1,dw1)\n  for suffix,t in ((\"bias\",db1),(\"weight_g\",dg1),(\"weight_v\",dv1)):\n   name=\"tcn.network.\"+str(k)+\".conv1.\"+suffix;real_grads[name]=t;report(name,t,param_refs[name])\n  if k>0:up=conv_dx(g1,block.conv1)+common\n  else:\n   db0=conv_db(common,0);report(\"downsample.bias\",db0,param_refs[\"tcn.network.0.downsample.bias\"]);real_grads[\"tcn.network.0.downsample.bias\"]=db0\n   dw0=dw_one(inp,common);real_grads[\"tcn.network.0.downsample.weight\"]=dw0;report(\"downsample.weight_native\",dw0,param_refs[\"tcn.network.0.downsample.weight\"])\n  quiet_print(\"BACKWARD_BLOCK_DONE\",k,flush=True)\n"

def fused(inp,dy):
 partial=torch.empty((2000,32,20),device=inp.device)
 mod.partial[((2000*640+127)//128,)](inp,dy,partial,128,enable_fp_fusion=False)
 out=torch.empty((32,20),device=inp.device)
 mod.ordered[(10,)](partial,out,64,enable_fp_fusion=False)
 return out[:,:,None]
