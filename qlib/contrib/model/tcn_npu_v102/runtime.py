"""V102 fit/predict implementation using packaged compatible calculations."""
import copy,ctypes,types,time,builtins
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from qlib.data.dataset.handler import DataHandlerLP
from . import core,convolution,bias,schedule,evaluation
from .initialization import initialize
from .queued_reuse import QueuedReuse
from .ops_loader import library_path

def bind(module,context):
    context.setdefault("__name__", module.__name__)
    context.setdefault("__builtins__", builtins.__dict__)
    for name,value in vars(module).items():
        if isinstance(value,types.FunctionType) and value.__module__==module.__name__:
            context[name]=types.FunctionType(value.__code__,context,name,value.__defaults__,value.__closure__)
    return context

def seed_key(seed):
    if seed is not None:
        if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**32:
            raise ValueError('seed must be None or an integer in [0, 2**32)')
        return seed
    return int(torch.npu.initial_seed())

class Runtime:
    def __init__(self,owner):
        self.owner=owner
        model=owner.TCN_model
        ctx=dict(vars(core));ctx.update(DataLoader=DataLoader,model=model,optimizer=owner.train_optimizer,offset=0,training_step=0,seed_key=seed_key(owner.seed),resource_gate=lambda:None)
        self.scope=bind(core,ctx);ctx['dw_one']=ctx['fused']
        base=dict(time=time,sync=torch.npu.synchronize,torch=torch,np=np,scope=ctx,model=model,q=ctx['q'],old_fw=ctx['conv'],old_dx=ctx['conv_dx'],sha=ctx['sha'],emit=lambda *a,**k:None)
        def load(name,symbol,nptr,nint,restype):
            fn=getattr(ctypes.CDLL(str(library_path(name))),symbol);fn.argtypes=[ctypes.c_void_p]*nptr+[ctypes.c_int]*nint+[ctypes.c_void_p];fn.restype=restype;return fn
        base['launch']=load('libv102_k7_forward_dx.so','launch_v102_k7',5,6,ctypes.c_int)
        bind(convolution,base)
        fw,bw=base['sparse_positions']();base.update(fwd_positions=fw,bwd_positions=bw)
        self.reuse=QueuedReuse(base)
        base['launch_db']=load('libv102_db.so','launch_v102_db',4,2,None);bind(bias,base)
        addr=bind(schedule,dict(torch=torch,np=np))
        schedules=[]
        for block in reversed(model.tcn.network):
            for module in (block.conv2,block.conv1):
                d=module.dilation[0];coords=fw.get(module);times=list(range(20)) if coords is None else coords.cpu().tolist()
                schedules.append((d,module.weight_v.shape[1],addr['address_schedule'](d,times)))
        self.layer=0
        def weight_grad(x,g,d):
            sd,ch,sc=schedules[self.layer];self.layer+=1
            assert sd==d and ch==x.shape[1]
            return self.reuse.weight_grad(x,g,d,sc)
        ctx.update(conv=self.reuse.forward,conv_dx=self.reuse.backward,conv_dw=weight_grad,conv_db=base['db'])
        self.evaluation=bind(evaluation,dict(torch=torch,np=np,scope=ctx,model=model,base=base,q=ctx['q'],F=F,sync=torch.npu.synchronize,sha=ctx['sha'],time=time))

    def fit(self,dataset,evals_result,save_path):
        owner=self.owner;model=owner.TCN_model;ctx=self.scope
        data={}
        for split in ('train','valid'):
            ds=dataset.prepare(split,col_set=['feature','label'],data_key=DataHandlerLP.DK_L);ds.config(fillna_type='ffill+bfill');data[split]=ds
        loaders={k:DataLoader(ds,batch_size=owner.batch_size,shuffle=k=='train',num_workers=owner.n_jobs,drop_last=True) for k,ds in data.items()}
        cache={k:self.evaluation['gather_cache'](ds) for k,ds in data.items()}
        best=-float('inf');stale=0;best_state=None
        owner.v102_trajectory=[]
        evals_result.update(train=[],valid=[])
        for epoch in range(1,owner.n_epochs+1):
            model.train();loader=loaders['train']
            indexed=DataLoader(range(len(loader.dataset)),batch_sampler=loader.batch_sampler,generator=loader.generator,num_workers=0)
            for ids in indexed:
                ids=ids.npu();self.layer=0
                try:
                    with self.reuse.step():ctx['one_step'](cache['train'][0].index_select(0,ids),cache['train'][1].index_select(0,ids))
                finally:self.reuse.end_step()
                assert self.layer==10
            model.eval()
            with torch.no_grad(),self.reuse.fixed_evaluation() as packed:
                vals={k:self.evaluation['optimized'](v,cache[k],packed) for k,v in loaders.items()}
            score=float(vals['valid']['score'])
            if score>best:
                best=score;stale=0;owner.best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
            else:stale+=1
            row=dict(epoch=epoch,train=vals['train']['mean'],valid=vals['valid']['mean'],updates=ctx['training_step'],philox=ctx['offset'],best=owner.best_epoch)
            owner.v102_trajectory.append(row)
            evals_result['train'].append(float(vals['train']['score']));evals_result['valid'].append(float(vals['valid']['score']))
            owner.logger.info('V102 epoch=%d train_mse=%s valid_mse=%s best=%d',epoch,row['train'],row['valid'],owner.best_epoch)
            if stale>=owner.early_stop:break
        if best_state is None:raise RuntimeError('No valid model was selected')
        model.load_state_dict(best_state)
        if save_path is not None:torch.save(model.state_dict(),save_path)
        owner.fitted=True

    def predict(self,dataset,segment):
        sampler=dataset.prepare(segment,col_set='feature',data_key=DataHandlerLP.DK_I);sampler.config(fillna_type='ffill+bfill');index=sampler.get_index();pred=[]
        old=self.scope['conv'];self.owner.TCN_model.eval()
        try:
            with torch.no_grad():
                self.scope['conv']=self.evaluation['packed_forward']()
                for i in range(0,len(index),2000):
                    raw=sampler[np.arange(i,min(i+2000,len(index)),dtype=np.int64)]
                    x=torch.from_numpy(np.ascontiguousarray(raw,dtype=np.float32)).npu();pred.append(self.scope['predict_eval'](x))
        finally:self.scope['conv']=old
        # Frozen tail deliberately resets only an explicitly requested seed before records.
        if self.owner.seed is not None:np.random.seed(self.owner.seed)
        return pd.Series(torch.cat(pred).cpu().numpy(),index=index)
