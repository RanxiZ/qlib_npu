"""Single fixed-state native NPU Adam updates with both measured gradients."""
import json
from pathlib import Path
import numpy as np
import torch
import torch_npu

root=Path("/workspace/gru_alignment/p2_order_retry_N5hi2R")
for batch in (0,307,613):
    for step in (0,2456):
        theta,_,saved=torch.load(root/f"before_{step}.pt",map_location="cpu",weights_only=True)["fc_out.weight"]
        grads=np.load(f"head_{batch}_{step}.npz")
        outputs={}
        for key in ("native","candidate"):
            p=torch.nn.Parameter(theta.npu().clone())
            opt=torch.optim.Adam([p],lr=.0002)
            if step:
                assert int(saved["step"])==step
                opt.state[p]={k:(t.clone() if k=="step" else t.npu().clone()) for k,t in saved.items()}
            p.grad=torch.tensor(grads[key],dtype=torch.float32,device=p.device).clamp(-3,3)
            opt.step()
            m=opt.state[p]["exp_avg"].cpu().double(); v=opt.state[p]["exp_avg_sq"].cpu().double()
            update=.0002*(m/(1-.9**(step+1)))/((v/(1-.999**(step+1))).sqrt()+1e-8)
            outputs[key]=[p.grad.cpu().double(),m,v,update,theta.double()-p.detach().cpu().double()]
        delta=[a-b for a,b in zip(outputs["candidate"],outputs["native"])]
        print(json.dumps(dict(batch=batch,step=step,fields=["g","m","v","bias_corrected_update","actual_writeback_update"],max_abs=[float(z.abs().max()) for z in delta],changed=[int(z.count_nonzero()) for z in delta])),flush=True)
