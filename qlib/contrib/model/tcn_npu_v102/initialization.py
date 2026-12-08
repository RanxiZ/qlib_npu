import torch
import numpy as np

def initialize(model):
 for c in model.modules():
  if not hasattr(c,'weight_v'):continue
  v=c.weight_v.detach().cpu().numpy().reshape(32,-1);a=np.zeros((32,8),np.float32);end=v.shape[1]//8*8
  for j in range(0,end,8):
   t=v[:,j:j+8].astype(np.float64);a=(t*t+a.astype(np.float64)).astype(np.float32)
  z=a[:,0].copy()
  for j in range(1,8):z=(z+a[:,j]).astype(np.float32)
  for j in range(end,v.shape[1]):z=(z+v[:,j]*v[:,j]).astype(np.float32)
  with torch.no_grad():c.weight_g.copy_(torch.from_numpy(np.sqrt(z).reshape(32,1,1)).to(c.weight_g.device))
