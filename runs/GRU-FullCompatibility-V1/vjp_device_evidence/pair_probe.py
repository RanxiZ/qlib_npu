"""Bounded A-E backend probe. Observation only; no returned-value clone/fix."""
import hashlib
import torch


def sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def storage(value):
    extent=sum((n-1)*stride for n,stride in zip(value.shape,value.stride()))
    lo=value.storage_offset()*value.element_size()
    hi=lo+(extent+1)*value.element_size()
    return dict(element_size=value.element_size(),storage_nbytes=value.untyped_storage().nbytes(),
                effective_byte_range=[lo,hi],pointer=value.data_ptr(),storage_pointer=value.untyped_storage().data_ptr(),
                offset=value.storage_offset(),shape=list(value.shape),stride=list(value.stride()))


def probe(compute, reference, device, *, read_each=False):
    inputs={};gold={}
    for role,scale in [('input',1.),('recurrent',-2.)]:
        s=torch.zeros(16000,64,device=device);g=torch.zeros(16000,192,device=device)
        s[:8,0]=scale;g[:8,0]=.25;g[:8,1]=.125
        inputs[role]=(s,g);gold[role]=reference(s,g)
    observations=[]
    # First pass retains raw outputs, with no readback or synchronization between calls.
    for order in [('input',),('recurrent',),('input','recurrent'),('recurrent','input')]:
        held={};metadata=[]
        for role in order:
            value=compute(*inputs[role]);held[role]=value
            metadata.append(dict(immediate_sha=sha(value) if read_each else None,role=role,source=storage(inputs[role][0]),
                                 upstream=storage(inputs[role][1]),output=storage(value)))
        # Read only after the complete sequence. Retained first results are checked here.
        checks={role:torch.equal(value,gold[role]) for role,value in held.items()}
        observations.append(dict(order=order,calls=metadata,checks=checks,
                                 sha={role:sha(value) for role,value in held.items()}))
    return observations
