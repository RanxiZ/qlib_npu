"""CANNBot numerical role diagnostic-only observer. No optimizer/update/branch VJP.
NOT DEVICE VALIDATED. Caller must bind actual frozen model/loss/data/context.
Reference/hook retention changes lifetime; not proof of unobserved async behavior.
"""
def collect_normal(net, loss_fn, features, labels, weights, *, identity):
    required=("run_id","model_source_sha256","checkpoint_tensor_manifest","input_manifest","loss_source_sha256","runtime_manifest","mode")
    if not all(identity.get(k) for k in required):raise ValueError("unqualified actual caller identity")
    if any(p.grad is not None for p in net.parameters()):raise ValueError("fresh graph requires empty parameter grads")
    params=dict(net.named_parameters())
    if len(params)!=15:raise ValueError("expected 15 effective parameter groups")
    taps={}; handles=[]; grad_handles=[]
    def capture_h(module,args):
        h=args[0]
        if tuple(h.shape[-2:])!=(20,64):raise ValueError("actual sequence shape mismatch")
        taps["H"]=h
        def total_hook(g):taps["U_total_observed"]=g.detach().clone()
        grad_handles.append(h.register_hook(total_hook))
    def capture_z(module,args):
        z=args[0]
        if z.shape[-1]!=128:raise ValueError("expected last64 then context64")
        taps["Z"]=z
        def dz_hook(g):taps["dZ_observed"]=g.detach().clone()
        grad_handles.append(z.register_hook(dz_hook))
    try:
        handles.extend([net.att_net.register_forward_pre_hook(capture_h),net.fc_out.register_forward_pre_hook(capture_z)])
        prediction=net(features)
        loss=loss_fn(prediction,labels,weights)
        loss.backward() # Exactly the actual full Loss backward, once; no optimizer.
        grads={n:p.grad.detach().clone() for n,p in params.items() if p.grad is not None}
        if len(grads)!=15:raise ValueError("missing effective parameter gradient")
        if "U_total_observed" not in taps or "dZ_observed" not in taps:raise ValueError("missing normal backward hook")
        return {"identity":identity,"prediction":prediction.detach(),"loss":loss.detach(),"H":taps["H"].detach(),"Z":taps["Z"].detach(),"U_total":taps["U_total_observed"],"dZ":taps["dZ_observed"],"parameter_grads":grads,"U_attention":"UNKNOWN: requires separately scoped branch observer design","U_last":"UNKNOWN: requires separately scoped branch observer design","clip_Adam":"NOT EXECUTED","path":"normal Loss backward with observing hooks; not unobserved scheduling"}
    finally:
        for h in handles+grad_handles:h.remove()
