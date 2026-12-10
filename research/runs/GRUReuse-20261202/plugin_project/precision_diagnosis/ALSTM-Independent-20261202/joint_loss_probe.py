"""Proposed same-forward true-Loss diagnostic. NOT executed on device or raw data.
No random/unit upstream, no optimizer step, no replacement backward or kernel.
The caller must supply approved actual operands and provenance before execution.
"""
def collect(net, loss_fn, features, labels, sample_weights, *, provenance):
    import torch
    required=('run_id','checkpoint_identity','batch_identity','head_identity','mode')
    if not all(provenance.get(k) for k in required):
        raise ValueError('Actual provenance required; no fabricated/synthetic fallback')
    taps={}
    handles=[net.att_net.register_forward_pre_hook(lambda m,a:taps.update(H=a[0])),
             net.att_net.register_forward_hook(lambda m,a,y:taps.update(alpha=y)),
             net.fc_out.register_forward_pre_hook(lambda m,a:taps.update(Z=a[0]))]
    try:prediction=net(features)
    finally:
        for h in handles:h.remove()
    loss=loss_fn(prediction,labels,sample_weights)
    H,Z=taps['H'],taps['Z']
    assert H.shape[-2:]==(20,64) and Z.shape[-1]==128
    # All seeds derive from this actual Loss and this same saved forward graph.
    dz,=torch.autograd.grad(loss,Z,retain_graph=True)
    total,=torch.autograd.grad(loss,H,retain_graph=True)
    last_seed=torch.cat((dz[:,:64],torch.zeros_like(dz[:,64:])),1)
    attention_seed=torch.cat((torch.zeros_like(dz[:,:64]),dz[:,64:]),1)
    last,=torch.autograd.grad(Z,H,last_seed,retain_graph=True)
    attention,=torch.autograd.grad(Z,H,attention_seed,retain_graph=True)
    # These are selective true-Loss VJPs through the actual cat graph. Zeroed
    # sibling branches are still traversed; do not equate this scheduling with
    # the native unpartitioned accumulation order.
    named=[(n,p) for n,p in net.named_parameters()
           if n.startswith(('net.fc_in.','rnn.'))]
    head_named=[(n,p) for n,p in net.named_parameters()
                if n.startswith(('att_net.','fc_out.'))]
    if len(named)!=10 or len(head_named)!=5:
        raise ValueError('Expected actual ALSTM 10 upstream + 5 head parameters')
    # Pruned head-only VJP stops at these leaves; no linked GRU parameter VJP.
    head_grads=torch.autograd.grad(loss,[p for _,p in head_named],retain_graph=True)
    # Traverse upstream parameter VJP only once: current linked Role guards
    # intentionally reject repeated parameter backward on one forward graph.
    through_H=torch.autograd.grad(H,[p for _,p in named],total,retain_graph=True)
    return dict(provenance=provenance,prediction=prediction.detach(),loss=loss.detach(),
                H=H.detach(),Z=Z.detach(),dZ=dz.detach(),U_attention=attention.detach(),
                U_last=last.detach(),U_total=total.detach(),
                branch_sum_residual=(attention+last-total).detach(),
                direct_loss_parameter_pair="UNKNOWN: collect on separately qualified equivalent run; no repeated Role backward",
                head_loss_grad={n:v.detach() for (n,_),v in zip(head_named,head_grads)},
                total_U_grad={n:v.detach() for (n,_),v in zip(named,through_H)},
                scope='Selective true-Loss VJP, not actual scheduling proof; observer/readback assessed separately')
