"""Prepared mathematical Golden only. Not executed here; no cuDNN numerical claim."""
def gru_cell_math(input_gates, hidden_gates, hx, bias_ih, bias_hh):
    import torch
    ir,iz,inn=(input_gates+bias_ih).chunk(3,-1)
    hr,hz,hn=(hidden_gates+bias_hh).chunk(3,-1)
    r=torch.sigmoid(ir+hr);z=torch.sigmoid(iz+hz)
    n=torch.tanh(inn+r*hn)
    return n+z*(hx-n),(r,z,n,hx,hn)


def gru_cell_vjp_from_saved(go,saved):
    """CUDA RNN.cu math derivative; reduction mathematical, not native accumulation tree."""
    import torch
    r,z,n,hx,hn=saved
    gz=go*(hx-n)*(1-z)*z
    ghx=go*z
    gin=go*(1-z)*(1-n*n)
    ghn=gin*r
    gr=gin*hn*(1-r)*r
    di=torch.cat((gr,gz,gin),-1)
    dg=torch.cat((gr,gz,ghn),-1)
    return di,dg,ghx,di.sum(0),dg.sum(0)
