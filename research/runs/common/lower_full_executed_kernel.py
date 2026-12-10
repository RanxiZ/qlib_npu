# Transcribed from the A100 full-test command. The A100 shell file was not returned.
def layer(i):
    r=net.rnn;m=torch.nn.GRU(r.input_size if i==0 else r.hidden_size,r.hidden_size,batch_first=True).cuda()
    m.load_state_dict({k:getattr(r,k.replace("_l0","_l"+str(i))) for k in m.state_dict()});return m.eval()
lo,hi=layer(0).double(),layer(1);chunks=[];torch.cuda.synchronize();start=time.monotonic()
for j in range(0,len(idx),800):
    x=torch.from_numpy(np.ascontiguousarray(view[np.arange(j,min(j+800,len(idx)))][:,:,:-1],dtype=np.float32)).cuda()
    h=hi(lo(net.net(x).double())[0].float())[0];att=(h*net.att_net(h)).sum(1)
    chunks.append(net.fc_out(torch.cat([h[:,-1],att],1)).flatten().cpu().numpy())
