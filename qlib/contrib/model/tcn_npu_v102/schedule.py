

def address_schedule(d, times):
    split = 1 if d == 1 else 28
    length = 20 + 6*d
    tiles = (2000*length+32*split-1)//(32*split)
    offsets, entries = [0], []
    for tap in range(7):
        for part in range(split):
            group = ((np.arange(tiles,dtype=np.int32)[:,None]*split+part)*32
                     + np.arange(0,32,4,dtype=np.int32)).reshape(-1)
            k = group[:,None]+np.arange(4,dtype=np.int32)
            n,t = k//length,k%length
            delay=(6-tap)*d
            active=(n<2000)&(t>=delay)&np.isin(t,times)
            group_live=active.any(axis=1)
            g=np.where(active,n*20+t,40000)[group_live]
            x=np.where(active,n*20+t-delay,40000)[group_live]
            entries.append((g|(x<<16)).astype(np.int32))
            offsets.append(offsets[-1]+int(group_live.sum()))
    return (torch.from_numpy(np.asarray(offsets,dtype=np.int32)).npu(),
            torch.from_numpy(np.concatenate(entries)).npu())
