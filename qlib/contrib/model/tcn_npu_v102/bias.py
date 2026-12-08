

def db(g, pad):
    ctas = 14 if pad >= 48 else 1
    a, b, result = (torch.empty(shape, device=g.device, dtype=torch.float32)
                    for shape in ((32, ctas, 512), (32, ctas, 16), (32,)))
    g = g.contiguous()
    launch_db(g.data_ptr(), a.data_ptr(), b.data_ptr(), result.data_ptr(),
              g.shape[0], pad, stream())
    return result
