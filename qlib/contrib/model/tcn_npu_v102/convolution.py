

def stream():
    return torch.npu.current_stream().npu_stream

def conv(x, w, bias, d, backward=False, coords=None, already_packed=False, measure=None):
    ci = w.shape[1] if not already_packed or not backward else w.shape[0]
    n = x.shape[0]
    out_channels = ci if backward else 32
    nt = 20 if coords is None else coords.numel()
    ptr_pos = None if coords is None else coords.data_ptr()
    before = time.perf_counter_ns()
    if not already_packed:
        x = q(x.transpose(1, 2))
        w = q(w.permute(1, 2, 0) if backward else w.permute(0, 2, 1))
    if measure is not None:
        sync()
        measure.append((time.perf_counter_ns() - before) / 1e6)
    create = torch.empty if nt == 20 else torch.zeros
    out = create((n, out_channels, 20), device=x.device, dtype=torch.float32)
    rc = launch(x.data_ptr(), w.data_ptr(), None if backward else bias.data_ptr(),
                out.data_ptr(), ptr_pos, n, nt, ci if not already_packed or backward else w.shape[-1],
                d, int(backward), 48, stream())
    assert rc == 0
    return out

def fw(x, module, coords=None):
    if module.kernel_size[0] == 1:
        return old_fw(x, module)
    return conv(x, scope["weight"](module), module.bias, module.dilation[0], coords=coords)

def dx(g, module, coords=None):
    if module.kernel_size[0] == 1:
        return old_dx(g, module)
    return conv(g, scope["weight"](module), None, module.dilation[0], backward=True, coords=coords)

def sparse_positions():
    """Back-propagate original time coordinates through both K7 taps and residuals."""
    def inputs(m, targets):
        return {t-(6-j)*m.dilation[0] for t in targets for j in range(7)
                if t >= (6-j)*m.dilation[0]}

    fwd, bwd, rows = {}, {}, []
    needed = {19}
    for block in reversed(model.tcn.network):
        middle = inputs(block.conv2, needed)
        upstream = inputs(block.conv1, middle) | needed
        rows.append([sorted(upstream), sorted(middle), sorted(needed)])
        for mapping, module, positions in ((fwd, block.conv1, middle), (fwd, block.conv2, needed),
                                           (bwd, block.conv1, upstream), (bwd, block.conv2, middle)):
            if len(positions) < 20:
                mapping[module] = torch.tensor(sorted(positions), dtype=torch.int32, device="npu:0")
        needed = upstream
    emit("SPARSE_GRAPH", rows=list(reversed(rows)), applied="K7 fprop+dX; dense Philox/dW/db preserved")
    return fwd, bwd
