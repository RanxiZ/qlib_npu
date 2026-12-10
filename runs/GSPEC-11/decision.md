CUDA fused cell 同操作数输出与 fmaf(z, FP32(h−n), n) 全51200项相等；普通B与addcmul均有10876项不同。历史B未覆盖该融合写回。原脚本过早停止，完整序列方向尚未取得。不得据此关闭FMA路线。
原生cuDNN内部未知。addcmul未实现本次所需实际融合乘加。下一步须先辨识可执行FMA或仅在有限A100面板用fmaf oracle完成原生方向。禁止把FP64近似当作严格FMA。
