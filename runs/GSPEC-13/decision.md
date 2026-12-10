情况 D：减法输出与独立FP32减法128/128逐值相同；关闭自动fp fusion后显式tl.fma仍偏离保存操作数的libm.fmaf，最大差1.4901161193847656e-8。TTIR和TTAdapter均保留math.fma，未在这两级发现拆分。当前无低成本已证实纠正。结束严格FMA编译调查。

原缓存 /root/.triton/cache/0zKN9Vl5GcB0Yy5YXyg3-A0UJrL2EbrFANL0wDxlXx8/gates.ttir 行91/92为subf和math.fma；ttadapter行112/113相同。隔离缓存 /workspace/gru_alignment/gspec13_wb6rrC/cache 保留复验IR、npubin；ttadapter行114保留math.fma。enable_fp_fusion=False为唯一控制，未枚举选项。关联原型额外保存delta可能改变融合，故结论限受测关联边界；真实输出仍未匹配。最终设备指令及精度模式未知。

已回传8对实际/参考位模式，存在1至4位整数编码差异。脚本遗漏不同数/RMS与完整操作数指纹输出，字段UNKNOWN；不为补齐统计追加相同设备运行。当前公开原型可作为最小复现，后端需解释math.fma在FP32下的舍入及最终lowering；不重构编译器。

关联门控仍有减少调度的工程潜力，但exp构造激活、保存状态及有效反向尚未原生核验，GSPEC11R又无完整序列稳定收益，暂不扩展层或业务。无新精度修复，无完整候选。
