# R1公共组件释放更新（2026-12-02）

专业评价：维持**GRU-R1限定组件**释放资格，并用FIFO147增强真实两步观察证据。不升级R2公共完整数值体系或R3完整业务精度，不把FullCompatibility-V1包装为成熟精度版本。此前RELEASE.md/release_manifest.json保留发布时历史；本更新覆盖其中“第二批尚无同操作数参考”的当前状态，不追溯修改旧裁决。

|可向ALSTM提供的组件/方法|冻结版本及身份|本轮增强证据与边界|
|---|---|---|
|RNA转换核及Host提交修复|l1_dw_rna_reg.asc SHA c246571ade451f1b7b38d734aa9e0941a0acd6a719c44d210ba9ebbbbe59f2f0；库SHA ce8a8861e41a1fb31496b2e285aa11b087ef33cceb7d2a57cc585b2ca6e5d18e|RunOpApiV2、Tensor闭包、recordStream、worker guard；计算主体保留。FIFO139独立20/20及88输出双参考仍有效；不是所有算子/流的通用补丁|
|RNA Python调用层|wrapper.py SHA141fd46ff0f717a6e4008bfc96d41f1016b7c564ceb119953695e2cccbaaba8d|实际载入同库及普通FP32 Matmul；不得换成历史旧库，不代表任意shape支持|
|唯一有效dW边及接线方法|effective_vjp.py SHA14e928a220c575801620619d219f145b73c0fcf19cff0f4ce10d66b8a80a284e；candidate.py SHA0d6f94f1ddc2cb3a260557f25137eb588aa7fd7c842a9eb38830a03b57123c7f|原投影权重detach阻断原dW，保持dX/dH、跨时间步贡献，RNA返回对应唯一参数边；只释放可核方法和限定GRU实现，不直接替代ALSTM模型|
|专业诊断及独立验收输入|model-train-precision-diagnose1.0.0；skills ac7e9c906b5b30a969f54e51f840ad94720864e6|实际官方Primary/Scope/Numeric/Reviewer和显式Codex角色桥；不能宣称原生Claude hooks或msProbe已执行；ALSTM须按自己的case运行|

冻结目标栈：Python3.12.13、Torch2.10.0+cpu、torch-npu2.10.0.post4、CANN9.1.0/Ascend950PR。实际torch-npu源码git_version为5dd8ef3f9b375b5ae4a83538d5785754148c3302。其他版本可用性UNKNOWN，不能仅凭同API名继承资格。

**本轮实际增强**：FIFO147唯一任务25.44734516646713秒、clean0、两次隔离真实Adam更新。在每批真实Loss路径保留实际source/adjoint/returned观察，两路共4组returned/raw与各自同操作数成熟RNA全张量SHA及值一致，误差RMS/MAE/max均0。第二批input原值CPU-double RMS returned=raw=reference=0.0014442088523900453，recurrent为0.0006378010456841177；两批raw/clip/m/v/param各50/50 SHA与FIFO143匹配。此前特定第二批成熟参考缺口已补齐，不应让ALSTM重复该GRU实验。

这些是当前观察合同及跨运行SHA桥的证据。保留引用、审计clone、CPU读回影响生命周期；不等于全部无观察调度正确，不等于CPU数学Golden证明真实生产梯度，更不等于RNA参考与A100/cuDNN实际完整梯度一致。历史全部异常唯一根因仍非唯一验证。

**生产约束**：本pack为连续Float32 S[16000,64]、G[16000,192]→dW[192,64]，GRU来源batch800×20步；有效VJP接线还硬限定L1[800,20,64]、权重[192,64]。该二进制不是任意B/T/stride/layout实现。不同shape需要ALSTM独立规格/成熟组件选择及验证，不能绕断言冒用。语义为转换后G.T@S，输入与循环角色及时间拼接各自对应，不在旧dW上再次相加。

**ALSTM仍须独立验证**：其实际shape/dtype/stride、真实上游伴随及参数映射，原dW阻断与dX/dH/BPTT完整传播、裁剪/Adam/RNG、Attention和联合反向、训练/评估/预测作用域及完整自然业务指标。GRU dW和方法不能替代Attention算子/Golden，不能用GRU首次Loss或本两步结果代ALSTM联合正确性。只读本机交接不授予ALSTM上传、设备或完整qrun权限，不中转A100与HiDeVLab模型/张量。

**不释放的资格**：GRU FullCompatibility-V1 FIFO144全部14项业务误差退化，六位0/14，仍未晋级；R2/R3和完整A100兼容体系均不得释放。NativeAct生产包装294add417…及其精确普通流getter队列契约已实证核查，但不是本轮新增通用Host修复或ALSTM Attention证明。无依据让ALSTM重做RNA/Host主体，也无依据停止其独立Attention及联合反向研发。

专业依据：当前attempt final_report.md、reviewer_receipt.json、golden_frontier_map.md/json；原始FIFO147 receipt/result及两份CPU归档证据保留原位。此更新由官方Primary依据已签Reviewer裁决给出，无新研究、实验、改核、构建或设备。
