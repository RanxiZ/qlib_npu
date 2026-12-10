# 真实研发状态 — 保存日期2026-12-10

1. 唯一A100 A0 recorder `6a6385578a6b46b69c3ddfed80dcbd58`，seed20261123；历史显示412.240秒，已有精确记录412.236644414952秒，均不新测或重新冻结。自然13轮/零基best2。22原值与逐轮显示/区间见FullCompatibility qrun/result.md及native_seed记录；缺未舍入A0 MSE仍UNKNOWN。
2. MSPEC-07 recorder `d30f002d168c499494bbe4732576049c`，346.140秒，已验证运行底座。恢复入口见RESUME，不用141替代。
3. NativeAct-V2约279.150秒；保留有效门控/隐藏机制及完整业务限制，不视为正式精度达标。
4. 最新完整关联候选FullCompatibility-V1：恢复模型组织+NativeActV2+L1InputRNA前向+L1两路双侧RNA dW；原dX/db/Loss/clip/Adam；非全网逐位匹配。
5. GRU公共组件仅R1限定接收，不能把独立GRU20维L0当ALSTM64维适用性证明，不移植失败整套GRU候选；公共RNA/Matmul/门控/BPTT重复研发暂停。
6. 外部Linear、Tanh及Attention：固定H仅整头敏感性，非NPU业务根因；同P激活、头部各算子及权重形成/预测因果仍有缺口。
7. L1前向RNA及两路dW有受控原生依据；完整cuDNN累加树UNKNOWN，不能由4时间归约用例实现顺/逆生产树；L0不得机械套用。
8. CPU固定U及连续两更新有效15参数/clip/Adam/RNG测试已归档。FIFO140真实设备固定U和两更新通过，两路各自RNA独立参考max0；不再重跑。
9. FIFO141完整自然训练clean0、13轮best2、500.21秒：4/5/6/7/8通过15/10/8/8/8，模型相关六位0/14；不晋升。MSPEC07正式直接截断复算16/11/8/8/8。四信号Full digits5/4/3/4。22项原值、误差、逐轮MSE完整表见research/runs/ALSTM-FullCompatibility-V1/qrun/result.md。更快不能补偿精度未达标。正式原生NPU基准348.34秒、目标383.174、硬限418.008及A100/NPU≥1.3同时保护；研究500.21不能改基准。
10. CANNBot1.0.0实际Intake/Preflight归档/Scope/E01/Reviewer，经已披露Codex角色桥；官方文档commit1733e2b3626abc0da7390fb566aae3d8f0aff606，Skill commit ac7e9c906b5b30a969f54e51f840ad94720864e6，具体SHA以角色及文档回执为准。专业Numerical实际生成capture/observer/launcher，Reviewer发现并修复CPU门禁、整体timeout和P/X配对缺陷。当前成熟RNA/Matmul复用，无新增CANNBot核心核；NativeAct release历史implementation=manual-ascendc如实保留，不改称CANNBot新核。ALSTM正式性能进化未启动，无世界模型/轮次/新性能成果可声明。
11. 孤立RNA整训路线结束；124 tainted/unknownPID保留，数值仅研究证据。140、141不重复。历史Protocol B18/22八位不是正式A0，恢复源码和已有CPU成果保留但不重训。失败及无收益变体保留decision摘要，不携冗余原始张量。
12. 最新FIFO160：clean0/taintedfalse/timedoutfalse，任务23.95045618992299秒/排队1.3838095683604479；新受控原生模型初态、CPU15梯度门禁+一次真实Loss反向、0更新。仅受观察路径，非141回接；P相对本端CPU RMS5.257831261031015e-8，max7.152557373046875e-7，非A100差异；分支U、无观察异步、clip/Adam消费无新增证明。
13. A100180秒原机paste已批准但尚无回执；NPU120秒一次额度已用，不能把剩余时间当重跑权。所有研发因本次保存任务暂停；旧批准不等于恢复后的新设备授权，执行前核最新状态与资源。A100待执行先确认是否已实际执行，避免重复。
14. 外部原始证据：MSPEC07 params.pkl SHA12212cad928c445f488f9ae98c5b247f9e214167d86ee0ba22e9918010b0fea8，原机/workspace/alstm_phase2/MSPEC07_full/mlruns/331364249529155648/d30f002d168c499494bbe4732576049c/artifacts；141 params SHA36617e6c7994c07a1ef7865c22d555f7e8108e0490ba8f5e7b9621fdd835cdd8，原机/workspace/alstm_nativeact_v2.GvoSwm/fullcompat_v1_qrun_20261202/mlruns/711565139557465041/c9197dfcb75e4b2e85d77e5a76ece955/artifacts。文件存在不证明实际生产加载逐值身份；不可经GitHub中转。原A100 tensors留原机，元数据/用途/其他被排除文件SHA见EXTERNAL_EVIDENCE.json及既有receipt。没有新增数值机制根因已确认。

## 2026-12-10标准qrun交付更新

根目录已提供完整Qlib安装包及examples/benchmarks/ALSTM/workflow_config_alstm_Alpha158.yaml。默认qlib.contrib.model.alstm_mspec07.ALSTM，自包含原helper，fit/eval/best/predict保持原MSPEC07全阶段L0输入投影兼容scope，非TrainOnly、非141。冻结参数不变。12项接口检查及官方not-applicable Reviewer通过，尚非真实训练验收。

用户已明确允许公开推送过滤后的交付内容，指定GitHub分支已发布；不是私有仓库，不携权重/数据/内部张量/认证。完整qrun验收因同一已验证SSH别名banner超时/连接关闭（exit255）未启动。训练退出码和recorder为UNKNOWN/未产生；安装、真实模型导入和完整训练结果尚待验证，不能声称拉取后已经完整运行。未消耗本次一次qrun额度，未执行新设备实验或改核。SSH通道恢复后首项是从此GitHub分支新clone、按README安装与核身份，再执行用户已授权一次冻结标准qrun。

## 标准qrun实际验收完成

SSH恢复后，从GitHub实际分支commit c4d3053ff57017c82b3aad276b2e2bd9bb156775在新目录克隆、完整wheel隔离安装并验证examples目录真实导入身份后，唯一FIFO211完整标准qrun退出0、无taint/timeout、释放PID为空。自然13轮/最佳零基2，261207预测/871回测日。qrun363.80秒、任务363.8596890438348秒、排队1.3769302414730191秒。22项相对MSPEC07直接截断八位一致（14exact/8末位差异），四信号原值完全相同。recorder d97d9f81faac4b0e90c10ac3b969ce49。详细原值/显示MSE及结果边界在DELIVERY_REPORT.md/acceptance_result.json；新增原始未舍入MSE仍UNKNOWN。

本段取代上段“因SSH未启动”的当时状态，保留失败历史不掩盖。无新增候选/调参/改核；后续提交仅文档和CPU汇总工具，已验模型/兼容源码不变。当前正式A0业务精度目标及1.3倍/稳定性尚未完成，不因工程验收改变。公开仓库为用户最新明确批准的过滤交付方式。
