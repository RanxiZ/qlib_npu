# ALSTM本地专业诊断实际交付

## A. 官方工作流
Intake → archive-only Preflight → 实际Scope Reducer → E01 Numerical Mismatch → 独立Reviewer已顺序完成。官方插件model-train-precision-diagnose@1.0.0；官方角色源码SHA、实际任务及回执见role_dispatch.json。Codex提示约束适配，不是原生权限hooks。没有msProbe dump/compare，也没有完整live Preflight或重复稳定性PASS。Reviewer：REVIEWED_OFFLINE_EVIDENCE_INSUFFICIENT；16项归档SHA匹配。完整报告见final_report.md。

## B. 问题状态
|项目|状态|边界|
|---|---|---|
|工单141完整业务失败|已确认|4/5/6/7/8为15/10/8/8/8；模型六位0/14，不晋升|
|MSPEC-07|冻结|直接原值截断16/11/8/8/8|
|工单140两路dW接线/两批更新|限定通过|两路各自独立RNA参考max0；不证明业务收益|
|外部输入P/X差异|待严格配对|历史记录明确不支持真实950PR X严格配对；机制UNKNOWN|
|固定H头部敏感性|已确认|同A100不同头部路径；不是NPU缺陷证明|
|联合反向数学路径|源码已确认|实际设备分支汇合dtype/调度/误差UNKNOWN|
|最佳2权重形成与预测|UNKNOWN|缺保存/实际加载身份和同权重跨路径配对|
|孤立RNA整训路线|已关闭|不重复124/140/141；124 tainted不改|
|本轮生产精度修复|无|只修改诊断源码；没有新业务收益实测|

## C. 输入Linear/Tanh
repair_specs.json C1/C2已给出真实[800,20,20]输入、W[64,20]、bias[64]、P/X[800,20,64]、真实Loss上游、身份/布局配对、独立验收和保护条件。P先不同不证明Tanh独立异常；乘法转换、累加和bias顺序仍UNKNOWN。先核原始归档操作数身份，再按需要隔离Linear或同P的Tanh；catlass-op-generator及ops-direct-invoke-flash为条件选择，当前不生成未知规范算子。

## D. Attention和联合反向
固定H头部：预测RMS=6.188359946201489e-8，max=2.7567148208618164e-7；U RMS=6.690027988204497e-11，max=6.693881005048752e-10。这是整个头部切换结果，不能分别归因Linear/Tanh/Softmax/乘积/时间归约。

实际新增joint_loss_probe.py：抓取同次真实H、alpha、Z和Loss；从真实dZ产生选择性U_attention、U_last，保留原U_total与分支和残差；头部5参数VJP加上经总U的上游10参数VJP，避免重复Role参数反向。源码语法检查通过；没有执行。选择性VJP不等同原生汇合顺序，返回梯度不等同已被clip/Adam消费。另等价图直接Loss上游梯度对照仍UNKNOWN。执行前须完善caller：实际模型/Loss/mode/dtype/layout身份校验、fresh Role及close hooks；五个非空身份字符串不足以放行。

## E. 权重与预测因果
141自然13轮/最佳零基2及完整业务结果有效；源码加载逻辑不证明实际权重逐值身份。未找到本地同checkpoint/相同测试输入跨路径完整配对，不推定原宿主机不存在。需要先核最佳保存、生产加载、输入顺序和完整scores/ranks归档；固定A100权重只可诊断，不能替代独立训练。

## F. GRU接收
R1六份源码SHA逐项匹配；共享库仅核发布SHA，未独立读取二进制/部署。接收Host队列/生命周期、唯一RNA边及固定U/真实Loss两批验证方法，不接收R2全数值/R3整模达标。最新GRU144全14项误差扩大，不能当ALSTM收益；ALSTM L0输入64必须独立适配。暂停重复RNA/Host/门控/BPTT/dW研发；继续ALSTM输入、Attention和联合反向，等待版本化成熟公共组件。

## G. 实质开发方式
本轮CANNBot实际贡献是官方诊断工作流及独立Reviewer；没有生成/修改/编译核心算子。Codex实际新增并修订诊断接口、六项模块规格、证据缺口及GRU接收登记。接线缺陷若证实优先框架修复；Attention有效反向数值需求若证实再进入ascendc-backward-gen或ops-direct-invoke；公共GRU差异回交GRU，不建私有核。model-infer-precision-debug仅在同权重推理问题成立后使用。

## H. 最小下一阶段资源
本轮上传0、算子编译0、设备0、更新0、qrun0。下一步先对原宿主机已有档案作只读清单核查（需单独授权该访问），限定D2四类U/15梯度、输入配对及epoch2身份清单，不重跑。若无原始产物，拟申请一次初态真实Loss零更新诊断：A100 GPU2最多180秒、950PR独占FIFO最多120秒（排队另计），按各端独立输入准备，永久不跨机交换张量。不自动执行，不把该上限当可执行申请：须先冻结caller/依赖/文件SHA、原生入口、输出规模及独立验收；无完整训练、参数更新或新增算子编译。D2优先，其余只复用同次图已自然存在的必要产物，不扩大开关组合。若已有档案充分则取消相应设备申请。

## I. 下一完整候选
保留恢复模型组织、NativeAct-V2、已验证L1 RNA前向/两路dW及原Loss/clip/Adam；仅增加已接受且有数值价值的GRU版本组件或有因果依据的ALSTM专项修复。目前没有新的合格完整候选，不原样再跑141。准入：明确修改与原生依据、真实前向和有效反向通过、两路独立参考/15梯度/clip/Adam/RNG及异步生命周期检查通过，然后另行申请自然完整训练与22业务验收。累加树未知不单独阻塞有依据的候选；业务达标后才启动正式性能进化。

本轮共享事件及独立接收回执见handoff_receipts.json；未观察到对本次新发布的其他工程回执，不冒称已接收。正式性能B=348.34秒、目标383.174秒、硬限418.008秒及A100/NPU≥1.3同时保留；500.21秒不作为新基准。
