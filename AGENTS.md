# 研发保存分支恢复约束（2026-12-10）

当前只完成保存，新增研发暂停。原历史路径链接可能指向原workspace；本分支共同规则实际副本位于根目录CANNBOT_MANDATORY_WORKFLOW_20261202.md、DIRECT_URL_SSH_RULE_20261202.md、CANNBOT_PROFESSIONAL_LEAD_RULE_20261202.md，优先执行这些有效规则。原始正文及历史授权按时点保留，不能视为新增设备预算。

## 指定URL与已验证SSH入口（2026-12-02最新纠正）

执行[完整连接规则](../_handoff/DIRECT_URL_SSH_RULE_20261202.md)。官方文档指定URL直接读，已有效核验不重复；HiDeVLab固定SSH别名`openlibing-DevEnv-446572`，复用write_stdin有效会话或建立同目标新SSH命令会话；禁止Safari/GUI找远端终端、重研已验证连接。失败报告实际命令/退出码/错误；浏览器权限不等于SSH失败。不干扰其他会话，A100与HiDeVLab禁止文件交换及原资源授权不变。

## CANNBot专业研发主导及官方工作流强制规范（2026-12-02，最新分工）

执行[用户完整长期规范](CANNBOT_RESEARCH_RULE_20261202.md)。凡官方Plugin/Agent/Subagent/Skill能够覆盖的精度诊断、机制研究、组件选型、算子/有效反向研发、编译板测、专业Reviewer、Profiling及性能进化，必须由CANNBot实际主导完成；Codex只负责官方文档核验、证据/身份、插件环境与调用、授权/FIFO、部署、适用范围内模型回接、完整qrun及独立业务/端到端验收。不得先由Codex研发后贴CANNBot标签，也不得以通用会话读Prompt或手工脚本冒充完整专业工作流。

每个新插件任务先实际访问官方README/Quickstart/安装/工作流及必要References，记录URL、日期、在线版本或commit、冻结安装版本、客户端/SoC/依赖、输入输出、实际入口和差异；网络不可达如实阻塞，不自动升级冻结栈。完整Plugin优先按官方流程调用，专业Skill单项任务不强启无必要整套Plugin；不适用任务先核官方能力，不强套路线。Codex适配桥须披露能力，完整流程不支持时优先官方Claude Code/OpenCode；替代方案另审。

区分源码取得、安装、Skill发现、Agent加载、真实工作流、编译、设备验证和完整成果，不越级记账。训练诊断保留Intake→路由→Preflight→Scope Reducer→单症状Agent→Reviewer，复用已有证据，不默认全量Dump。性能由CANNBot选热点/策略并维护真实世界模型；默认建议3轮×5候选、自定义3x/Ops2x不是目标保证或资源授权。同卡NPU评估严格FIFO串行，不能证明生成/设备分离则并行参数1，不改守卫。

本规范只调整研发分工；各模型正式底座、精度/性能/稳定性、数据语义及既有授权独立不变，不新增上传/编译/设备/qrun。LightGBM至少4位、争取5位；XGBoost保持用户已指定版本实际成果，不套LightGBM放宽门槛；其余四模型沿各自冻结六位以上要求及已获更高成果。保留全部历史事实，不重跑已充分验证实验；不得跨模型移用Golden、通过数或性能结论。


## CANNBot全面主导及官方工作流强制规则（2026-12-02，最新）

执行用户[完整强制规范](../_handoff/CANNBOT_FULL_LEAD_RULE_20261202.md)，作为本项目长期研发约束；本节覆盖此前冲突的Codex职责、技术研究、诊断、方案、选型、Golden/用例设计及专业审核分工，原精度/性能/稳定性、正式参考保护和资源权限不变。

凡官方现有Plugin/Agent/Subagent/Skill能够覆盖的专业工作，必须由CANNBot按官方实际工作流主导完成，包括硬件/API研究、根因诊断、取证方案、数值机制、组件选型、规格、源码、编译板测、专业Reviewer、Profiling及性能进化。Codex只承担项目管理、官方文档核验、启动交接、原始证据/身份/冻结标杆/权限/FIFO管理、能力范围外集成、完整qrun、业务与端到端独立验收。不允许先独立专业研发再贴CANNBot标签，也不允许插件不可运行时自行恢复核心研发；能力不覆盖须先核实并提交替代方案审核。

每个新插件任务首先实际访问官方README、Quickstart、安装/示例/主工作流/必要References，逐任务登记URL、日期、commit或UNKNOWN、安装版本、支持客户端、调用/依赖、实际能力、版本差异及执行入口。本地SKILL不代替在线核验；无法访问须如实登记，不宣称通过，不自动升级冻结栈。路由由官方实际能力决定；训练诊断按Intake→症状路由→Preflight→Scope Reducer→一个症状Agent→Reviewer，禁止Codex预设根因和全部实验后只请事后复核。

精度修复和性能进化继续由CANNBot完成专业闭环，真实操作数/真实上游与独立模型验收保留。优先完整Plugin；原生客户端或已验证适配桥明确披露。不得把源码/安装/Skills发现/角色加载/实际工作流/编译/板测/完整成果互相冒充。既有Codex探针、规格及预算仅历史草案；未获专业工作流实际裁决前不得当作正式后续研发方案。

新增上传、编译、设备额度和qrun仍遵守原授权；共享950PR真实评估FIFO串行，不放宽守卫；未证明生成并行与板测串行可分离时parallel_num=1。不打断已授权有效运行，不重复已完成实验。LightGBM最低4位争取5位；XGBoost保留自身当前指定精度，不能套用LightGBM门槛。

本轮未完成任务移交审查见[职责调整清单](../_handoff/CANNBOT_ENFORCEMENT_20261202/task_transition.md)。该清单是管理记录，不是新增专业诊断或运行授权。

## CANNBot mandatory professional workflow (2026-12-02)

Read and follow the complete user mandate [CANNBOT_MANDATORY_WORKFLOW_20261202.md](../_handoff/CANNBOT_MANDATORY_WORKFLOW_20261202.md) before each task. It supersedes earlier permissions for Codex to replace CANNBot professional R&D. Existing precision, stability, frozen-base protection and resource limits remain; this mandate grants no new upload, build, device or training budget.

CANNBot-covered diagnosis, numerical analysis, operator design/source generation, build/board tests, profiling, evolution, world models and professional review must be led and completed by the actual applicable professional workflow. Verify live official README, Quickstart, installation, workflow and necessary references first; record URL/date/commit, installed version, supported client, invocation, dependencies, scope, differences and actual entrypoint. Do not replace a complete plugin with manually orchestrated Codex scripts. A verified compatibility bridge may be used only with accurate capability/limit disclosure; never call it native support. Do not equate source acquisition, installation, role loading, workflow invocation, compilation, board validation and full delivery.

Codex handles project management, documentation checks, handoff, evidence/version/reference management, FIFO/resource coordination, permitted integration, complete qrun and independent business/end-to-end acceptance. Shared NPU evaluation stays strictly FIFO and exclusive; never modify, disable or bypass device guards. Parallel source/build work requires existing authorization; if device evaluation cannot be separated, use parallel_num=1. Preserve historical results and never fabricate workflow state/candidates/world models/results. GRU/ALSTM/Transformer/TCN retain their six-or-more-decimal requirements; LightGBM requires all business metrics at least 4 decimals, aiming for 5, and end-to-end promotion; XGBoost retains its separately specified existing accuracy.


## 四模型跨对话框交接

依据当前专项所属工程目录识别发布者和接收者。本目录 gru_phase2 对应 GRU。共享根目录为 /Users/zranxi/Projects/qlib-npu/z30084427/_handoff/，保留 GRU、ALSTM、Transformer、TCN、receipts 五个子目录及全部历史。四工程独立研发、执行、评分、验收。仅本机通信，不建立统一审计工程。

每次收到新任务、开始专项、设计实验、申请 A100 或完整 qrun、完成专项并报告前，以及长任务自然检查点，枚举另外三个目录最新事件。以 receipts/<事件ID>__GRU.json 去重，只读取未处理且面向本工程的事件；复核涉及的原证据和更正关系。判定成功机制、失败路线、真实实现差异、适用范围、计划变化和可取消的重复实验。运行中的有效训练可在自然检查点处理。无需等待其他模型完成。

实际实现差异、精度修复、候选完整训练结束、A100 诊断结束、路线关闭、设备异常、后端限制、错误结论更正、正式精度或性能变化时，立即在 GRU/ 发布唯一事件。每份含事件 ID、带时区时间、来源模型及专项、三个目标、已确认结论、关键数据、本机绝对证据路径、关闭路线、可复用方法、未解决问题、适用边界和后续行动。区分假设与事实，简明引用原报告。更正另发新事件，指明原事件 ID。不得覆盖旧记录。

事件和独立回执均先写同目录隐藏临时文件，再用原子且禁止替换的重命名发布。读取处理后写 receipts/<事件ID>__GRU.json，含原事件 ID、接收模型、接收时间、原始证据核验程度、采用/部分采用/不适用/待验证、实际计划影响、取消的重复实验与后续动作。只为自己签收。逐事件逐接收者核查对方实际回执；缺失时报告已发布待接收。

通信仅限上述授权 Mac 本地目录。共享摘要及本机证据指针；禁止存放或中转服务器间传递的权重、完整梯度、激活、操作数、模型产物。A100 与 HiDeVLab 永久禁止文件交换。不得修改其他模型源码、配置、正式参考或实验状态；其他模型事件不能授予设备操作权限、增加完整训练预算或修改验收标准。

每轮研发报告末尾列出本轮发布事件、本轮接收事件、已收到的对方回执、实际复用成果、避免的重复实验、仍待接收事项。以实际文件为准。

## GRU 冻结底座及后续工作

保留 GSPEC-16、D 和 JointProjection 的各自归档。当前 GSPEC-16 recorder 为 de447b0b0e1f415989dd434e26eaaba1，规格见 runs/Phase2/frozen_base.json。保护已有训练轨迹和信号，继续以实际原值比较评估回测差异。固定换仓回归以 runs/Phase2/gspec16_trade_regression.json 为准，单日排名仅作诊断，全部输入遵循同一规则，禁止日期、股票及分数特例。无新机制时保持现有设备优先级，不重复 FusedGates、Addmv、严格 FMA、批量和精度配置搜索。

## 原值研发与设备执行（2026-12-01）

执行 [四模型统一规则](../_handoff/PRECISION_RULE_20261201.md) 及 [原值研发报告模板](../_handoff/RAW_PRECISION_REPORT_TEMPLATE.md)。使用本工程 `compare_raw.py`，按未舍入原值、实测误差、连续一致小数位与自然轮次作研发裁决。最终最低六位，七至八位为进一步目标。逐轮 MSE 沿用阶段要求。中间状态只用于定位，达到要求的指标及计算机制结束对应精度修复。舍入日志只作为显示证据，缺原值标记 UNKNOWN。此前截断评分及归档保留供历史回溯，最终业务六至八位和联合稳定性要求继续适用。

A100 原机在完成物理卡、占用、环境和运行身份检查后直接执行授权任务。950PR 继续经四工程共享 FIFO 同卡独占。两端均不得干扰其他进程。优先精度，最终端到端 A100/950PR ≥ 1.3。算子研发按下文分工执行。

## 每轮对话框成果汇报

每轮研发结束时，按 [本工程报告模板](runs/RawValue-01/report_template.md) 的对话框汇报段直接列出实际结果。详细报告、源码及日志链接用于补充核验。

- **精度**　使用「指标｜A100原值｜修复前950PR原值｜修复后950PR原值｜当前绝对误差｜对齐位数」表。完整训练逐项展示四项信号及全部业务指标；分别报告训练和验证 MSE 的逐轮对齐情况、最大绝对误差、未达标轮次的两端原值，以及两端自然总轮次和最佳轮次。使用未舍入原值，缺失记 `UNKNOWN`，舍入日志只作显示证据。
- **技术**　分别写出实测差异、实际修复机制、修复前后误差变化、已解决和待解决问题。无新增实测或修复时如实说明准备进度。
- **CANNBot**　分别列出 Codex 的证据、复核和回接，以及 CANNBot 的官方插件、方案、实际源码、构建、板上精度与耗时。说明未解决问题及失败后的迭代。
- **性能与下一步**　列出实测耗时、可比的修复前后耗时和加速比，单独标注估算。明确下一项技术任务、预期解决的问题和必要运行预算。

## 最新算子研发分工：CANNBot 主导，Codex 辅助及验收

执行 [四模型算子研发分工](../_handoff/CANNBOT_OPERATOR_RESEARCH_RULE_20261201.md)。本节覆盖以往相冲突安排。新算子设计、生成或修改、特殊浮点兼容、融合、硬件映射、搬运与并行、调优、编译、板测和迭代原则上由 CANNBot 官方工作流主导。Codex 可按官方阶段担任宿主，负责原生取证、Golden 和测试输入、独立核验及模型回接和业务验收。

以已确认的 L1 输入及循环权重梯度 RNA 原生见证交给 CANNBot。分别限定有效反向边界，真实累加和分区证据不足时标记 UNKNOWN。

已有成熟算子达到要求即复用。实际失败回交官方工作流迭代。手工例外须保留官方方案及源码、失败根因、尝试措施、其他官方插件评估及技术依据。优先修复安装、启动、工作目录、Skills 和测试配置。每轮分列 Codex 辅助与 CANNBot 实际源码贡献、正确性、性能及回接，不能把工具启动、分析、筛选、TTK 或登记算成核心研发成果。



## 官方源码优先与CANNBot前置条件（2026-12-02，最新规则）

执行 [官方源码优先研发规范](runs/SourceFirst-20261202/RESEARCH_RULE.md)，覆盖此前相冲突的前置条件和研发方法，其他冻结/权限/FIFO/精度规则保持。

研究顺序为：冻结YAML、module_path/class、实际导入及完整Qlib调用链 → 对应版本Qlib → 对应版本PyTorch/ATen/Autograd/CUDA → 实际NVIDIA后端官方源码/规范 → CANN及torch-npu成熟实现 → 既有原生证据核验 → 仅对影响设计的未知机制最小补证。不得先从零反推官方已有实现；官方main或公开release不能冒充冻结commit、NVIDIA定制构建或cuDNN私有内核。

完整覆盖初始化、模型前向、Loss/有效反向、值裁剪、Adam、采样/RNG、训练评估、验证/自然早停、最佳保存恢复、预测与回测，明确Qlib逻辑、PyTorch计算和设备库的边界。

每个缺口按A源码明确、B框架明确而下层实现、C官方规范+原生证据足够、D关键机制仍未知、E满足需求无需继续分级。缺口必须具体到函数/环节、已读官方源码、已明确规范、仍缺证据及其如何改变设计；禁止笼统“边界不清”阻塞整个体系。局部条件齐全立即交CANNBot，不要求整模型全部机制明确；可验证假设可做隔离原型但不可直接晋升正式实现。

研发输入包须带官方仓库/版本/commit/路径/函数与上下文、冻结实际源码/分派/差异、成熟可复用组件、生产shape/dtype/stride/layout、可靠分级Golden、判别及独立用例、异步生命周期与完整模型入口、性能基线/调用频次/环境约束。官方数学参考、辅助分解和A100原生Golden分开管理。源码足以建立可执行参考时直接建立，不重复采A100。

Codex研究/需求/Golden/独立复核/集成验收；CANNBot主导必要算子方案/实际改源/映射/融合/编译/板测/调优。不能先手写核心算子再让官方登记。成熟组件满足即复用，不擅自升级软件栈。GRU优先ATen GRU、CUDA fused cell、cuDNN整段、权重布局/有效反向/归约；RNA已确认规则不再重推；当前host队列及生命周期修复按torch-npu官方接口、模板和FIFO失败证据推进。

每轮直接报告「研发对象｜官方源码及版本｜已确认计算规范｜尚缺证据｜是否需要开发｜CANNBot实际成果」，并列出官方源码已解决问题、避免的重复实验、成熟复用、真实阻塞、实际改源与独立精度/性能收益。不得将未执行构建/板测称为完成。本规则不增加设备、源导出、完整qrun权限，不替换唯一A100参考。


## GRU专项P01—P06及审核边界（2026-12-02）

执行用户最新[专项原文](runs/GRU-Program-20261202/PROGRAM_DIRECTIVE.txt)及[审核方案](runs/GRU-Program-20261202/REVIEW_PLAN.md)。当前先本地审计及方案审核，不自动上传、设备、参数更新或完整qrun。FIFO13920/20及88保留输出有效，181.554秒已接受；原始timeout日志保留。固定U/真实Loss/两批模型回归未完成，下一次只补模型，不重复独立20项、CPU模拟、RNA研究及编译。旧额度已使用，model_only_followup/request.json仍待授权。

本次最新正式评分按原始十进制字符串、Decimal ROUND_DOWN向零截断，保留符号/整数/末尾零；同时报告原值和绝对误差，格式化日志按区间PASS/FAIL/UNKNOWN，UNKNOWN不计通过。冻结14项及7/8位成果逐项保护。未经完整验证不改变GSPEC-16，研究精度底座可暂慢，正式B377.617秒及453.141秒硬限不改，最终还须更严格A100/NPU≥1.3。

专业诊断→必要机制修复→完整模型精度→独立精度冻结→按真实热点性能进化→5次独立联合验收。CANNBot实际工作流主导诊断/改源/编译/板测/调优；Codex研究/Golden/独立复核/回接/业务验收。插件源码存在、客户端支持、实际加载及设备验证分层登记；显式Codex工具桥不能称为原生Claude工作流或已完成真实进化。


## P01-M及P02-I执行批复（2026-12-02）

用户批准model_only_followup/request.json指定单文件SHA6e46e711326f9cdc0c7ef98c074a6b9a0437cf37d16504f9ecdae3e26469a5bd上传至原定路径；仅一次950PR共享FIFO、90秒、最多两次隔离研究候选真实更新，前置失败停更新，零编译/A100/qrun。P02-I可提前本地隔离加载官方训练诊断插件及执行Intake/Preflight/Scope Reducer/适用症状/Reviewer，必须实际调用并将P01-M结果联合复核。旧20项、13文件及RNA编译不重复。P04-Q1、P02-L、P03-K、P06及五次验收仍未获执行授权。


## P01-M FIFO143与P02-I实际裁决（2026-12-02）

唯一FIFO143完成，50.812443188391626秒，clean0/taintedfalse/timedoutfalse，实际两次隔离更新，零编译/A100/qrun。固定U及初态真实Loss两路对各自成熟RNA全张量RMS0；原始固定U全SHA分别等于观测参考。两批10槽/clip/Adam/RNG门禁通过。与FIFO126第1批53/53相等、第2批48/53相等，inputL1 raw/clip/m/v/param变，第二批无同操作数成熟参考，不宣称历史训练未受影响。

P02-I官方1.0.0实际项目加载4/4Skills、5角色配置；官方Primary/Scope/Numerical/Reviewer经显式Codex通用角色适配执行，REVIEWED，无msProbe/dump或新实验。Reviewer允许限定关闭Host源码契约及已验operator/fixedU/initialLoss接入，所有历史症状唯一根因最多strong candidate。可提交一次探索性P04-Q1申请；runs/GRU-FullCompatibility-V1/qrun_request/request.json待用户授权，900秒建议并未执行。模型正常路径普遍正确性及第二批参考缺口保持证据边界；GSPEC及所有历史原始裁决不改。


## P04-Q1执行授权（2026-12-02）

用户批准qrun_request/run.py SHA66a5b3486a5ea8a2e6d262ea8e3b96893fcdb595ced06a29c1245a145605b2df唯一新文件上传至/workspace/gru_alignment/fullcompat_v1_qrun_20261202/run.py、目标CPU导入预检及一次共享FIFO900秒完整自然训练。零编译/新增A100/其他上传/局部重跑/性能进化/第二次qrun，不改guard及GSPEC；900秒不延长。原评估/验证/预测保留，独立recorder不覆盖底座。清理审计列表的生命周期需明确审核但不新增同步掩盖。仅已披露第二批参考缺口而无新明确阻塞允许继续探索训练。按原值及ROUND_DOWN输出逐轮MSE和14项业务对照，缺原值区间保守UNKNOWN。完成后原case官方Scope/Reviewer诊断真实结果并提交后续具体申请。GRU-R1可按用户限定向ALSTM发布，不能升级为R2/R3资格。


## P04-Q1 FIFO144完整结果（2026-12-02）

唯一900秒额度已使用，FIFO144完整退出0、taintedfalse/timedoutfalse；qrun306.5169302597642秒/任务310.5058219851926秒/排队1.3857580432668328秒。自然15轮best4，9210更新，预测261207条/871日、回测871日。14业务相对A100绝对误差全部扩大，4/5/6/7/8=8/5/0/0/0 vsGSPEC10/10/3/2/2；研究分流C，不晋级、不替换GSPEC、不冻结精度底座或启动性能进化。MSE四位train/valid均15/15，train五位15/15、valid五位13P1F1U；原A100/GSPEC raw MSE仍UNKNOWN。独立params.pkl SHA97b80cb525788fee8bac3ebaaa35b694b2465520e54d9baeefe89293f44edcbe，未在FIFO外加载NPU模型。

按用户授权本地恢复官方诊断case的P04独立attempt，不改旧P01-M裁决；重新Scope/Numerical/Reviewer，优先准备第二批两路RNA同操作数参考最小申请，不能从业务退化直接推定某核或clear生命周期错误。新增取证/改核/编译/板测/qrun仍须具体新授权。R1组件释放event已发布，仍不是R2/R3资格。完整成果见runs/GRU-FullCompatibility-V1/qrun_request。


## CANNBot专业研发主导及官方工作流强制执行（2026-12-02，最新）

执行用户最新[完整规范](../_handoff/CANNBOT_PROFESSIONAL_LEAD_RULE_20261202.md)，覆盖此前允许Codex自行承担CANNBot可覆盖研发与专业审核的规定。精度诊断、缩圈、根因及数值机制分析、硬件/API研究、组件选型、修复方案、核及有效反向改源、编译板测、专业代码审核、Profiling、性能策略、进化、世界模型与泛化评价由CANNBot实际主导完成。

Codex负责项目管理、官方文档核验、专业调用交接、证据与冻结标杆、身份/授权/FIFO、工程部署、完整qrun及独立业务/端到端验收；工程集成有专业能力覆盖时亦优先CANNBot。不能先设计全部实验或实现，再让专业Reviewer背书；不能以独立验收代替专业技术审核。

每个新插件任务先实际访问官网README、Quickstart、安装、示例、主流程及必要References，记录URL、日期、版本/commit、冻结安装版本、客户端、调用方式、依赖、实际能力、冻结差异及真实入口。在线失败如实登记，本地SKILL不替代在线核验；不擅自升级插件或CANN/Torch/torch-npu。完整Plugin可用时按完整工作流调用；单Skill足够时不启动无必要Plugin。严格区分源码、安装、发现Skills、加载Agent、实际调用、编译、设备及完整成果。

适用训练精度任务实际执行Intake→路由→Preflight→Scope Reducer→一个适用症状Agent→Reviewer，专业工作流负责症状、取证、根因等级和后续工具。E01/E02外标杆、E08受控重复门禁不省；优先复用历史，不默认全网dump。非PyTorch任务不能强塞神经训练诊断插件。客户端不支持时优先官方方式；经验证Codex桥必须披露限制，不冒充原生Claude hooks。替代专业开发需能力不足证据及审核，不能自行回到Codex独立研发。

本模型精度、性能、稳定性、正式底座、历史裁决及权限不变。LightGBM至少四位争取五位；XGBoost保持其现有成果，不套LightGBM放宽要求。新规范不增加上传、编译、设备、A100或qrun权限。共享950PR评估串行且不改guard；专业并行不能分离设备评估时设设备并行1。保留历史，不重跑已完成实验。


## FIFO147专业裁决及下一申请（2026-12-02）

用户批准的唯一120秒工单已由CANNBot官方Symptom实际拉起FIFO147，clean0/25.44734516646713秒/2隔离更新，剩余设备权限0。专业Reviewer关闭特定第二批成熟RNA参考缺口：四组同操作数全张量returned/raw/reference误差0，第二批输入原值CPU-double RMS0.0014442088523900453。历史0.000733唯一原因仍UNKNOWN，A100兼容及FIFO144全14退化根因仍OPEN，不升正式底座。

专业工作流完成预测/排名/持仓CPU归档、逐函数Golden地图、实际NativeAct生产源及torch-npu post4精确5dd8接口调用链核查；不能类推NativeAct存在旧RNA stream(false)故障，不盲补Host。R1资格更新由专业Primary/Reviewer给出，见runs/GRU-R1-20261202/R1_release_update.md，ALSTM仍需独立Attention/联合反向。

下一单文件l0_scope_evidence.py SHA9cda2a19983bba69a4d23b2cc487498c351fee0db4a758f642c5e7ee5f2e3f3e由CANNBot编写和专业代码审查，仅L0门控单因素真实Loss零Adam敏感性，拟一次120秒/0更新/编译/A100/qrun；尚未上传/目标导入/执行，须新授权。不假称A100收益，不重启关闭的独立全训路线。Codex只管理文档/授权/部署/身份/证据工程/qrun及业务验收，不专业设计或审核。


## L0单因素取证执行授权及目标预检（2026-12-02）

用户“继续”承接已提交的具体单文件申请：l0_scope_evidence.py SHA9cda2a19983bba69a4d23b2cc487498c351fee0db4a758f642c5e7ee5f2e3f3e，仅上传原定FIX目标；一次共享FIFO120秒、零更新/编译/A100/qrun/fixedU，不自动重试或延长。CANNBot专业Scope及静态Reviewer实际通过，Codex仅完成上传身份及目标CPU实际导入工程部署，退出0且NPU未初始化，复用ce8a库、精度配置不变。唯一设备提交权交官方Symptom并已保留exclusive intent；未取得最终回执前不得宣称设备完成或A100收益。两臂仅L0 cell差异，其余组合冻结，停在Adam之前；全14退化主案及GSPEC正式底座不变。


## FIFO163完成及专业终审（2026-12-02）

L0限定敏感性一次FIFO163已完成，23.525336407125秒/排队93.8804637324065秒，clean0、零更新/编译/A100/qrun。CANNBot实际Scope→Symptom→postScope→Numerical→Reviewer签署REVIEWED_CURRENT_RESULTS_AND_COMPLETED_GOLDEN_MAP；A/B仅L0 cell因素，序列/预测/9组原始梯度有差，A100方向及完整业务因果仍UNKNOWN，不判RNA失败或L0唯一原因。23/23 A与FIFO143桥可复用既有前向坐标；B缺选定坐标，专业准备独立单B前向最小新申请，未获新上传/设备权限。全部原始结果及专业裁决见l0_scope_evidence/DELIVERY.md和L0-Scope-Approved。GSPEC/FIFO144裁决不变。


## L0单B原生前向采样取证授权（2026-12-02）

用户明确批准l0_forward_native_points.py单文件SHA43d7f65ff7a124adf742659121af9a7e62a105a28e64158d8363063a41af8618上传FIX同名，一次950PR共享FIFO60秒/排队另计，零反向、更新、编译、A100及qrun，不自动重试/延长。目标CPU实际导入退出0且NPU未初始化，ce8a库及默认精度assert-only不变。专业工作流恢复独立L0-B-NativePoints-Approved，唯一设备提交权归Symptom，Codex仅工程部署/授权/证据管理。B两层完整序列SHA必须匹配FIFO163归档后才评分；选定点不能替代全张量/有效反向/业务精度，全部历史裁决及GSPEC继续冻结。


## FIFO177完成与限定专业裁决（2026-12-02）

唯一60秒获批工单FIFO177已完成，clean0/24.488262622617185秒、排队154.76623157504946秒、零反向/更新/编译/A100/qrun，设备已释放。B两层完整SHA与FIFO163匹配；sequence4点与历史A逐值相同，RMS1.260004054319717e-5，仅否定这些点改善；final4点RMS1.1400727695604459e-5，缺A对应值，方向UNKNOWN。官方Primary→Scope→Numerical→postScope→Numeric→独立Reviewer已REVIEWED。L0_VJP_contract_spec已实际编写并通过LOCAL限定审核，saved-state及真实Loss-go生产者绑定缺失，未执行就绪，不转设备申请。完整业务退化根因仍OPEN，无修复晋级或新运行权限，不重复点采样/RNA/Host调查。实际结果见l0_forward_native_points/DELIVERY.md，GSPEC及历史裁决不变。


## 标准qrun工程交付验收完成（2026-12-10）

默认GRU_GSPEC16标准Alpha158入口已由专业Executor/Verifier接入审核；原模型数学/YAML冻结参数不改。实际GitHub新clone51963d3完整wheel安装/真实CLI门禁通过，FIFO214完整exit0，343.169290秒，自然15best4，261207/871，recorder de4633ce1c0342cbbb5d207819445f6d；FIFO213入口失败历史保留。不得据工程通过宣称A100六位达标。默认恢复从README标准qrun开始，研究候选另存。全部新增研发继续暂停，完成上传后停止。
