## 交付仓库路径说明

原工程AGENTS全文保留如下；其中外部_handoff长期规则已按原文件名复制到rules/，后续以rules中的原规则内容执行。当前只允许ALSTM研发，其他模型只读共享。研究分支暂停新增研发，设备/上传/编译/qrun需核最新授权。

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


## 四模型跨对话框自主交接协议

本工程身份由实际目录 alstm_phase2 确认为 ALSTM。通信根目录为 /Users/zranxi/Projects/qlib-npu/z30084427/_handoff/，下设 GRU、ALSTM、Transformer、TCN 和 receipts。四工程独立研发、执行、评分和验收。复用已有目录，不删除或覆盖历史。

每次新任务、新专项开始前、设计实验前、申请 A100 或完整 qrun 前、专项完成提交前及长任务自然检查点，扫描另外三个目录。按事件 ID 和 ALSTM 自己的接收回执识别未处理记录；只读取新记录。不打断有效训练。核实原始证据，判断可复用成功机制、已失败路线、新实现差异、实验计划调整及可取消的重复实验。证据限于其模型、设备、状态和协议；无需等待其他模型达标。

发现实现差异、有效修复、完整候选或原生 A100 诊断结束、路线关闭、设备异常、后端限制、纠正旧结论或正式精度/性能改变时，立即在 ALSTM 子目录发布。每个事件用唯一 ID，同目录先写隐藏临时文件再原子重命名为未使用的文件名。记录 ID、时间、来源模型与专项、目标模型、已确认结论、关键数据、原始证据绝对路径、关闭路线、可复用方法、未决事项、适用范围与限制及推荐行动。假设和证实结果分开；更正另发新事件并引用旧 ID。勿复制完整报告。

读取其他模型事件并处理后，在 receipts 写独立的 ALSTM 回执，记录原事件 ID、接收模型、接收时间、是否核实原证据、采用/部分采用/不适用/待验证、实际计划影响、取消的重复实验、后续动作。用事件 ID 与接收方识别回执；同样原子发布。不得代其他模型签收。核实接收方实际写入的回执后才称完成；否则只称已发布、待接收。

仅在授权 Mac 本地共享摘要和本地证据路径。A100 与 HiDeVLab 永久禁止文件交换；共享目录不得中转权重、梯度、激活、操作数或模型产物。不得修改其他模型源码、配置、正式参考、实验状态。交接不构成设备操作、A100 或完整训练授权，不改变预算与验收标准。收到证据后主动调整本工程，优先评估有效机制、避免重复失败实验。

每轮研发报告结尾列明：本轮发布事件、本轮接收事件、已收到的对方回执、实际复用成果、避免的重复实验、仍待接收事项。以实际文件读写及回执为据。

## ALSTM 冻结底座与实验约束

保留 MSPEC-07 和 MSPEC-09 各自的完整成果。保护训练轨迹、自然选模和信号，先复用已有归档和成熟算子。运行须有具体技术依据、完整有效梯度、设备安全和可接受的实际成本，保持原始种子、共同初态、Loss、样本顺序及早停。已有合法运行不盲目中断。

## 原值研发与设备执行（2026-12-01）

执行 [四模型统一规则](../_handoff/PRECISION_RULE_20261201.md) 及 [原值研发报告模板](../_handoff/RAW_PRECISION_REPORT_TEMPLATE.md)。使用本工程 `compare_raw.py`，按未舍入原值、实测误差、连续一致小数位与自然轮次作研发裁决。最终最低六位，七至八位为进一步目标。逐轮 MSE 沿用阶段要求。中间状态只用于定位，达到要求的指标及计算机制结束对应精度修复。舍入日志只作为显示证据，缺原值标记 UNKNOWN。此前截断评分及归档保留供历史回溯，最终业务六至八位和联合稳定性要求继续适用。

A100 原机在完成物理卡、占用、环境和运行身份检查后直接执行授权任务。950PR 继续经四工程共享 FIFO 同卡独占。两端均不得干扰其他进程。优先精度，最终端到端 A100/950PR ≥ 1.3。算子研发按下文分工执行。

## 最低六位及停止条件（2026-12-01 最新明确）

从未经舍入的原值直接报告两端数值、实际差值和小数点后连续一致位数。业务最终最低六位，七至八位为进一步目标。逐轮 MSE 保持已定阶段精度要求。缺真实原值、仅有舍入显示时标记 UNKNOWN。正式底座 MSPEC-07、优先研究候选 NativeAct-V2 各自保留。

仅针对尚未达到适用精度要求的指标定位相关计算。中间张量、梯度、参数、Adam 状态及算子输出用于归因及完整有效训练验证，不设逐位一致门槛。已达标指标不再做无必要的精度修复。完整精度达标即冻结进入性能优化，A100/950PR ≥ 1.3。

## 每轮对话框成果汇报

每轮研发结束时，按 [本工程报告模板](runs/Raw-value-review/report_template.md) 的对话框汇报段直接列出实际结果。详细报告、源码及日志链接用于补充核验。

- **精度**　使用「指标｜A100原值｜修复前950PR原值｜修复后950PR原值｜当前绝对误差｜对齐位数」表。完整训练逐项展示四项信号及全部业务指标；分别报告训练和验证 MSE 的逐轮对齐情况、最大绝对误差、未达标轮次的两端原值，以及两端自然总轮次和最佳轮次。使用未舍入原值，缺失记 `UNKNOWN`，舍入日志只作显示证据。
- **技术**　分别写出实测差异、实际修复机制、修复前后误差变化、已解决和待解决问题。无新增实测或修复时如实说明准备进度。
- **CANNBot**　分别列出 Codex 的证据、复核和回接，以及 CANNBot 的官方插件、方案、实际源码、构建、板上精度与耗时。说明未解决问题及失败后的迭代。
- **性能与下一步**　列出实测耗时、可比的修复前后耗时和加速比，单独标注估算。明确下一项技术任务、预期解决的问题和必要运行预算。

## 最新算子研发分工：CANNBot 主导，Codex 辅助及验收

执行 [四模型算子研发分工](../_handoff/CANNBOT_OPERATOR_RESEARCH_RULE_20261201.md)。本节覆盖以往相冲突安排。新算子设计、生成或修改、特殊浮点兼容、融合、硬件映射、搬运与并行、调优、编译、板测和迭代原则上由 CANNBot 官方工作流主导。Codex 可按官方阶段担任宿主，负责原生取证、Golden 和测试输入、独立核验及模型回接和业务验收。

将已确认的 L1 RNA 前向规范、NativeAct-V2 正确性源码与两批真实回归入口作为 CANNBot 输入。有效反向待实测确认后开展关联源码研发，保留现有已验证组件。

已有成熟算子达到要求即复用。实际失败回交官方工作流迭代。手工例外须保留官方方案及源码、失败根因、尝试措施、其他官方插件评估及技术依据。优先修复安装、启动、工作目录、Skills 和测试配置。每轮分列 Codex 辅助与 CANNBot 实际源码贡献、正确性、性能及回接，不能把工具启动、分析、筛选、TTK 或登记算成核心研发成果。


## 官方源码优先与模块级研发门禁（2026-12-02，最新）

执行 [本工程完整规则](runs/SourceFirst-20261202/RESEARCH_RULE.md)。本节覆盖此前相冲突的研发前置条件；其他精度、冻结参考、CANNBot分工、数据隔离及设备授权规则继续有效。

研究顺序：实际YAML/module_path/class/运行时导入与文件SHA → 对应Qlib完整模型 → 对应PyTorch/Autograd/ATen/CUDA → NVIDIA实际后端官方源码和规范 → CANN/torch-npu成熟实现 → 既有实测核验 → 仅对改变设计的关键缺口作最小补证 → 官方CANNBot研发。禁止在未查官方已有实现前从零反推同一计算。

逐模块分类：A官方源码已明确定义，直接建立参考；B框架明确而转调库，追踪下层官方实现；C闭源但文档与原生证据足够，在已确认范围开发；D只有影响具体设计的关键未知才补证；E满足实际需求，保留并停止精度研究。不得用一个D类缺口阻塞其他模块。

CANNBot输入必须包含官方仓库/ref或commit/文件/函数及完整调用上下文、当前源码、实际接口/生产shape/dtype/stride、确定语义与假设、来源分离的Golden、真实/边界/判别/连续异步/独立验收用例、模型入口、基线/调用频率/环境/失败路线。九项门禁：实际模型链明确、对应官方源码研究、必要规范明确、参考Golden可靠、测试有效、成熟组件评估、目标约束验收明确、官方插件正常、确有开发必要。逐模块成熟即推进；允许标识研究假设的隔离原型，禁止未经验证晋升。成熟RNA与MatMul直接复用。

main/tag、官方普通实现、ATen CUDA、cuDNN融合内核必须分别标记；未匹配冻结构建的官方版本不得冒充A0源码。完整保留外部Linear/Tanh、双层GRU、Attention、输出、Loss/反向、裁剪/Adam、采样、评估、早停、最佳恢复和生产接口。不重复恢复或已有CPU/原生诊断，不升级冻结软件栈，不新增设备授权。

每轮增加表：研发对象｜官方源码及版本｜已确认计算规范｜尚缺证据｜是否需要开发｜CANNBot实际成果。列明源码直接解决事项、取消的重复实验、成熟复用、真正阻塞项及独立收益；未知收益如实记录。

## GRU公共计算复用与ALSTM专项路线（2026-12-02，最新）

执行[runs/GRUReuse-20261202/PROGRAM_RULE.md](runs/GRUReuse-20261202/PROGRAM_RULE.md)。GRU主导公共RNA/Host/Stream/MatMul/门控/dX/dH/dW/db/BPTT/序列融合及性能进化；ALSTM暂停无新增专属证据的重复研发，不停止输入20→64/Tanh、Attention前反向、最后状态分支联合梯度、输出/优化器/预测的独立诊断。R1模型正确性、R2逐模块精度、R3整模14/14六位、R4精度保护性能成果按节点增量接收；不得将20/20组件PASS当模型或ALSTM达标。接收必须锁commit/源码及库SHA/版本接口/shape/转换归约/Golden/设备证据/限制，不动态引用GRU开发分支。

优先完成本地审核A-G后按批准阶段执行。现有FIFO140、完整qrun141均已完成，不重复申请240/900秒。最新研究候选不晋升，MSPEC07与唯一A0不变。新上传/编译/设备/更新/qrun/A100须具体文件身份及预算授权。模型诊断按官方Intake→Preflight→ScopeReducer→症状→Reviewer实际运行；项目安装/Skills发现不等同工作流完成。性能阶段须先有完整精度底座。

当前正式业务评分按原始字符串Decimal、ROUND_DOWN向零、保留符号及整数位，统计4/5/6/7/8；无浮点乘整截断、无HALF_EVEN。原值绝对/相对误差及连续位数仍保留，舍入日志用真实格式化区间，UNKNOWN不计PASS。ALSTM性能基准及现行全部约束必须联合核验，不以研究候选重定义基准。


## CANNBot专业研发主导及官方工作流强制执行（2026-12-02，最新）

执行用户最新[完整规范](../_handoff/CANNBOT_PROFESSIONAL_LEAD_RULE_20261202.md)，覆盖此前允许Codex自行承担CANNBot可覆盖研发与专业审核的规定。精度诊断、缩圈、根因及数值机制分析、硬件/API研究、组件选型、修复方案、核及有效反向改源、编译板测、专业代码审核、Profiling、性能策略、进化、世界模型与泛化评价由CANNBot实际主导完成。

Codex负责项目管理、官方文档核验、专业调用交接、证据与冻结标杆、身份/授权/FIFO、工程部署、完整qrun及独立业务/端到端验收；工程集成有专业能力覆盖时亦优先CANNBot。不能先设计全部实验或实现，再让专业Reviewer背书；不能以独立验收代替专业技术审核。

每个新插件任务先实际访问官网README、Quickstart、安装、示例、主流程及必要References，记录URL、日期、版本/commit、冻结安装版本、客户端、调用方式、依赖、实际能力、冻结差异及真实入口。在线失败如实登记，本地SKILL不替代在线核验；不擅自升级插件或CANN/Torch/torch-npu。完整Plugin可用时按完整工作流调用；单Skill足够时不启动无必要Plugin。严格区分源码、安装、发现Skills、加载Agent、实际调用、编译、设备及完整成果。

适用训练精度任务实际执行Intake→路由→Preflight→Scope Reducer→一个适用症状Agent→Reviewer，专业工作流负责症状、取证、根因等级和后续工具。E01/E02外标杆、E08受控重复门禁不省；优先复用历史，不默认全网dump。非PyTorch任务不能强塞神经训练诊断插件。客户端不支持时优先官方方式；经验证Codex桥必须披露限制，不冒充原生Claude hooks。替代专业开发需能力不足证据及审核，不能自行回到Codex独立研发。

本模型精度、性能、稳定性、正式底座、历史裁决及权限不变。LightGBM至少四位争取五位；XGBoost保持其现有成果，不套LightGBM放宽要求。新规范不增加上传、编译、设备、A100或qrun权限。共享950PR评估串行且不改guard；专业并行不能分离设备评估时设设备并行1。保留历史，不重跑已完成实验。
