**GRU专项审核稿，2026-12-02；仅本地核查，零新增上传、设备、更新及完整qrun。**

**A. 当前状态与保护登记**

正式底座仍是GSPEC-16，recorder `de447b0b0e1f415989dd434e26eaaba1`；唯一A100为`b4d9ae54eb4143b99a5f6449f3f05260`，seed20261123。实际source HEAD为`e05922d09c25376bd9ba56450f8c7b57f641eb88`。没有重置工程、修改正式源码或改变底座。`state.json`包含历史阶段、过期next及旧剩余次数，不能用它授予新实验或替代最新回执。

|核查项目|实际状态|证据及影响|
|---|---|---|
|FIFO135|编译37秒，退出0；20项均在RNA调用前因setter(None)失败|编译有效；不是算子数值失败，0更新|
|FIFO139入口纠正|保持未指定cube配置，未改其他枚举；正常/异常恢复预检通过|worker SHA90d18d884c7b1aa9bef9321f2f4df439a5b38e5c4fd2d5e1a300cd37672f641e|
|FIFO139设备回归|20/20，10原始异步+10受控读回，默认/独立stream|88保留输出，输入/循环各44；全张量摘要及值均匹配CPU独立Golden和成熟RNA；存活输出范围不重叠|
|FIFO139时间|181.5541816279292秒，用户已接受；排队1.3695824714秒|原始timed_out=true/task-9/queue124不改；结果独立保留；干净释放|
|固定U与真实训练|修复后UNKNOWN，FIFO139模型阶段无结果，0更新|FIFO131输入/循环dW RMS0.08535253662733808/0仍是未关闭历史异常|
|CANNBot实际交付|Host队列源码、Tensor闭包、recordStream、worker设备guard；已编译及独立板验|RNA设备计算体及Python包装不变，不重编译、不重开发RNA|
|当前权限|允许本地核查、形成审核方案；旧上传/设备额度均已使用|没有有效新增设备、A100或完整qrun授权；181.554接受不自动授予重试|

源码SHA：`c246571ade451f1b7b38d734aa9e0941a0acd6a719c44d210ba9ebbbbe59f2f0`。已编译库SHA：`ce8a8861e41a1fb31496b2e285aa11b087ef33cceb7d2a57cc585b2ca6e5d18e`；目标`/workspace/gru_alignment/fullcompat_queue_fix_20261201/build/libop_l1_dw_rna_reg.so`。CANNBot采用冻结接口`OpCommand::RunOpApiV2(..., false)`而非裸launch绕队列；捕获调用者设备和stream，闭包持有Tensor，worker使用设备guard并对四个存储recordStream。`stream(false)`本身仍可出现，关键是完整任务及生命周期契约，不能只靠替换一个stream参数判通过。

|当前有效对象|适用范围与资格|
|---|---|
|GSPEC-16|唯一正式底座；训练MixedProjection+成熟fused GRU，train_eval/valid/predict保留原D路径|
|FullCompatibility-V1|保留的组合研究候选：双层NativeAct-V2、GSPEC L0/输入投影策略、L1普通FP32循环投影、L1双路RNA唯一权重边；仅训练替换，未获完整资格|
|已修复RNA组件|独立异步/生命周期边界20项有效；尚待真实模型闭环，不能单独算完整候选|
|NativeAct-V2及成熟投影|作为有依据组件复用；历史独立完整训练路线关闭，不自动重跑|
|指令G-C1|文字定义为GSPEC+Host修复+RNA，窄于现有组合；不把两者冒认为同一消融。先闭环现有组合，若须分离机制，另列单变量G-C1请求|

八类保护成果逐项登记如下；14项完整原值表另见PROTECTED_METRICS.md，任何后续候选均逐项比较。

|保护类别|已核实登记|保护边界|
|---|---|---|
|1训练MSE|4位区间15/15|不冒充未舍入原值、最大误差或6至8位通过|
|2验证MSE|4位区间15/15|同上，缺原值记UNKNOWN|
|3自然总轮次|15|新候选自然早停，不能强制15轮|
|4自然最佳轮次|零基4|自然选择，不指定epoch4|
|5四信号|IC6；ICIR、Rank IC、Rank ICIR各5|逐项保护，不能只报总数|
|6 IC原值|A1000.029291602022519465；NPU0.02929148302590223|误差1.18996617235e-7，6位|
|7业务14项|4/5/6/7/8位=10/10/3/2/2|两个max_drawdown原值相等；尚有11项未达6位|
|8执行/性能|GSPEC完整退出0；261207预测、871日；368.52604887261987秒|单次完整成果不等于5次联合稳定性；历史资格不推广至新候选|

**B. 插件及客户端兼容核查**

官方来源为本机`Transformer_remigration/toolchain/upstream/cannbot`，官方仓库https://gitcode.com/cann/cannbot；vendor skills来源https://gitcode.com/cann/cannbot-skills。实际主仓commit `8f85393b0a1d3ffc547c28caa35a46a0298715f4`、skills `ac7e9c906b5b30a969f54e51f840ad94720864e6`，后者与主仓gitlink不一致，部署须记录实际consumer SHA。名称、版本及客户端清单由plugin_catalog.json逐文件记录。当前GRU实际`skills/list`无CANNBot项且无加载报错；这证明尚未在GRU目录启用，不否定既有隔离工作流的实际成功。现在没有安装或更改全局插件。

|插件/Skills|版本、安装/客户端事实|950PR与本轮职责|实际调用/输入→输出；限制|
|---|---|---|---|
|model-train-precision-diagnose|源码1.0.0；Codex/Claude清单，GRU未发现启用|主诊断入口，训练框架支持不等于冻结栈实测|隔离项目加载后由官方Primary执行Intake→Preflight→强制Scope Reducer→单症状→Reviewer；已有源、回执、Golden→case/final_report。不得跳角色或默认全网dump|
|ascendc-precision-debug / sync-audit / api-best-practices / regbase-best-practice / ut-develop|vendor源码存在；按skills commit及文件SHA冻结，非独立已装插件|对应数值、同步、API、RegBase、用例审计；具体950 API仍查冻结安装栈|由官方主导工作流按需加载；最小失败及官方契约→定位、必要改源、UT。Host问题先修Host|
|catlass-op-generator|0.1.0；Codex/Claude/Cursor清单，未在GRU启用|文档有950路径；CANN9.1具体组件尚无GRU板验|官方隔离项目入口，生产矩阵规格/舍入/Golden→选型、源码、Host、测试；先查ops-nn/CATLASS/Blaze，不保证所有RNA或累加契约可实现|
|ascendc-blaze-best-practice / tensor-api-best-practice|vendor源码存在|辅助矩阵组件与Tensor API选型|官方调用链加载，输入生产shape、dtype、layout、数值契约→成熟组件选择及约束，不单凭数学等价替换|
|ops-direct-invoke-flash|1.2.2；Codex/Claude；既有隔离官方任务已实跑|本GRU RNA与Host修复有源码、编译、20项板验|既有`launch_cannbot.sh ascendc exec ...`；可验证机制+Golden→实际源码和回执。延续修复须按官方恢复/回滚流程，不能将已完成任务重作全新任务|
|ops-direct-invoke|3.0.0；Codex/Claude清单，未在GRU启用|需要正式化时优先；950冻结编译能力逐任务核验|官方workflow/context/workspace入口，已验证机制→正式工程、Host、测试、文档；不是立即重开发现有RNA|
|ascendc-port-orchestrator / backward-gen|0.1.4；实际文档支持Claude Code/OpenCode，未见Codex完整入口|目标arch35/950明确；完整编排还需bubblewrap等依赖|支持客户端运行官方`ascendc-backward-gen`；可微规格+真实上游+独立Golden→反向源码及验证；无客户端时记录阻塞或只用官方底层Skill，不宣称完整插件成功|
|tilelang-op-orchestrator|1.2.0；Codex/Claude清单|文档区分950/910；GRU冻结栈尚未板验|确有序列/融合需求才调用；全序列规格及BPTT→融合实现及设备证明；不能作为当前闭环前置|
|ops-registry-invoke|源码有Codex/OpenCode/Claude/Pi入口；顶层版本UNKNOWN|文档910B及以后，950接入仍需实测|官方Skill/init，明确算子及框架契约→标准工程/注册/UT；a2-a3子插件1.0.0不能冒充顶层或950版本；首次依赖下载须另核权限|
|ops-profiling|vendor Skill存在，非单独已验证插件|精度达标后热点分析|已冻结数值底座+生产任务→Host/NPU时间线、调用量、热点；不混入正式计时|
|ops-perf-optimize|4.1.0；Codex/Claude；既有perf项目有加载证据|GRU新精度底座尚未优化|既有`launch_cannbot.sh ascendc-perf ...`，正式热点/基线→变体、板测、比较报告；未获设备权限不执行|
|ascendc-ops-perf-evolution|1.0.1；原生清单为Claude，无官方init codex目标|Transformer已验证显式Codex工具桥8/8及synthetic状态自检；非真实进化成功|可复用独立consumer桥，必须显式执行官方hooks/状态/知识校验；生产热点→2轮×2变体、逐轮原始证据。GRU未装/未跑，不能把他模工具成果写成GRU性能收益|

环境不升级：950PR Python3.12.13/Torch2.10.0+cpu/torch-npu2.10.0.post4/CANN9.1.0。A100 NVIDIA Torch2.10.0a0+b4e4ee81d3.nv25.12/CUDA13.1/cuDNN91700，公开PyTorch v2.10.0源码不能等同冻结定制构建。所有客户端支持仅取官方清单/文档；运行正确性按实际回执分层。

**C. 精度缺口及证据等级**

沿用A源码明确、B框架明确而下层实现、C官方规范加原生证据足够、D关键机制未知、E满足当前需求无需继续；同一模块不同环节可不同级。

|对象|事实/等级|未关闭问题及最合适插件|局部→完整目标|
|---|---|---|---|
|Host入队与生命周期|原包装绕框架队列的契约缺陷A；已改源，独立20项E|模型固定U/真实Loss仍UNKNOWN；diagnose+API/sync审计，失败再官方定向改源|原始与保留观测均正确，返回/槽位无覆盖→真实RNA唯一参与更新|
|L1双路RNA dW|转换有原生见证C；实现与成熟RNA独立88输出一致E|RNA参考不等于全A100 dW；catlass/正式invoke只修实际剩余机制|同操作数分别比两路成熟RNA及独立Golden→真实Loss梯度、clip、Adam收益|
|NativeAct-V2门控|有实际原生依据C、已有成熟候选|完整业务收益未证明；E01+precision-debug必要时调用|真实双层20步序列及prediction/Loss→逐轮MSE及14指标|
|输入/循环投影、dX/dH|ATen/框架B；L1部分有证据C|L0转换规则、cuDNN内部累加尚D；catlass+成熟ops-nn/Blaze优先|生产shape及真实上游，first difference缩圈→完整前反向收益|
|BPTT与bias归约|数学及Autograd A/B|完整A100分区/归约规范D；不能盲推；backward-gen+正式invoke|跨步贡献完整、参数映射正确→不改reset-after或双bias语义|
|值裁剪/Adam/Linear/Loss|成熟实现及调用链A/B|当前没有整体替换依据；更新异常不能强套E02|同参数/梯度/状态核查m/v、clip3、step→自然轨迹；只有真实影响才开发|
|评估/验证/生产预测|GSPEC已冻结路径E|训练修复不可自动推广；无需现在替换|保留原路径并用完整qrun检验自然选优、预测/回测|
|完整业务|当前14项仅3项6位；其余11项缺口已确认|无修复后完整qrun，整体收益UNKNOWN；diagnose缩圈后最小必要组件|保护已达标项，14/14≥6位，进一步7/8；不要求所有中间张量零误差|

**D. 可执行实验矩阵与分流**

下列预算均为审核建议，非已获授权。排队不计设备硬停；950PR始终共享FIFO独占。只有核准具体文件SHA/目标及任务后才上传；沿用既有正常远程命令入口，不另建SSH、GUI或环境。

|编号|目标/前置|实际执行及插件|新增预算：设备/更新/qrun/A100|判定与分流|
|---|---|---|---|---|
|P01-R|纠正FIFO135|复用FIFO13920/20、88输出及新库，无重跑|0/0/0/0，已完成|独立Host回归PASS；模型资格UNKNOWN|
|P01-M|仅补模型闭环；先身份及实际CPU导入预检|现有model_evidence_only.py固定U原路径/观测路径、真实Loss停Adam前；通过后model_regression.py最多两批真实更新|一次90秒/≤2/0/0；编译0|任何失败立即停更新；raw异常或仅观测通过均FAIL；无产物/预算不足UNKNOWN，不自动重试|
|P02-I|专业诊断，先验证官方项目加载|已有源/Golden/回执→Primary/Scope Reducer/单症状/Reviewer；不默认采集新tensor|本地1case，NPU0/更新0/qrun0/A1000|完成实际case/Reviewer才算插件工作流执行；加载失败先修工具；当前仅审核，不启动角色|
|P02-L|仅当M失败且I准确列出证据缺口|按已定位边界一次单变量局部采集；Host故障不转核函数；E08需受控重复，E02需forward对齐|拟一次≤120秒/0/0/0；须另批具体入口|定位闭环→P03；无信息增益→修假设，不泛化搜索|
|P03-K|必要组件局部输入成熟|官方成熟组件选型、CANNBot改源/编译/UT，Codex独立Golden复核；每轮仅一个已证实机制|预拟编译≤80秒+板测≤180秒/0/0/0，每任务重新核定|独立原值与正常路径通过→回接；失败反馈官方定向修复；不重做正确RNA主体|
|P04-Q1|M通过、修改范围局部准入完整，P02审计完成或无新机制缺口|保留现有完整候选，原Qlib自然训练/最佳保存恢复/预测/回测；记录14原值及逐轮MSE|拟一次完整qrun≤900秒/自然训练/1/0；单独申请|全部保护+14/14六位→P05；有实质改善但未达标→P02首差异；退化→隔离保留，不替换GSPEC|
|P05-F|14/14六位且真实执行有效|冻结独立精度底座、源码/二进制/环境/Golden/原值/自然轮次|本地冻结0/0/0/0|保护已得7/8位；尚有性能缺口也可冻结研究精度底座|
|P06-H|精度冻结且正式性能未满足|ops-profiling+torch_npu.profiler/msprof，按实际栈可用工具定位Host/数据/内核|拟一次≤180秒/按批准截段/0/0|有真实热点→P06-E；若已达性能无需强制进化|
|P06-E|热点及官方工具契约确认|CANNBot perf-evolution2轮×2变体，必要CATLASS/RegBase；CPU编译可并行，设备串行|4变体；建议每次板测≤120秒，编译逐项核定；更新/qrun0/A1000|数值不退化且有效加速才晋级；4变体上限，不自动加轮|
|P06-J|精度、性能候选合格|正式5次NPU独立完整自然训练，中位数计时；核查A100已有5次稳定性证据|拟5完整qrun，每次≤900秒；A100新增0|不足A100稳定性只报告缺口另请授权；任一有效运行不达精度/稳定性不得正式通过|

P01-M已有待审文件：`model_only_followup/model_evidence_only.py`，SHA`6e46e711326f9cdc0c7ef98c074a6b9a0437cf37d16504f9ecdae3e26469a5bd`，仅上传到`/workspace/gru_alignment/fullcompat_queue_fix_20261201/model_evidence_only.py`，复用现有`model_regression.py`及新库；详细请求仍为pending_authorization。90秒依据FIFO126/131各约24秒模型任务加余量估算，非保证。20项已测初始化耗时168.64秒，不再混入此预算。

P01-M输出：固定U两路实际RMS/max、完整双层序列及预测/Loss、返回/存储/参数槽位、两路同操作数成熟RNA误差；两批10组raw/clip/m/v/param指纹和统计、step1/2、RNG、实际耗时。已有baseline_two_steps只有hash等摘要，故指纹不同处的全张量基线误差UNKNOWN，不重新跑未改基线填表。A100只有归档实际覆盖坐标可直接比较，不能把同设备改善称为全A100改善。

准入限制也需公开：该现成模型入口包含历史审计快照，h.step在整步边界有计时同步；这些已有观测不可当作新增修复，也不证明全无观测的模型调度。正常异步算子路径已有20项证据，但若模型仅在观测路径通过，则缺陷不能关闭。现成入口未输出全部nonzero比例/ULP及全张量基线MAE；后续确需这些统计时，仅在已有数据上离线计算，缺数据记UNKNOWN；若改变采集入口需新SHA、限定上传，不能静默扩展本请求。

E01要求已有外部标杆且重复稳定；E02要求forward已对齐后反向首差异，目前不能预设E02适用。E08仅在控制随机性及执行契约后仍不一致时使用。参数更新异常属于该插件未覆盖症状，应记录unsupported并使用真实框架源码及定向检查，不伪装为其已支持诊断。

**E. 完整精度修复路线**

先完成已具依据的组合及Host缺陷闭环，不重启RNA转换、HF32开关或已关闭的bias/FMA/归约/分批组合搜索。保留NativeAct-V2、成熟投影、唯一RNA权重边，其依据是已有原生证据及实际回接，不是叠加所有历史候选。完整训练、评估、验证及预测严格区分作用域。

官方源码优先：冻结YAML和实际module/class→Qlib初始化/数据/RNG→PyTorch ATen/Autograd/GRU→实际NVIDIA/cuDNN规范及既有原生证据→torch-npu/CANN成熟实现。数学Golden、成熟设备参考及A100原生Golden分层。源足以建立参考就不新增A100实验；cuDNN私有树未知不阻塞已成熟模块。

Codex提交16项研发输入（目标、根因/差异、数学和数值规格、dtype/shape/stride/layout/transpose、真实输入及真实上游、A100有效Golden、NPU对照、保护/允许改源范围、局部/模型条件、预算）；CANNBot做组件选型、技术方案、实质改源、Host/Autograd、必要编译/板测/迭代。Codex独立核对实际加载SHA、真实前向/有效反向、clip/Adam及自然业务结果。

G-C2只增加已验证矩阵/梯度修复；G-C3只增加已验证门控/BPTT/归约/更新机制；G-C4只在跨步关联无法局部解决，或精度达标后实际Host/Python循环瓶颈成立时研发。其目标双层20步reset-after全序列及完整BPTT，但不是G-C1至3的强制前置。单实现失败不永久关闭有证据的机制；无新证据不重启关闭候选。

**F. 后续性能进化与验收**

精度底座达到14/14≥6位后独立冻结，不覆盖GSPEC。性能分析单独运行，不将dump/profiler/调试同步计入正式端到端时间。按实际热点区分数据加载、Host队列、同步、输入/循环投影、激活、BPTT、dW/dX/dH、归约、Adam、推理及回测；框架热点用框架方法，内核热点才进化。

Matmul/dW用CATLASS及Perf Evolution，门控用RegBase及必要融合；BPTT用数据复用/分块/流水线；确有依据时序列化设备执行或图模式。每个改变累加顺序、归约树、融合或舍入的变体重新核对数值契约，插件默认精度门槛不能替代项目业务6至8位。

正式B=`377.617`秒；GSPEC实测368.52604887261987秒不能重定义B。协议目标415.379秒、硬门槛453.141秒，另有更严格A100/NPU≥1.3。以当前唯一A100单次502.40855559008196秒推算1.3对应NPU≤386.4681196846784秒，此为单次参考换算，不冒充5次中位数验收。正式阶段按有效运行中位数和冻结更严格协议判定。研究版本允许暂慢但不能静默延长单次预算；最终交付必须同时过精度、性能、稳定性、实际路径与复现。

**G. 风险、未知及审核边界**

1. 当前Host源码契约及独立异步回归有效，不代表FIFO131全部异常已经闭环；固定U和真实Loss模型结果仍缺。若只有观测路径正确，不得关闭。
2. 主仓/skills commit不同；诊断等源码存在而GRU未加载。必须以实际工作目录skills/list、角色、状态和原始输出确认，不能用手工模拟宣称完整插件调用。反向编排原生Codex支持未证；Perf Evolution已有显式桥但无真实GRU进化证明。
3. A100 frozen NVIDIA Torch与公共release不等同；完整cuDNN累加、L0转换及归约机制部分D级。仅对能改变设计的必要未知补证，新增A100必须单独说明问题、旧证据不足及最小脚本并获授权。
4. 950PR/CANN9.1组件可能不支持所需舍入、累加或layout，不能仅凭文档架构支持断言数值兼容；CPU Autograd只能证明数学及接线，不能替代设备/A100证据。
5. 旧GSPEC两批hash不能还原全张量差异；旧MSE格式化日志不能还原逐轮原值。缺项标UNKNOWN，不伪造原值、非零比例或ULP。
6. 当前模型研究包含审计快照/读回/整步同步，对调度及性能有影响；不新增无依据clone、全局同步或强制串行来修复。不把审计耗时或两步耗时称为正式性能。
7. 本次仅完成计划。P01-M一次90秒、单文件上传与最多2更新需新授权；其他表中设备/编译/qrun预算为后续独立请求，不包含在90秒内。扩大文件、改正式底座、A100或新qrun必须重新审批；不得自动沿用FIFO135/139已用额度。
8. 完整qrun尚不具备立即执行依据；M模型正确性门禁通过、明确研究组合及局部准入后即可申请，不要求全部局部零误差或先达1.3倍性能。若普通候选失败但仍在批准分支与预算内则连续定位，不因失败停止全部研发。

**本轮交接与复用**

接收ALSTM-FullCompatibility-V1-FIFO140-CleanPass-20261202，复核其board_result.md：复用唯一梯度边及返回/槽位检查方法，不移用其15梯度、26秒或精度作为GRU结果。接收TF-Evolution-1.0.1-Codex-ToolBridge-20261202，复核SETUP_RESULT.md：部分采用隔离consumer/显式校验桥，省去从零猜测客户端；不移用生产进化资格。保留FIFO126/131/135/139原始裁决。

发布本专项审核事件，分别写GRU自己的接收回执。事件发布与对方回执是本地通信，不扩大任何远程权限。详见handoff_status.json。
