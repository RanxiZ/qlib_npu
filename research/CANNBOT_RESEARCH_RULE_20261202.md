# 全模型CANNBot专业研发主导及官方工作流强制执行规范

## 1. 适用范围及优先级

本规范适用于：

- GRU
- ALSTM
- Transformer
- TCN
- LightGBM
- XGBoost

本规范为上述项目后续精度对齐、算子开发及性能优化的最高优先级研发分工要求。

此前Prompt中所有允许Codex自行完成CANNBot能够覆盖的研发任务的规定，自本次调整起取消。

各模型已经确定的精度、性能、稳定性、资源授权和正式底座保护要求保持不变。

## 2. CANNBot强制优先原则

凡CANNBot现有Plugin、Agent、Subagent或Skill能够完成的工作，必须由CANNBot实际主导并完成，严禁Codex自行执行或替代。

包括但不限于：

- Ascend硬件能力研究。
- CANN官方API及成熟算子研究。
- 训练及推理精度诊断。
- 精度问题缩圈及根因定位。
- 数值计算机制分析。
- 精度修复技术方案设计。
- 成熟算子及计算组件选型。
- 算子架构设计。
- Ascend C、CATLASS、Blaze、RegBase、TileLang及Triton算子研发。
- 正向及有效反向算子研发。
- 核函数源码生成及修改。
- Tiling、数据布局、硬件映射及流水线设计。
- 算子编译、板测、精度调试及专业代码审核。
- NPU性能Profiling。
- 算子性能瓶颈分析。
- 性能优化策略制定。
- 多轮性能进化。
- 世界模型维护。
- 泛化测试及专业研发结果评价。

Codex不得自行完成上述工作后，仅以CANNBot的名称标注研发成果。

不得将CANNBot降级为文档搜索工具、方案建议工具、辅助代码生成工具或事后Reviewer。

## 3. 使用前必须访问官方文档

每次启动一个新的CANNBot插件任务前，必须首先访问实际官方网址，读取对应的：

- 官方README。
- Quickstart。
- 安装指南。
- 使用示例。
- 主工作流。
- 必要的References。
- 支持的客户端、SoC和软件版本。
- 实际输入要求。
- 输出产物。
- 执行边界。

官方入口：

https://github.com/hicann/cannbot

https://gitcode.com/cann/cannbot

https://github.com/hicann/cannbot-skills

https://github.com/hicann/cannbot-skills/blob/master/docs/feature-list.md

训练精度诊断：

https://github.com/hicann/cannbot/blob/master/plugins-community/model-train-precision-diagnose/quickstart.md

矩阵算子研发：

https://github.com/hicann/cannbot/blob/master/plugins-official/catlass-op-generator/quickstart.md

快速算子研发：

https://github.com/hicann/cannbot/blob/master/plugins-official/ops-direct-invoke-flash/quickstart.md

反向及跨代际算子研发：

https://github.com/hicann/cannbot/blob/master/plugins-community/ascendc-port-orchestrator/quickstart.md

算子性能进化：

https://github.com/hicann/cannbot/blob/master/plugins-community/ascendc-ops-perf-evolution/quickstart.md

其他插件必须通过官方插件清单找到当前真实入口。

如插件已经迁移、改名或文档路径失效，必须重新查找官方现行入口，不得凭历史路径猜测。

每次调用前形成官方文档核验记录，至少包含：

1. 实际访问URL。
2. 文档核验日期。
3. 文档版本或Commit。
4. 当前项目实际安装版本。
5. 官方支持客户端。
6. 官方调用方式。
7. 所需依赖。
8. 本次使用的实际能力。
9. 官方文档与冻结版本的差异。
10. 实际执行入口。

不能只读取本地SKILL.md代替官方使用方法核查。

不能因为官网出现新版本，就未经授权升级冻结CANN、Torch、torch_npu或插件版本。

如在线文档暂时不可访问，明确报告阻塞；不得声称已完成在线核验。

## 4. 按官方完整工作流实际调用

必须根据官方文档选择最合适的Plugin、Agent或Skill。

如果任务存在完整Plugin工作流，优先调用完整Plugin，不得擅自将其拆成若干脚本并由Codex手工编排替代。

如果任务本身只需某个专业Skill，则直接调用该Skill，不强制启动无必要的完整Plugin。

如果官方提供专业Agent或Subagent，必须按实际支持方式调用其角色与工作流。

允许Codex作为CANNBot宿主，但不得将普通Codex会话中的自主研发冒认为CANNBot专业Agent执行。

明确区分：

- 已取得插件源码。
- 已安装插件。
- 已发现Skills。
- 已加载Agent。
- 已实际调用专业工作流。
- 已完成真实编译。
- 已完成真实设备验证。
- 已取得完整研发成果。

不得将前一状态冒认为后一状态。

## 5. 专业任务自动路由

收到新研发任务时，先通过官方Plugin及Skills清单检查是否存在适合的专业能力。

优先采用以下路由：

训练精度问题：

model-train-precision-diagnose。

已有Ascend C算子精度问题：

ascendc-precision-debug及实际适用的专业调试Skills。

矩阵计算机制：

catlass-op-generator及实际适用的Blaze、Tensor API相关Skills。

简单或特殊数值机制研发：

ops-direct-invoke-flash。

正式Ascend C算子研发：

ops-direct-invoke。

有效反向算子研发：

ascendc-port-orchestrator及ascendc-backward-gen。

复杂TileLang及Triton算子研发：

对应官方专业生成及优化插件。

推理精度问题：

实际适用的model-infer-precision-debug等官方能力。

性能分析：

ops-profiling及其他实际适用的CANNBot专业性能Skills。

常规算子性能优化：

ops-perf-optimize。

深度多轮算子性能进化：

ascendc-ops-perf-evolution。

上述为优先调查路由，最终由官方实际能力和CANNBot专业工作流决定。

不得未经能力核验强制将非适用任务交给某个插件。

## 6. 精度诊断工作流

对于适用的神经网络训练精度问题，必须实际执行model-train-precision-diagnose官方工作流。

按照官方规定完成：

Intake → 症状路由 → Preflight → Scope Reducer → 对应症状Agent → Reviewer。

由CANNBot负责选择症状、缩小范围、制定必要取证方案及确认根因等级。

E01/E02必须具备可比较的外部标杆。

E08必须具有受控重复运行证据。

不得无条件执行全部症状Agent或全模型逐步、逐算子Dump。

必须优先复用已有真实证据。

由CANNBot根据诊断结果决定实际需要的下一项验证和修复工具。

Codex不得提前认定根因、预设替代算子实现或自行设计全部诊断实验后再交CANNBot复核。

对已有充分证据的真实计算机制差异，不得重复无必要诊断，应由CANNBot直接推进修复。

## 7. 精度修复必须由CANNBot完成

精度诊断完成后，必须形成专业修复闭环。

由CANNBot：

1. 确定实际修复目标。
2. 研究成熟计算组件。
3. 选择最合适的专业插件。
4. 制定具体计算规格。
5. 设计真实前反向实现。
6. 生成或修改实际源码。
7. 编译及设备验证。
8. 进行专业Reviewer复核。
9. 交付可回接完整模型的实现。

不得只完成诊断报告，然后由Codex接管算子开发。

不得因为一个实现候选失败，就放弃整个已证实存在差异的计算机制。

必须使用真实操作数及真实上游梯度验证前向和有效反向。

数学正确、CPU Golden通过及梯度有限，不能直接替代实际A100数值验证。

## 8. 性能优化必须采用CANNBot专业进化模式

所有适合CANNBot的性能分析和性能优化任务，由CANNBot主导完成。

Codex仅提供实际模型入口、历史性能证据、源文件身份、授权及资源约束。

CANNBot负责真实性能热点分析、优化对象选择及具体进化策略。

使用ascendc-ops-perf-evolution前，必须实际阅读官方Quickstart。

按照官方交互方式直接调用。

### 场景一：Ops仓库算子

对实际Ops仓算子进行进化优化，npu=实际分配设备，算子名称为实际热点名称，算子路径为实际源码目录，目标加速比2x，进化轮数3，并行数5。

由CANNBot调度ops-evo。

### 场景二：已有基线内核

对真实基线内核进行进化优化，npu=实际分配设备，基线内核路径为实际目录，目标加速比3x，进化轮数3，并行数5。

由CANNBot调度lingxi-evo。

上述配置为默认建议，不是必须达到的加速承诺，也不是自动设备授权。

由CANNBot完成真实性能基线、世界模型初始化、策略选择、变体生成、构建评估、证据积累、最优方案选择及泛化验证。

不得由Codex预先规定所有候选的Tiling、归约、流水线或内存布局。

不得由Codex手工编写性能变体冒充专业进化候选。

对当前不适合Ascend C性能进化的Triton、TileLang、框架及其他热点，优先检查CANNBot是否具有适用的其他专业能力。

## 9. 插件不支持Codex时的处理

如果完整CANNBot插件工作流不支持当前Codex客户端：

优先采用官方明确支持的Claude Code、OpenCode或其他客户端。

如果已经存在经过验证的Codex适配桥，可以使用，但必须准确披露其实际能力及限制。

不得将适配桥冒认为官方原生客户端支持。

不得因为无法完整运行专业插件，就擅自恢复Codex独立研发方式。

只有在完成官方能力核查，并明确证明CANNBot无法覆盖某项实际任务时，才允许提出替代方案。

替代方案必须经过审核。

## 10. Codex允许承担的职责

Codex负责：

- 项目管理。
- 官方文档核验。
- 专业插件启动及任务交接。
- 已有原始证据整理。
- 冻结A100及NPU标杆管理。
- 实验身份及版本管理。
- 共享FIFO及设备授权管理。
- 工程部署。
- 模型集成中不属于CANNBot能力范围的部分。
- 完整qrun运行。
- 正式业务指标独立评分。
- 端到端性能独立验收。
- 版本回退及最终交付。

即使属于工程集成，若CANNBot已有专业插件能够完成对应任务，也必须优先使用CANNBot。

Codex可以检查插件交付是否满足批准范围及验收契约，但不得替代专业Reviewer完成算子级技术审核。

## 11. 共享设备及资源管理

继续遵守各模型当前实际FIFO及设备独占规定。

允许多个专业Agent并行进行策略研究、源码生成及隔离构建。

同一张共享950PR的真实设备评估必须串行。

如果插件并行参数不能将源码生成与设备评估分离，则使用已验证的合法适配方式，或者将实际并行数设为1。

不得修改、关闭或绕过共享设备守卫。

在已批准的整体任务范围内，允许CANNBot连续开展专业研发，不对普通子步骤反复申请。

新增上传、编译、设备额度及完整qrun必须遵守实际授权。

## 12. 必须保留真实执行证据

每项任务必须登记：

- 官方文档URL。
- 实际插件及版本。
- 专业Agent或Skill。
- 真实调用入口。
- 输入规格。
- 实际工作流状态。
- 真实产物路径。
- 源码修改记录。
- 编译及设备回执。
- 专业Reviewer结论。
- 已知限制。
- 后续研发决策。

性能进化还应保留真实state、world model、各轮候选、评估结果及最终报告。

禁止伪造插件调用、诊断报告、世界模型、研发轮次、候选源码或设备结果。

## 13. 各模型原有研发目标保持独立

GRU、ALSTM、Transformer、TCN：

保持各自冻结的六位以上业务精度及正式性能验收要求。

LightGBM：

全部业务指标至少4位一致，争取5位一致，在满足精度和稳定性前提下最大化端到端性能。

XGBoost：

保持用户指定现有精度对齐版本的实际精度成果，不自动套用LightGBM放宽后的精度门槛。

跨模型允许共享CANNBot调用方法、专业工具、成熟计算组件及工程经验，但不能直接共享精度和性能验收结论。

## 14. 立即执行方式

将本规范写入各项目长期研发约束及AGENTS.md。

检查当前所有未完成研发任务。

逐项确定：

- 原任务负责人。
- 对应CANNBot专业能力。
- 官方文档入口。
- 需要实际调用的Plugin、Agent或Skill。
- 当前真实执行状态。
- 是否存在Codex替代CANNBot的情况。
- 后续需要调整的执行方式。

立即停止尚未授权的Codex独立专业算子研发。

保留所有历史真实成果，不因本次职责调整重新执行已经完成的实验。

以后所有CANNBot可覆盖的研发任务，必须由CANNBot实际主导和完成。

本规范不授予新的设备、编译、上传或完整训练权限。