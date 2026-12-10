# FIFO131 双路dW设备边界取证

## 执行

仅两文件按request SHA上传到批准目录。第一次CPU启动遇既有real_steps对cwd/native_bias的依赖，改从FIFO126目录启动后实际preflight通过，未改payload。FIFO131唯一一次设备任务24.5694594542秒，排队1.37792980298秒，退出0、无污染/超时、正常释放，参数更新0、Adam状态空、参数初始摘要不变。无A100、无qrun、无新增设备实验。

## 计算边界结果

|边界|输入dW误差|循环dW误差|存储关系|结论|
|---|---|---|---|---|
|独立A-E，延迟读回|首输入输出不符CPU精确Golden，后续相符|输出SHA符合CPU精确Golden，但设备reference比较false|两活跃输出区间不重叠；各轮释放后地址可复用|设备reference不可信，不把boolfalse直接当算子失败|
|逐次CPU读回受控对照|输出符合CPU精确Golden|输出符合CPU精确Golden，reference比较仍false|两路不重叠|观测改变时序，不能认定已修复|
|原始固定U|输入SHA与FIFO126错误值相同|循环SHA恰等于独立dyadic输入Golden，四点[2,0,0,0]|指针分别19792687742976/19792681451520，各49152字节，不重叠|出现跨计算内容污染，非两条记录同指针这一简单别名|
|保留引用固定U，返回值对成熟参考|RMS0.08535253662733808，max0.6975826621055603|RMS0，max0|输出指针分别19792698228736/19792691937280，不重叠|输入在返回边界已有差异|
|保留引用固定U，收集值对成熟参考|同上|RMS0|各自收集值与返回值同址、同SHA|该观测路径不是最终记录才拷错|
|观测真实Loss，返回/原始参数梯度对成熟参考|RMS0，max0|RMS0，max0|返回值与原始梯度归档snapshot不同址但SHA各自一致|本次受观测Loss路径两路正确|
|Adam待用梯度|与该路raw SHA一致，clip验证通过|与该路raw SHA一致，clip验证通过|参数梯度槽位及原始hook地址另存|十参数clip验证通过，step执行前截停|

两路输出有效范围均为各自storage[0,49152)，offset0、stride[64,1]。地址不重叠只能排除当时两活跃对象直接共享存储，不能排除任务延迟造成已释放地址被后续计算复用。探针未返回clone或新增全局同步。raw hook的clone仅为归档快照，所有计算仍返回原对象；保留源/上游/输出引用会改变生命周期，CPU读回会影响调度，结果已分组，不向未观测训练外推。

## 已确认的源码接入缺陷与尚未证明的唯一根因

官方RNA包装层l1_dw_rna_reg.asc第78行使用getCurrentNPUStream().stream(false)，随后直接rna_kernel<<<...>>>。未将裸launch通过OpCommand入torch-npu任务队列。冻结NPUStream.h第111行明确该重载是with out empty taskQ。官方ascendc-registry-invoke-template的torch_adapter.cpp第170-204行示例在stream(false)后通过OpCommand::RunOpApiV2入队；官方ascendc-tiling-design/references/index/index_add.md第318起说明生产者torch任务尚未下发时直接launch可读取未初始化/陈旧数据，并要求正确队列顺序。

因此确认的是RNA host包装层缺少与torch-npu延迟队列的顺序集成。这属于实际实现问题，不是TF32公式或普通浮点差异。它与首调用变化、观测敏感、无直接输出别名却出现跨计算陈旧内容相符。尚未修改/编译/设备复验，不能宣称此缺陷已证实为所有异常的唯一根因，也不能指定哪一条具体延迟任务覆盖哪一块存储。

独立probe的设备Golden同样不能盲目信任：循环输出SHA a83ce4...与CPU精确Golden[-4,-2]匹配，但torch.equal(device_gold)为false。这表明该次比较至少一侧异常，不能由boolfalse单独判定官方输出错误。完整SHA和准确稀疏坐标已写cpu_exact_golden.json。真实生产非dyadic输入仍应采用配对成熟RNA，但须在可信队列边界保存与独立核验，不能用CPU FP64替换A100兼容参考。

## 训练影响及分工

本次观测真实Loss的两路RNA、raw梯度、实际Adam输入通过各自成熟RNA比较；这是比“两个hash不同”更强的证据。但它是保留引用/随后读回的观测路径，不能为FIFO126及一般异步训练背书。未观测真实训练是否受影响仍UNKNOWN。FIFO126训练成果不能作为正式正确性资格。

Codex：完成限定部署、实际CPU预检、device边界对照、独立CPU exact Golden判读及官方host队列接入缺陷核查；需修正探针的Golden记录与判定，保留两侧参考SHA/稀疏值，不能只记录equal布尔值。CANNBot：本轮未改源码；接下来负责host launch队列/生命周期集成的定向修复，保持RNA转换主体、shape及GEMM规则不变。不以返回clone或全局设备同步作修复，不重写RNA核心。

下一步先将本报告和失败复现交官方FLASH工作流定向修复，并为原始无额外观测路径、交换顺序、保留结果、固定U及真实Loss配对准备独立验收；新增上传/构建/设备回归需对应权限，当前没有追加设备授权。不申请完整qrun。

GSPEC-16保持冻结。FullCompatibility-V1、FIFO125/126及旧官方库保留，未覆盖。

交接：发布GRU-FullCompatibility-V1-FIFO131-QueueBoundary-20261201，对方回执待接收。本轮新接收无。实际复用冻结FIFO126入口和官方队列接口资料，避免了额外设备、A100、完整qrun及无依据clone修复。
