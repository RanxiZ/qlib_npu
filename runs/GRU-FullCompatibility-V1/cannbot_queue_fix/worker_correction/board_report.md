# FIFO139纠正回归：20用例通过，模型阶段预算硬停

唯一worker SHA90d18d884c7b1aa9bef9321f2f4df439a5b38e5c4fd2d5e1a300cd37672f641e已按授权上传并保留原worker.fifo135.py。目标完整worker --preflight正常/异常恢复均通过、NPU未初始化；FIFO内再次轻量预检通过。未向cube setter写None，未设置其他枚举。复用库SHA ce8a8861e41a1fb31496b2e285aa11b087ef33cceb7d2a57cc585b2ca6e5d18e，Host源码SHA c246571ade451f1b7b38d734aa9e0941a0acd6a719c44d210ba9ebbbbe59f2f0，未编译、未改计算主体。

FIFO139按首例→19项fail-fast顺序，首例1 passed/11.13秒；后19 passed、3 deselected/157.51秒。20项输出记录逐项复核：新库/源码身份正确，每路output、cpu_exact、device_mature三个摘要字典完全相同。正常异步无逐次CPU读回10项、受控逐次读回10项；覆盖首次、独立两路、连续、交换、保留输出及临时对象压力、默认/独立stream；pytest还验证dense pack全形状CPU位字参考及保留输出不重叠。故正常异步路径确实通过，未用受观测正确代替正常路径。

随后STAGE_OPERATOR20_PASS、STAGE_EVIDENCE_BEGIN已记录；模型入口仅完成preflight输出，没有original_u或boundary结果。180秒硬停触发，实际守卫任务耗时181.554181628秒、queue1.36958247144秒，task -9、queue124、timed_out=true、tainted=false，正常释放且无残留设备PID。没有额外延长、重跑或编译；真实参数更新0。

|验证项目|修复前|修复后|是否通过|
|---|---|---|---|
|worker精度入口|FIFO13520项均setter异常|实际worker预检及设备入口正常|通过|
|复用新库身份|FIFO135编译成功|20项均记录相同新库完整SHA|通过|
|独立20项|未调用RNA|20/20通过，两侧参考及独立Golden一致|通过|
|正常异步/交换/生命周期|FIFO131存在异常|10正常读回延迟用例及10受控读回通过|算子级通过|
|固定U输入/循环RMS|FIFO1310.0853525366/0|UNKNOWN/UNKNOWN|预算硬停前未产出|
|真实Loss及两次Adam|历史待复核|未执行，0更新|未验证|
|完整候选精度/端到端性能|未达完整验收|无新增业务或性能资格|UNKNOWN|

CANNBot真实源码贡献为原OpCommand异步入队、Tensor闭包、allocator recordStream及worker设备guard；本轮Codex修正项目测试入口/恢复逻辑并独立核对20项原值摘要，无算子源码修改。不能据算子20通过直接恢复FIFO126/131模型正确性资格。当前完整Host模型接入缺陷保持OPEN、完整qrun不具备依据。

实际预算教训：原先未有20次真实初始化计时，独立worker导入和NPU初始化耗时远超仅报错退出的FIFO135，20项168.64秒已基本耗尽总预算。此为预算估计不足，不能通过自动延长或降低覆盖处理。后续仅补模型阶段，20项和CPU/RNA研究不重复。

GSPEC-16、FIFO126/131/135和已验证20项证据分别冻结保存。

Handoff: published GRU-FullCompatibility-V1-FIFO139-Operator20Pass-ModelTimeout-20261202; receivers pending. Received ALSTM-OfficialSourceFirst-Callchain-20261202, TF-RawA-Combined-Research-Promotion-20261202. Reused compiled binary and Golden; do not repeat the20 completed cases.
