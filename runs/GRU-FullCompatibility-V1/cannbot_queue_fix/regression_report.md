# 已批准13文件编译及FIFO135集中回归结果

全部13文件按regression_request原清单SHA上传，目标路径一致。冻结CPU预检104600位字、独立Golden、4负例/AST/host检查通过，torch2.10.0+cpu/torch-npu2.10.0.post4；CPU导入pytest通过、NPU未初始化。目标编译37秒退出0，新.so SHA ce8a8861e41a1fb31496b2e285aa11b087ef33cceb7d2a57cc585b2ca6e5d18e，新独立进程CPU加载通过；无旧缓存/旧库替代，原库保留。编译六条主机地址属性等警告保留完整日志。RNA device体逐字节不变。

FIFO135唯一任务87.9335698187秒、排队1.45715013705秒，退出1，tainted=false、timed_out=false，正常释放。原计划算子→固定U/真实Loss→两批更新；算子测试阶段worker接口失败，后续未执行，实际参数更新0。没有重试、A100或完整qrun。

20设备用例全在调用新库之前因cube_math_type=None setter TypeError失败。冻结官方安装源码证明setter要求Enum而非None；应保持默认并检查getter，不能将getter返回None解释为可写None。此次失败属于测试接线/配置，不能据此判定RNA host修复的计算或异步正确性。CPU预检遗漏了worker配置接口执行，应补入后续预检。pytest没有启用fail-fast，因此20用例重复报同一错误；门禁未进入任何后续阶段，在准备停止前pytest已自行结束，未向其他进程发送信号。

|项目|修复前|本次修复后|是否通过|
|---|---|---|---|
|目标编译|原库历史成功|37秒退出0，新库独立SHA|通过|
|host实际改源|直接rawlaunch|OpCommand异步入队/Tensor闭包/recordStream/guard|已编译，板验未完成|
|20设备用例|历史独立RNA4组通过但有FIFO131异步异常|20/20配置错误，RNA尚未调用|未通过|
|正常异步路径|异常|UNKNOWN|未验证|
|固定U输入/循环RMS|FIFO1310.0853525366/0|UNKNOWN/UNKNOWN|未执行|
|真实Loss及两批Adam|历史观测路径通过，未观测资格未恢复|未执行，0更新|未验证|
|完整关联精度及业务收益|未达完整要求|无新收益|UNKNOWN|

缺陷保持OPEN，当前不具备首次完整qrun依据。准确失败证据和官方setter契约已整理CANNBOT_FAILURE_FEEDBACK.md，下一次只需定向修复测试配置/预检；不重开发RNA计算、不盲目加同步、不更换精度模式。用户本轮批准名额已使用1/1，按要求停止。

交接：发布GRU-FullCompatibility-V1-FIFO135-BuildPass-HarnessFailure-20261202，对方回执待接收。本轮新接收TF-OfficialSource-First-Rule-20261202。复用冻结接口与失败门禁，未重跑RNA、原生诊断、A100或qrun。
