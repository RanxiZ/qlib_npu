# 2026-12-02 官方源码优先补充

执行../../SourceFirst-20261202/RESEARCH_RULE.md（从runs/GRU-FullCompatibility-V1/cannbot_queue_fix解析，完整源码索引实际在runs/SourceFirst-20261202）。参见该目录source_map.md、official_manifest.json、frozen_post4_handler_contract.log。

本模块已具备官方源码级研发条件，不以GRU其他模块未知或完整A100内部累加未知作为前置阻塞。公开torch-npu v2.10.0 OpCommand.cpp::RunOpApiV2(230起)、OpParamMaker.cpp::CopyFunc(815起)和NPUStream.cpp::stream(bool)(838起)提供调度路径；已安装post4头提供实际签名。当前残余缺口具体为ExecuteParasOpApi::Copy(ExecuteParasOpApiV2)及释放契约与post4构建的绑定，不是RNA算术Golden不足。应先继续官方源码/冻结实现核验，避免再设计大量数值反推。

保留官方host修复实际源码、旧原始证据和CPU验证；未修改13文件payload、SHA或设备授权。数学Golden、成熟RNA设备参考、A100原生参考仍分开管理。当前待批集中回归应分别核查独立CPU dyadic Golden、正常异步执行及有效Loss梯度/Adam输入；不擅自增加实验。
