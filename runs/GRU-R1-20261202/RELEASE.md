# GRU-R1限定公共组件释放

按用户P04-Q1批复向ALSTM释放共享源码及方法，具体不可变源码路径/SHA见release_manifest.json；不另改ALSTM代码，不中转A100或HiDeVLab张量。

可复用：CANNBot Host队列修复（RunOpApiV2、Tensor闭包、recordStream、worker guard）、RNA组件、正常fixedU全SHA桥、有效dW唯一边/detach原权重、初态Loss成熟参考、两批clip/Adam/RNG检查方法，以及实际官方诊断插件项目级安装与显式Codex角色适配。

边界：第二批同操作数参考缺口保留；全部历史异常唯一根因最多strong candidate；发布时完整自然训练尚未完成。ALSTM生产shape、真实上游及Attention联合反向必须独立验证。现有pack硬约束16000×64/16000×192，不能直接宣称支持任意shape。GRU两层20步/batch800不等同ALSTM所有配置。

这是GRU-R1，不是R2公共数值体系全面成熟，更不是R3完整业务精度达标。ALSTM应暂停重复GRU公共基础算子研发，优先独立Attention/联合反向诊断及成熟组件回接；该交接不授予设备权限。安装/诊断已有4/4 Skills及官方角色实际调用，Codex桥不等同原生Claude hooks或msProbe执行。
