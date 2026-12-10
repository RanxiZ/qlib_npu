# 六模型指定URL与HiDeVLab连接规则（2026-12-02）

本规则按用户最新纠正执行，适用于GRU、ALSTM、Transformer、TCN、LightGBM、XGBoost。

- 官方文档通过用户指定URL、现有网页读取工具或命令行直接读取；已经有效核验部分直接继承，不重复访问，不为此启动Safari或其他GUI。
- HiDeVLab统一使用已验证SSH别名`openlibing-DevEnv-446572`，经exec_command执行。仍有效的持续SSH会话使用write_stdin(session_id)继续；session不可用时允许建立同目标新SSH命令会话，无需重新登录或接管VS Code。
- 连接检查使用`ssh -o BatchMode=yes -o ConnectTimeout=10 openlibing-DevEnv-446572 'hostname; pwd'`。失败必须记录实际命令、退出码、具体错误，再针对明确错误处理；不得凭其他未验证路径失败判定本别名不可用。
- 禁止通过Safari或其他GUI寻找远程终端，禁止重复研究已验证连接方式，不得把浏览器权限问题当作SSH连接问题。
- 不断开现有连接、不终止其他会话、不影响其他模型运行。
- 连接成功后按任务既有授权连续执行，不反复申请普通子步骤。本规则不新增上传、编译、设备、更新或qrun授权。
- A100与HiDeVLab禁止直接文件交换的既有约束保持；跨模型不能搬用精度验收结论。

指定官方入口：
https://github.com/hicann/cannbot
https://github.com/hicann/cannbot/blob/master/plugins-community/model-train-precision-diagnose/quickstart.md
https://github.com/hicann/cannbot-skills/blob/master/docs/feature-list.md
