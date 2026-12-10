# ALSTM RNA 完整验证准备

已核验工程AGENTS、统一规则、原生分层报告、工单110、反向归档审计及跨模型新增事件。正式底座和历史源码不变。

## 决策
现有局部收益、15组有效梯度及两批Adam/RNG记录足以支持一次完整训练探索。没有证据表明必须先开发新反向算子。ALSTM内部G、双侧反向转换、累加、跨时间归约均仍UNKNOWN。GRU新Reg核仅编译及宿主加载，不直接移植。

## 实际原值
Loss A100 1.0192515843997432，NativeAct-V2 1.0192513069930393，RNA 1.0192516398054885；绝对误差2.774067039e-7 → 5.54057453e-8，连续一致均6位。
顶层H首点 A100 -0.012240026146173477，旧 -0.012239222414791584，新 -0.01224004290997982；绝对误差8.03731381893e-7 → 1.6763806343e-8，4 → 7位。
真实完整预测的跨端误差UNKNOWN；完整业务收益UNKNOWN。历史信号仍为5/4/5/4位。A100逐轮原值缺口不以舍入日志填补。

## 本轮产出及边界
隔离run.py仅改训练期L1投影，复用旧RNA模块；评估、预测、共同初态、种子、Adam、自然早停选模保留。run_fifo.sh限定950PR物理卡和共享队列，900秒硬停。源码摘要、原始MSE记录、22项原值离线评分均准备。评分不单独认证FIFO有效性。源码编译、shell语法和摘要本地核验；设备导入、部署和整训未执行。
CANNBot本轮实际源码/编译/板测为0；成熟实现已满足受测转换，无依据新增算子。官方插件检查未重复，必要时再核验Skills。

## 授权申请
仅一次950PR完整qrun，FIFO排队单列，任务硬停900秒；产物保留HiDeVLab，本地仅已有范围的运行日志、原值业务指标和指纹。无A100任务，无额外内部张量摘要回读。执行前核验实际部署路径、队列身份、冻结release及独占。预算非预期耗时，超时结果不作为完整验收。

## 交接
本轮发布 ALSTM-L1InputRNA-FullValidation-Prepared-20261201，待接收。接收并写回执：GRU-CANNBot-L1-dW-Reg-Build-20261201, GRU-RawValue-A100Direct-Policy-20261201, GRU-CANNBot-L1-dW-Reg-Source-20261201, GRU-OriginalValues-MinSix-20261201, TF-CANNBot07-v119-eval-ordered-cache-20261130, TF-CANNBot-Core-Backends-Actual-20261201, TF-CANNBot07-v119-strict-projection-20261130, TF-CANNBot06-v119-ex2-and-ub-20261130, TF-CANNBot08-v119-exact-last-token-20261130, TF-CANNBot08-v119-last-token-combined-eval-20261130, TF-CANNBot-Startup-Decoder-FirstQrun-20261201, TCN-V102-Epoch13-Step151-SubnormalWriteback-20261201, TCN-V102-E26-MSE-Prefix-Requests-20261201, TCN-V102-Epoch13-PreAdam-Probe-Stop-20261201, TCN-V102-A0-native-direct-qualified-20261201, TCN-V102-ordered-reuse-qrun-ready-20261130, TCN-V102-delivery-freeze-D1-20261130, TCN-CANNBot-Core-Development-Roles-20261201, TCN-V102-Epoch13-Step151-20261201。
实际复用：GRU范围隔离、Transformer/TCN有序提交和原值门禁方法。避免重复基础算子和前向诊断。对方对本事件回执尚未核实。
