# 正式截断规则重新验收

唯一正式规则：Decimal ROUND_DOWN，向零截断；符号、整数与前N位小数一致。旧ROUND_HALF_EVEN结果仅历史。冻结A0原值不变，无新模型运行。

|完整记录|范围|全部4–8|模型4–8|信号4–8|回测4–8|第一阶段|秒|
|---|---|---|---|---|---|---|---:|
|A100 第一层 CUDA FP64|A100 诊断; verified|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|None|
|B-NPU 权重 CPU FP64|固定权重; verified|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|None|
|C-Pilot|independent_complete|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|FAIL|378.44480274710804|
|C-Pilot NPU 复现|独立训练; verified|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|368.2034593457356|
|ISPEC-B|fixed_weight_full_inference_not_independent_training|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|1.1797552490606904|
|MSPEC-06C|fixed_weight_full_inference_not_independent_training|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|0.0799547266215086|
|MSPEC-07|independent_complete_seed20261123|16/11/8/8/8|8/3/0/0/0|4/2/0/0/0|4/1/0/0/0|FAIL|346.14|
|MSPEC-08C|fixed_weight_full_inference_not_independent_training|16/11/8/8/8|8/3/0/0/0|4/2/0/0/0|4/1/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|0.07585978135466576|
|MSPEC-09|independent_complete_seed20261123|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|FAIL|352.68|
|MSPEC-15|fixed_weight_full_inference_not_independent_training|16/11/8/8/8|8/3/0/0/0|4/2/0/0/0|4/1/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|0.07140164729207754|
|MSPEC-17|independent_complete_seed20261123|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|FAIL|413.74|
|TSPEC-02|independent_complete_seed20261123|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|FAIL|326.32|
|candidate01|independent_complete|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|FAIL|349.02970569673926|
|lower_full|fixed_weight_full_inference_not_independent_training|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|4.572326689958572|
|run10|independent_complete|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|FAIL|348.07851370517164|
|原生设备路径 / B-NPU run01|独立训练; verified|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|357.96987027395517|
|原生设备路径 / B-NPU run02|独立训练; verified|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|467.21530514769256|
|原生设备路径 / B-NPU run04|独立训练; verified|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|351.4382919911295|
|原生设备路径 / B-NPU run05|独立训练; verified|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|346.39742291904986|
|原生设备路径 / B-NPU run06|独立训练; verified|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|351.1852764682844|
|原生设备路径 / B-NPU run07|独立训练; verified|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|348.3402403732762|
|原生设备路径 / B-NPU run08|独立训练; verified|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|411.67365289852023|
|原生设备路径 / B-NPU run09|独立训练; verified|16/11/8/8/8|8/3/0/0/0|4/1/0/0/0|4/2/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|414.6422144630924|
|ISPEC-C|fixed_weight_full_inference_not_independent_training|14/10/9/8/8|6/2/1/0/0|2/1/0/0/0|4/1/1/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|0.06604091171175241|
|MSPEC-16|independent_complete_seed20261123|14/9/8/8/8|6/1/0/0/0|2/0/0/0/0|4/1/0/0/0|FAIL|441.70|
|历史 Alpha158 recorder|独立训练; 源码和运行身份待补证|10/8/8/8/8|2/0/0/0/0|0/0/0/0/0|2/0/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|None|
|历史 Alpha158 recorder|独立训练; 源码和运行身份待补证|10/8/8/8/8|2/0/0/0/0|0/0/0/0/0|2/0/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|None|
|历史 Alpha158 recorder|独立训练; 源码和运行身份待补证|10/8/8/8/8|2/0/0/0/0|0/0/0/0/0|2/0/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|None|
|历史 Alpha158 recorder|独立训练; 源码和运行身份待补证|10/8/8/8/8|2/0/0/0/0|0/0/0/0/0|2/0/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|None|
|历史 Alpha158 recorder|独立训练; 源码和运行身份待补证|10/8/8/8/8|2/0/0/0/0|0/0/0/0/0|2/0/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|None|
|历史 Alpha158 recorder|独立训练; 源码和运行身份待补证|8/8/8/8/8|0/0/0/0/0|0/0/0/0/0|0/0/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|None|
|历史 Alpha158 recorder|独立训练; 源码和运行身份待补证|8/8/8/8/8|0/0/0/0/0|0/0/0/0/0|0/0/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|None|
|历史 Alpha158 recorder|独立训练; 源码和运行身份待补证|8/8/8/8/8|0/0/0/0/0|0/0/0/0/0|0/0/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|None|
|历史 Alpha158 recorder|独立训练; 源码和运行身份待补证|8/8/8/8/8|0/0/0/0/0|0/0/0/0/0|0/0/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|None|
|历史 Alpha158 recorder|独立训练; 源码和运行身份待补证|8/8/8/8/8|0/0/0/0/0|0/0/0/0/0|0/0/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|None|
|原始 YAML 原生 NPU|独立训练; verified|8/8/8/8/8|0/0/0/0/0|0/0/0/0/0|0/0/0/0/0|NOT_CONFIRMED_IDENTITY_OR_NOT_INDEPENDENT|302.04|

## 已有MSE曲线的保守确认
|候选|训练4–8 PASS|验证4–8 PASS|训练4–8 UNKNOWN|验证4–8 UNKNOWN|训练/验证最大日志误差|总轮次/最佳epoch|
|---|---|---|---|---|---|---|
|C-Pilot|[13, 7, 0, 0, 0]|[12, 8, 0, 0, 0]|[0, 2, 7, 13, 13]|[0, 2, 6, 13, 13]|0.000010/0.000041|13/2|
|MSPEC-07|[13, 8, 0, 0, 0]|[12, 9, 0, 0, 0]|[0, 2, 7, 13, 13]|[0, 0, 7, 13, 13]|0.000009/0.000042|13/2|
|MSPEC-09|[13, 7, 0, 0, 0]|[12, 8, 0, 0, 0]|[0, 2, 7, 13, 13]|[0, 2, 6, 13, 13]|0.000010/0.000041|13/2|
|MSPEC-17|[13, 8, 0, 0, 0]|[12, 9, 0, 0, 0]|[0, 2, 7, 13, 13]|[0, 0, 8, 13, 13]|0.000007/0.000042|13/2|
|TSPEC-02|[13, 7, 0, 0, 0]|[12, 8, 0, 0, 0]|[0, 2, 7, 13, 13]|[0, 2, 6, 13, 13]|0.000010/0.000041|13/2|
|candidate01|[13, 7, 0, 0, 0]|[12, 8, 0, 0, 0]|[0, 2, 7, 13, 13]|[0, 2, 7, 13, 13]|0.000010/0.000041|13/2|
|run10|[13, 7, 0, 0, 0]|[12, 8, 0, 0, 0]|[0, 2, 7, 13, 13]|[0, 2, 6, 13, 13]|0.000010/0.000041|13/2|
|MSPEC-16|[13, 8, 0, 0, 0]|[13, 8, 0, 0, 0]|[0, 2, 8, 13, 13]|[0, 1, 7, 13, 13]|0.000008/0.000028|13/2|

## 正式独立候选的四位失败指标及截断目标区间
|候选|指标|A0原值|候选原值|目标区间|距离|
|---|---|---:|---:|---|---:|
|MSPEC-07|1day.excess_return_with_cost.information_ratio|0.6113864404021587|0.5976614833248558|[0.6113, 0.6114)|0.0136385166751442|
|MSPEC-07|1day.excess_return_without_cost.max_drawdown|-0.062419967634753715|-0.06233098574987889|(-0.0625, -0.0624]|0.00006901425012111|
|MSPEC-07|1day.excess_return_with_cost.max_drawdown|-0.08369247274485625|-0.08506257302913593|(-0.0837, -0.0836]|0.00136257302913593|
|MSPEC-07|1day.excess_return_with_cost.annualized_return|0.03822189950858088|0.03747837204468366|[0.0382, 0.0383)|0.00072162795531634|
|MSPEC-07|1day.excess_return_without_cost.annualized_return|0.08044215412157589|0.07966892721202896|[0.0804, 0.0805)|0.00073107278797104|
|MSPEC-07|1day.excess_return_without_cost.information_ratio|1.2865762668291245|1.2703467714304804|[1.2865, 1.2866)|0.0161532285695196|
|MSPEC-09|1day.excess_return_with_cost.information_ratio|0.6113864404021587|0.6100658648440597|[0.6113, 0.6114)|0.0012341351559403|
|MSPEC-09|1day.excess_return_without_cost.max_drawdown|-0.062419967634753715|-0.06233098574987889|(-0.0625, -0.0624]|0.00006901425012111|
|MSPEC-09|1day.excess_return_with_cost.max_drawdown|-0.08369247274485625|-0.081519532500624|(-0.0837, -0.0836]|0.002080467499376|
|MSPEC-09|1day.excess_return_with_cost.annualized_return|0.03822189950858088|0.03832382338532729|[0.0382, 0.0383)|0.00002382338532729|
|MSPEC-09|1day.excess_return_without_cost.annualized_return|0.08044215412157589|0.08052410716432715|[0.0804, 0.0805)|0.00002410716432715|
|MSPEC-09|1day.excess_return_without_cost.information_ratio|1.2865762668291245|1.281740539615676|[1.2865, 1.2866)|0.004759460384324|
|MSPEC-17|1day.excess_return_with_cost.information_ratio|0.6113864404021587|0.6100658648440597|[0.6113, 0.6114)|0.0012341351559403|
|MSPEC-17|1day.excess_return_without_cost.max_drawdown|-0.062419967634753715|-0.06233098574987889|(-0.0625, -0.0624]|0.00006901425012111|
|MSPEC-17|1day.excess_return_with_cost.max_drawdown|-0.08369247274485625|-0.081519532500624|(-0.0837, -0.0836]|0.002080467499376|
|MSPEC-17|1day.excess_return_with_cost.annualized_return|0.03822189950858088|0.03832382338532729|[0.0382, 0.0383)|0.00002382338532729|
|MSPEC-17|1day.excess_return_without_cost.annualized_return|0.08044215412157589|0.08052410716432715|[0.0804, 0.0805)|0.00002410716432715|
|MSPEC-17|1day.excess_return_without_cost.information_ratio|1.2865762668291245|1.2817405396156762|[1.2865, 1.2866)|0.0047594603843238|
|TSPEC-02|1day.excess_return_with_cost.information_ratio|0.6113864404021587|0.612653160153973|[0.6113, 0.6114)|0.001253160153973|
|TSPEC-02|1day.excess_return_without_cost.max_drawdown|-0.062419967634753715|-0.06233098574987889|(-0.0625, -0.0624]|0.00006901425012111|
|TSPEC-02|1day.excess_return_with_cost.max_drawdown|-0.08369247274485625|-0.081519532500624|(-0.0837, -0.0836]|0.002080467499376|
|TSPEC-02|1day.excess_return_with_cost.annualized_return|0.03822189950858088|0.03845295128094639|[0.0382, 0.0383)|0.00015295128094639|
|TSPEC-02|1day.excess_return_without_cost.annualized_return|0.08044215412157589|0.08066129431147036|[0.0804, 0.0805)|0.00016129431147036|
|TSPEC-02|1day.excess_return_without_cost.information_ratio|1.2865762668291245|1.2850155843798066|[1.2865, 1.2866)|0.0014844156201934|
|run10|1day.excess_return_with_cost.information_ratio|0.6113864404021587|0.6126531601539756|[0.6113, 0.6114)|0.0012531601539756|
|run10|1day.excess_return_without_cost.max_drawdown|-0.062419967634753715|-0.0623309857498788|(-0.0625, -0.0624]|0.0000690142501212|
|run10|1day.excess_return_with_cost.max_drawdown|-0.08369247274485625|-0.08151953250062394|(-0.0837, -0.0836]|0.00208046749937606|
|run10|1day.excess_return_with_cost.annualized_return|0.03822189950858088|0.03845295128094644|[0.0382, 0.0383)|0.00015295128094644|
|run10|1day.excess_return_without_cost.annualized_return|0.08044215412157589|0.08066129431147039|[0.0804, 0.0805)|0.00016129431147039|
|run10|1day.excess_return_without_cost.information_ratio|1.2865762668291245|1.2850155843798112|[1.2865, 1.2866)|0.0014844156201888|
|MSPEC-16|1day.excess_return_with_cost.information_ratio|0.6113864404021587|0.625290783240568|[0.6113, 0.6114)|0.013890783240568|
|MSPEC-16|1day.excess_return_without_cost.max_drawdown|-0.062419967634753715|-0.062299397536914575|(-0.0625, -0.0624]|0.000100602463085425|
|MSPEC-16|Rank IC|0.05109123076346863|0.05110299135727871|[0.0510, 0.0511)|0.00000299135727871|
|MSPEC-16|1day.excess_return_with_cost.max_drawdown|-0.08369247274485625|-0.08144836053714243|(-0.0837, -0.0836]|0.00215163946285757|
|MSPEC-16|1day.excess_return_with_cost.annualized_return|0.03822189950858088|0.03925578530270969|[0.0382, 0.0383)|0.00095578530270969|
|MSPEC-16|Rank ICIR|0.4171107223356375|0.4172058691213049|[0.4171, 0.4172)|0.0000058691213049|
|MSPEC-16|1day.excess_return_without_cost.annualized_return|0.08044215412157589|0.0815090417472351|[0.0804, 0.0805)|0.0010090417472351|
|MSPEC-16|1day.excess_return_without_cost.information_ratio|1.2865762668291245|1.2982376036468204|[1.2865, 1.2866)|0.0116376036468204|

## 当前正式底座与剩余工作

MSPEC07保留当前训练/信号主底座：训练四位13/13、验证12/13，四项信号4/4，自然13轮最佳epoch2。第一阶段尚未全部完成。唯一明确轨迹失败为epoch12：A0六位日志1.040233必截断1.0402，NPU日志1.040191必截断1.0401；候选可能原值距离目标区间为0.0000085至0.0000095。旧ICIR四位及epoch10缺口已消失，不再为其启动实验。

MSPEC16为轨迹最佳对照（训练和验证四位均13/13），但信号只有2/4且441.70秒超过正式硬上限，不拼接为其他候选成果。MSPEC07/09/17等独立完整业务并列16/11/8/8/8，07模型8/3/0/0/0、信号4/2/0/0/0、回测4/1/0/0/0。旧09六位新增仅保留历史。ISPEC-C固定权重六位9/22不能当独立完整训练成绩。

下一项必要工作只聚焦完整有效训练轨迹并保护四项信号。尚无已冻结新算术候选或新增运行预算；不做配置盲枚举、不调整特定轮次/股票/日期的数值。六项四位业务缺口为双口径年化收益、信息比率、最大回撤，继续归档作为辅助。

本轮交接状态：{"published": ["ALSTM-Truncation-rule-e62ed08cc9ea"], "received": ["GRU-GSPEC16-phase2-freeze-20261127", "GRU-phase2-resource-policy-20261127", "GRU-truncation-rescore-20261127", "TCN-PHASE1-fullnative-preflight-20261127", "TCN-TRUNCATION-stage1-20261127", "TF-TRUNCATION-layout-20261127", "TF-TSPEC16-r3math-close-20261127"], "received_peer_receipts": ["ALSTM-Truncation-rule-e62ed08cc9ea__Transformer.json", "ALSTM-Truncation-rule-e62ed08cc9ea__GRU.json"], "reused": "Decimal ROUND_DOWN统一规则、双侧日志可能区间复核", "avoided": "ICIR旧缺口修复、模型重跑、浮点格式化代替原值、业务成绩拼接", "pending": "新事件无对方真实回执时仅已发布待接收"}
