# GSPEC-04 四臂裁决

D 保留完整训练主底座，B 保留固定权重对照。C 对 A0 为 9/4/0/0/0。Rank IC 随新权重在两种推理下均离 A0 更远；交互 +2.132506164476e-6。MixedProjection 推理在新权重下恢复 IC 及两项回撤六位，并改善 ICIR 和两项 std；std 收益弱于旧权重。仅申请一次真实首批 A100 L0 输入投影训练观测，未指定新修复。

C 使用 6d50014fe0b54733ba199def1126b8f5，预测与回测摘要在 c.log，完整产物位于 /workspace/gru_alignment/gspec04_c_6d50014f。14 项原值、差分及舍入见 scores.json。447.031 秒为 D 有争用的单次完整运行。
