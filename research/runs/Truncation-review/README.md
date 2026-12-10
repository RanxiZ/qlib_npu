# 当前唯一正式评分入口

运行 `python3 tools/rescore_truncation.py`。正式规则 Decimal ROUND_DOWN，向零截断，校验符号与整数。输出本目录scores.json/report.md；冻结A0原值文件不变。

所有旧run目录的score.py、scores.json、report.md，及TrainingSignal-review的ROUND_HALF_EVEN结果仅历史辅助，禁止用其结论作当前正式验收。它们保留实际历史证据，不批量改写。四个旧tools评分入口现转向新规则，原代码保存在historical_scripts。

MSE来源实际格式已核实为 `train %.6f, valid %.6f`。A100源码sha74b554a66203dfb81110b71556ace92d73d8102892ce85bb0fabfc2bf3256362，NPU源码sha24a7f59fbe7c97e006b06bc9fc3628c3197c30abc2073fdbf076d0435680c897。双方六位日志用±0.0000005闭区间作保守上界；仅全部可能原值必然截断相同才PASS。七八位一律UNKNOWN，不把日志点值截断当原值证明。

正数q目标[q,q+unit)，负数q目标(q-unit,q]。距离为连续数值距离，开端点处距离可为0但仍FAIL，另有at_excluded_boundary字段。符号不同即FAIL，包括正负零截断token。缺失/NaN/Inf标记UNKNOWN，不计通过。短小数合法补零；已知经过舍入的MSE不按完整原值处理。
