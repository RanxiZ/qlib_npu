# ALSTM一次集中零更新取证：最终执行申请

CANNBot官方1.0.0 Primary/Numerical生成，独立Reviewer PASS_FOR_APPLICATION。尚待用户批准；未上传、未设备运行。本页仅补部署/FIFO及文件身份管理，不改变专业源码、范围或Reviewer技术裁决。

## 已有真实资料

MSPEC-07 recorder d30f002d168c499494bbe4732576049c：/workspace/alstm_phase2/MSPEC07_full/mlruns/331364249529155648/d30f002d168c499494bbe4732576049c/artifacts。params.pkl 668478B，SHA12212cad928c445f488f9ae98c5b247f9e214167d86ee0ba22e9918010b0fea8。

141 recorder c9197dfcb75e4b2e85d77e5a76ece955：/workspace/alstm_nativeact_v2.GvoSwm/fullcompat_v1_qrun_20261202/mlruns/711565139557465041/c9197dfcb75e4b2e85d77e5a76ece955/artifacts。params.pkl 668488B，SHA36617e6c7994c07a1ef7865c22d555f7e8108e0490ba8f5e7b9621fdd835cdd8。

原pred.pkl/label.pkl、参数/标签/元信息文本、源文件SHA、既有run/launch/保存加载日志均只读登记，见remote_archive_metadata.json和三份原始log。没有模型加载或反序列化，实际生产加载张量身份不能由文件SHA自动证明。正式A0仅在本次HiDeV ALSTM限定路径未找到，不表示A100档案缺失。没有新增已确认数值机制根因。

## 实际申请

|端|一次执行范围|硬限|入口|
|---|---|---|---|
|A100 GPU2|新登记受控真实初态/真实首批，CPU成功门禁后正常一次反向|180秒；整体179秒+1秒kill|复制粘贴a100_paste.sh|
|950PR物理0000:91:00.0|同一协议独立本地建立状态/数据，FIFO独占一次首批零更新|120秒；排队另计|共享run.py启动npu_task.sh|

上传申请仅950PR3份文件共8657字节，目标/workspace/alstm_paired_capture_20261202/。A100使用5768字节自含粘贴脚本，不从HiDeV传产物；两端张量/权重/梯度均留本端。参数更新0、完整qrun0、核心编译0。

|文件|字节|完整SHA256|目标|
|---|---:|---|---|
|capture.py|5709|a702ad53b4b464a6b355917046077b7e0abec328093915cc4f1480d99ce1101f|/workspace/alstm_paired_capture_20261202/capture.py|
|normal_loss_observer.py|2527|1ab7bf26a87a60b6f05781f6568aa285343d4e9d0d1f41226b298a19031d4658|/workspace/alstm_paired_capture_20261202/normal_loss_observer.py|
|a100_paste.sh|5768|1170e8545937948bd8f5c8da2d9bbaa5f42887be182a92c731d0456ed04827c2|copy-paste A100 console; mktemp local bundle|
|npu_task.sh|421|d7a38d5ee30b73f9c310519d83646ca3e1a5da3e739c2effe39911d1b45c8c3b|/workspace/alstm_paired_capture_20261202/npu_task.sh|

## 950PR拟执行命令（本轮未执行）

先核四文件身份、现行共享守卫SHA与物理卡；任何变化停下核定，不覆盖共享守卫。此次只读观察到run.py SHA为dad5bec0c9f111b9602421ec8a0922e8e6a051463ae78d62fec993a8a503d85d，实际参数及MODEL_DEVICE_QUEUE_OWNER注入见current_fifo_entry_readonly.log。

```sh
python3 /workspace/.model_device_queue/v1/run.py --kind npu --index 0 --inspect
# 确认inventory.physical为0000:91:00.0及守卫身份后，仅执行一次：
python3 /workspace/.model_device_queue/v1/run.py --kind npu --index 0 --model ALSTM --task ALSTM-PairedCapture-20261202 --task-seconds 120 -- bash /workspace/alstm_paired_capture_20261202/npu_task.sh
```

A100执行a100_paste.sh正文；现场身份/空闲检查失败即停。不得复用闲置预算重试，不修改FIFO守卫，不干扰其他任务。设备批准前不进行上传。

## 门禁和专业后续

真实初态/首批数据、参数、源码与配置身份门禁；CPU实际Loss完整反向15梯度有限先于native，失败即停；正常Loss.backward一次，不做optimizer.step。PASS/FAIL/UNKNOWN及修复分流以request.json为准。仅正常totalU、dZ、15实际梯度；两条分支原生U仍UNKNOWN，不宣称clip/Adam消费。P/X指纹hook有.cpu()同步，属于观察路径，不证明无观察异步行为。CPU参考不是A100 Golden。诊断为installed native ALSTM新状态，不是141候选回接、历史best2或训练权重形成证明。本机只完成语法/CLI/shell检查，成功CPU整模仍是未来现场前置门禁。

找到实证且值得修复的机制后，由CANNBot核对应插件官方文档并提出最小修复；本申请不授予核心改源/编译/修复板测或qrun。

## 当前授权与冻结

用户本轮已批准的只读归档核查已完成；指定SSH别名成功，远端文件未改。本页新上传及设备额度尚未批准。MSPEC07、正式A0、124tainted及140/141不重跑保持。连接与指定URL纠正规则已写共享规范和六项目AGENTS。
