# 官方Primary：下一项只读归档申请

本附件不修改Reviewer结论。仅申请原宿主机现有文件元数据和既有文本记录；无设备、模型加载、上传、张量交换、编译、更新或qrun。当前未执行远程访问。

|对象|已知身份与原始根|缺失字段|本地证据|
|---|---|---|---|
|Formal A0 6a6385578a6b46b69c3ddfed80dcbd58|UNKNOWN；Original A100 host; physical GPU UUID GPU-1029bed5-0a3f-71b4-67b1-a54ceb563202|recorder backend/root, actual best checkpoint path, checkpoint file/tensor identity, runtime production-load evidence|runs/native_seed_20261123/a100_runs.json, runs/native_seed_20261123/a100.sh|
|MSPEC-07 d30f002d168c499494bbe4732576049c|UNKNOWN; local launch uses relative cwd and MLflow artifacts glob；Original 950PR/HiDeVLab runtime|original task cwd/MLflow artifact root, confirmation params.pkl maps published SHA, actual loaded parameter manifest|runs/MSPEC-07/launch.sh, runs/MSPEC-07/collect.py, runs/MSPEC-07/receipt.json, runs/MSPEC-07/qrun.log|
|FIFO141 c9197dfcb75e4b2e85d77e5a76ece955|/workspace/alstm_nativeact_v2.GvoSwm/fullcompat_v1_qrun_20261202/mlruns/*/c9197dfcb75e4b2e85d77e5a76ece955/artifacts；Original 950PR/HiDeVLab runtime|exact experiment dir, best checkpoint file SHA, saved/actual-loaded tensor manifest, original branch-U/15grad raw evidence filenames|runs/ALSTM-FullCompatibility-V1/qrun/preflight.log, runs/ALSTM-FullCompatibility-V1/qrun/collect_metrics_cpu.py, runs/ALSTM-FullCompatibility-V1/qrun/receipt_cpu.json|

正式A0历史a100.sh中的/home/h60072769、/root、/tmp、/workspace、/home/mlruns仅候选搜索根，不代表已知产物根，也不自动申请整机递归搜索。首先请原操作者提供精确recorder根及host/container身份；MSPEC07同样缺实际cwd及存储根。141实测cwd已知，但精确experiment目录仍须查明。

拟只读动作：
- Operator first identifies exact recorder storage root and permitted host/container identity
- Within each confirmed recorder artifacts directory list filenames, byte sizes, modification times and existing manifest/checksum/log records only
- Hash params.pkl/pred.pkl/label.pkl as opaque bytes if files exist; no pickle/torch/numpy tensor deserialization
- Read existing textual params/config/meta/source-manifest and existing best-save/load/production-identity log lines; do not generate tensor manifests by loading model
- Within previously recorded native-discriminator archive root only, inventory existing U/gradient/input pairing files when exact root is supplied; no guessed recursive whole-host scan

安全边界及结果分流详见readonly_archive_request.json；未提供SSH命令，避免把未验证入口写成可执行申请。
