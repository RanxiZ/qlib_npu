# 恢复顺序

1. 按README克隆指定分支到新目录，恢复基础CANN9.1.0、Python3.12.13、Torch2.10.0+cpu及torch-npu2.10.0.post4，依赖版本参照ENVIRONMENT.json。不要照搬其他模型私有工作区或临时PYTHONPATH。
2. 经许可独立恢复cn_data及原数据身份。仓库不含权重、数据、优化器和内部诊断张量，不能用GitHub中转。
3. 在新venv正常安装根Qlib wheel（非依赖旧源码的临时launcher），进入examples后运行 `python ../tools/verify_standard_entry.py` 核qrun/Python/Qlib/模型/适配类路径和冻结基础源码SHA。
4. cd examples，按README标准qrun命令完成默认MSPEC-07工作流。无需手工patch或研发launcher；共享950PR真实执行必须走既有FIFO。验收授权仅本次一次，不是任意重复训练额度。
5. 本分支完整工程验收已通过（FIFO211），结果见DELIVERY_REPORT.md；无需为恢复研发重复本次完整交付训练。运行成功仍不代表相对A0六位业务精度达标。
6. 其他研究候选源码/构建说明在research与runtime历史快照。FullCompatibility141完整业务失败不晋升；140两批验证已通过不重复。恢复其研发须显式选择独立工作区和版本，不能替换默认标准YAML。
7. CANNBot冻结1.0.0及相关角色/Skills/官方文档身份参见research/runs/GRUReuse-20261202；恢复丢失的Skill符号链接需按原commit，不自动latest。专业工作由实际适用官方流程主导，当前保存/交付工作不是新E01，不伪造诊断。
8. 后续精度研发第一项仍是核A100已批准paste是否有真实执行回执；如有直接配FIFO160，未执行则先核新授权，不能复用旧剩余额度或重跑160/140/141。分支U、真实A100兼容根因、历史best2生产加载身份与业务收益缺口维持真实UNKNOWN。
9. 原AGENTS引用的共享规则随rules按原文件名保存。不同模型各自独立验收；数据隔离、MSPEC07及唯一A0、124tainted不变。
