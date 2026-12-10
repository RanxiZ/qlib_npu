# 官方FLASH定向修复输入包：RNA host队列集成

待官方工作流审核，不是已生成修复。只修已发布l1_dw_rna_reg.asc的host调度/生命周期边界，不改rna_vf、tile覆盖、dtype/layout、GEMM或GRU机制。

证据：FIFO131 receipt/result/board_report；冻结库9b2ff6a0...；原源码f0f1065d...。该次固定U输入返回相对成熟同操作数RMS0.0853525366，循环0；收集与返回同址同SHA；独立dyadic原始首输入不匹配CPU exact Golden，后续输入及循环输出匹配Golden而设备reference比较不稳。真实Loss受观测两路RMS0。没有用加clone/同步证明修复。

实际形状source[16000,64]、gate[16000,192]连续FP32，输出[192,64]；输入两侧来自当前torch stream的生产者，包括fill/cat/transpose-materialization及autograd反向。现有host直接stream(false)+rawlaunch，未OpCommand入队。官方参考：ascendc-registry-invoke-template/references/add_example/tests/st/torch/torch_adapter.cpp的OpCommand::RunOpApiV2队列提交；ascendc-tiling-design/references/index/index_add.md的任务下发顺序约束。由官方设计选择正确集成，不由Codex预写修复。

验收：1.独立精确dyadic Golden来自cpu_exact_golden.json，不以设备reference单独背书；2.原始无额外host读取/同步与受控读回分开；3.A-E保留全返回值，记录两侧Golden和输出SHA及稀疏非零值；4.固定U两路各自对同操作数成熟RNA，返回和收集分别比较；5.真实Loss两路对成熟RNA及raw/clip/Adam输入，独占返回边必须成立；6.故障绑定/覆盖负例必须检出；7.保存源/库身份和stream路径。非dyadic真实GRU/A100最终精度门槛另行，不把成熟RNA相等冒充A100全计算相等。

本轮新增设备授权为0。官方源码修复可先离线准备；构建及设备验收不自动执行，禁止改现有库或其他工程。
