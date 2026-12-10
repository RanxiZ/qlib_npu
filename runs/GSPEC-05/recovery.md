N 已完成前反向并落盘 trace。N_GRU 在 trace 中有 3 条 CPU/GPU 标记。E 未启动。失败退出释放了 N 梯度，原运行未保存梯度张量。恢复仅补 E，N 用原 trace；若需要 N/E 同批数值差，需另行授权重新采集 N。
