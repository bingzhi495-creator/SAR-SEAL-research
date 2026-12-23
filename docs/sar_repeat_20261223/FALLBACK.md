# 资源恢复备选实现

[activation_budget.py](activation_budget.py) 和 [resume_external.py](resume_external.py) 是主机内存分配失败后准备的候选恢复实现。原理为在反向传播时重算特征，重算批归一化时使用临时运行状态，避免持久缓冲区重复更新。备用实现运行前需比较同一 CPU 小批量前后全部梯度和更新状态。此处分支没有运行，没有实测节省量或等价性证据，不能将此实现当作已验证功能或纳入训练结果。原始路线使用 [cat_train.py](cat_train.py) 和 [external_run.py](external_run.py)，在资源恢复后按原始配置重新启动，结果以训练及推理凭证为准。
