# 复算历史点筛查与界限

沿用既有公开实验的环境。将 `SAR_RD_RESEARCH_ROOT` 指向普通研究源码与公开数据的工作副本，数据目录包含已重建的 `dense_identity_heads`、`dense_polar_channels`、`multidate_dense_control` 及原地理网格。读取早期产品名录和公开来源表时仅选择协议内的五次采集。该工作不依赖新权重。[输入生成与模型](../REPRODUCIBILITY_ZH.md) · [前次整片海面重放](../paired_semantic_space/RESULT_ZH.md)

```text
python study.py calibrate DATA_ROOT
python study.py evaluate DATA_ROOT
python bound.py DATA_ROOT
python verify.py DATA_ROOT
python joint.py DATA_ROOT
```

原生裁片另用 `footprints.py DATA_ROOT` 计算四角覆盖，在 `crop_locks.py calibrate DATA_ROOT` 落盘七月门槛之后运行 `crop_locks.py evaluate DATA_ROOT`。运行 `check_crop.py DATA_ROOT` 可重算 79 个聚焦校准输入、154 个原生后日输入及两种原始信号入口。图幅输入不需要待判对象的位置。[裁片结果与单文件命令](CROP_RESULT_ZH.md)

先完成配准和候选重建，再运行前四步。最后一步另需在同一数据目录重建两日历史影像的聚合窗口测量，具体输入与顺序见其源码。脚本核对逐点地面格索引，在确定覆盖后才并用两期亮峰观测。对外提供聚合计数、阈值和代码。每行标签、地理点及原像元留在普通数据副本。[历史影像测量](../historical_image_repeat/measure.py)
