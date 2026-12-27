# DGX Spark 青创赛工程研究手册

按全国青少年科技创新大赛及省市赛的中学生路线设计，查证截至 2026-12-27。**供导师预研与学生自主选题练习。** 参赛前按所在地、年龄、独立性及 AI 使用规定复核。请勿把这份材料或演示代码当作学生原创参赛稿。

[完整手册 PDF](DGX-Spark-Youth.pdf) · [评审规则与获奖案例](evidence.md) · [八题总览和 A–D](projects.md) · [E–H](advanced.md) · [训练部署、实测和排期](engineering.md)

## 优先开展

1. **四向侧光检测**　先读[第一周实验](first_week.md)和[装配与物料](rig/README.md)。[装配图](rig/assembly_A4.pdf) · [A3 定位](rig/template_A3.pdf) · [A4 半板定位](rig/template_A4_half.pdf) · [底板 DXF](rig/base_mm.dxf)。[训练和双步推理](light/README.md)已在合成数据和 Windows CPU 上测试。学习选灯未超过固定双灯，实物实验要先估计改善空间。
2. **料盒卡滞诊断**　[复现说明](pilot/README.md) · [CPU 指标](pilot/metrics.json) · [导出一致性](pilot/parity.json)。在 UCI 三个公开任务上分组复核。主机 C 和 ONNX 回放一致。ESP32-S3 的[串口草图](pilot/replay/replay.ino)与[回放核对](pilot/serial_check.py)待实板验证。

其余六题是待检验设计。没有购置器材、制造样机或连接 DGX Spark 和端板。[Spark 启动脚本](spark.sh)仅作静态检查。请在本地保存数据、模型、逐例日志和硬件记录。交付不含权重及第三方文献全文。可从 [UCI](https://doi.org/10.24432/C5M89N) 取得机器人数据。

## 独立记录

[实验表头](experiment_log.csv)用于保存原始记录的索引，不能替代带时间戳的采集原件。另有[采购分项](budget.csv)和[部署检查表](device_check.csv)。估算不含已有 DGX Spark 和人工，无实际采购报价。教师协助、软件版本和 AI 角色单列，参赛材料由学生依赛事要求独立完成。
