# Satlas 海事光学标注与原生 RD 配对核查

Allen Institute for AI 的 Satlas Marine Infrastructure v1 公开发行了 Sentinel‑2 光学图和船舶、海上固定平台、风机点标注。这次匿名读取实证了样本中的船舶点及非船设施点。原始光学产品号、曝光 UTC 和可穷尽船舶的可见海域均未核实，因此没有新增正式评分场景或面积。作者说明中，船舶依当期 `tci.png` 标注，平台和风机主要由前三期观察确定。每个样本的五张已配准光学图附有时间顺序。[发行说明（固定版本）](https://github.com/allenai/satlas/blob/c8b9aa5d4acdd3e4f58eb7cbb28ac18bb12c985f/marine_infrastructure_dataset.md) · [样本格式](https://github.com/allenai/satlas/blob/c8b9aa5d4acdd3e4f58eb7cbb28ac18bb12c985f/DatasetSpec.md)

## 实际读取

| 核查项 | 观察 |
| --- | --- |
| 原始发布的 ZIP64 索引 | HTTP `206`。归档总量 18,584,313,279 B，只读尾部 65,557 B 和中央目录 8,952,619 B，成功枚举 55,170 项，包括 18,390 个目录、30,650 张 PNG、6,130 个 `gt.json`，无其他文件。 |
| 标注样本 | 按路径排序后在 12 个等分区间内各取中点，实读并用原档 CRC 验证 12 份 `gt.json`。3 份共有 5 个船舶点，2 份共有 2 个平台点，7 份列表为空。7 个框均为 40×40 像素的点标记框。抽样用于验证格式，无法据此估算类别比例。 |
| 光学图 | 另读一期光学 `tci.png` 归档条目的 4,096 B，实证 PNG 文件头为 1024×1024、8 位 RGB，首个 `IDAT` 前仅有 `IHDR`。本轮未解码完整图或逐船图像判读。 |
| 时间、定位与可见性 | 6,130 个 GT 路径均含 32 位十六进制键。完整目录文件名和 12 份抽样标注均未检出 Sentinel‑2 产品号或绝对时间；发行说明未提供这些键对应的产品和曝光时刻。单个 PNG 文件头没有提供时钟或地理参考。目录无独立水面、云遮或有效覆盖掩膜。 |

空标签只表示该光学裁片没有录入标注。综合相对时序、光学可见性、样本边界及标注口径的不确定性，七份空列表不足以建立雷达时刻的无船真值。已经实读到的固定平台标注，若有官方产品号及验证过的经纬度映射，可作为待核查的非船对照。另一个发行品 SatlasPretrain 的动态标注示例确有 `ImageUUID` 和 UTC，但尚无证据表明该元数据映射上述 Marine Infrastructure v1 的键，不能将其时钟直接套入本批样本。[SatlasPretrain 格式](https://github.com/allenai/satlas/blob/c8b9aa5d4acdd3e4f58eb7cbb28ac18bb12c985f/SatlasPretrain.md)

## 同类数据核查

- OpenSARInsight 官方 Hugging Face 组织清单本次匿名 `200`，实际读取 3,737 B，列出的公开数据集为船检、洪水、射频干扰。既有船检全目录核对的正式 TEST 仍是 `4681`、`1D44`、`2228`。公开组织清单未发现名为 EU Port Ship 的额外数据集。洪水或射频干扰标签无法提供独立的无船真值或新增正式 IW3 背景。[组织公开清单](https://huggingface.co/api/datasets?author=opensar-insight&limit=50) · [船检发布说明](https://opensarinsightweb.web.uah.es/dark_vessel.html)
- FM-DETR 原文 §2.1 和 §4 核实 RCShip-1.0 的测试有 580 幅独立选择的真实含船 Sentinel‑1 IW 聚焦母图，经与训练相同的逆处理和距压后形成 3,112 个测试块。该模型报告 AP@0.5 90.14%、精度 89.53%、召回 84.42%。这些数字适用于该重建距压集合；文献未提供可逐一验收的原生脉冲或独立海面覆盖。[FM-DETR 原文](https://www.mdpi.com/2072-4292/18/21/3669) · [RCShip-1.0 原文](https://doi.org/10.1109/LGRS.2024.3366749)

复算脚本所读归档区间及组织目录共 9,075,161 B。只保存代码及匿名聚合回执。正式新增原生配对母景 0，评分面积增加 0 km²。
