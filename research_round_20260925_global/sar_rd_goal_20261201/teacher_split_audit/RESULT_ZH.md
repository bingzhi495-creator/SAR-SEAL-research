# 哪些航过可独立检验采用 xView3 教师的 RD 模型？

OpenSAR 原定三个最终确认航过的场景编号均出现在公开 ResNet34 U-Net 的训练名单中。该模型指定留出第 77 折，训练脚本选入其余折。逐景核对 OpenSAR、SARFish 与教师作者的名单得到下表；本次只比对场景元数据，三个确认航过仍未评分。这个重合会经直接使用权重或使用其软标签传递给下游 RD 模型。与该教师独立的模型可以按各自训练来源保留原验收设计。[训练命令](https://github.com/selimsef/xview3_solution/blob/558c15a979f889851b86a797518268944866e820/train_all.sh) · [实际选折代码](https://github.com/selimsef/xview3_solution/blob/558c15a979f889851b86a797518268944866e820/training/val_dataset.py#L54-L60) · [公开折表](https://github.com/selimsef/xview3_solution/blob/558c15a979f889851b86a797518268944866e820/folds.csv)

| OpenSAR 原划分 | 已发布实测距压航过 | 出现在该教师训练名单 | 该教师内部留出 |
|---|---:|---:|---|
| 训练 | 10 | 8 | 2020-07-19、2020-07-24 |
| 验证 | 2 | 2 | 0 |
| 测试 | 3 | 3 | 0 |

原定三次测试采集为 2020-01-26、02-14、09-28，作者折号依次为 2、3、2。7 月 19 日和 7 月 24 日均已用于本项目开发。以 7 月 19 日聚焦教师训练并在 7 月 24 日评估的学生，提供一次跨航过回顾性转移结果。[发布分区对应](../OPEN_SAR_REFERENCE_ZH.md) · [15 次采集逐一对应及其他作者留出](overlap.json)

另外三个作者内部留出是 2020-03-21、08-23、08-26。未在这套 OpenSAR 距压发布中找到它们；对 ESA Φ-lab 公开基线库的 145 个数组按卫星、绝对轨道、采集批号和时段核对，三景均无对应。对 NASA ASF 与 Copernicus 两份官方目录分别核查，每景各有三份同轨原始产品，组合覆盖其名义 27 秒的 SLC 采集时段。实际尝试匿名访问整包和测量文件头时，机构下载与 S3 接口均返回 401 或 403。本次取得的是产品目录及访问状态，没有取得这三景的实测回波。合格独立参考和全海面误报的判读仍是另一项验收条件。[3 月官方目录示例](https://cmr.earthdata.nasa.gov/search/concepts/G1710035245-ASF.html) · [8 月 23 日](https://cmr.earthdata.nasa.gov/search/concepts/G1930902684-ASF.html) · [8 月 26 日](https://cmr.earthdata.nasa.gov/search/concepts/G1932267575-ASF.html) · [实际访问结果](access.json)

2024 年丹麦观测晚于该权重公开发布，已经有可匿名获取的原始回波、聚焦图和同期民船广播，可作独立补充。现有广播只覆盖部分民船，未匹配报警的类别仍待核查；该来源目前不能单独提供完整的整海域查准率。[丹麦公开资料](../new_public_intake/README_ZH.md) · [独立聚焦教师结果](../denmark_sar_teacher/RESULT_ZH.md)

复核顺序为 `python check.py overlap` 和 `python check.py access`。前一步只需两份本项目已公开的场景汇总、固定版作者折表与 SARFish 映射表，另读公开回波库的根目录。第二步对候选原始产品执行官方目录匹配与 16 字节匿名范围请求。[复核入口](check.py)
