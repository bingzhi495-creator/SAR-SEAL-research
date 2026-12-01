# Global Fishing Watch 船舶模型入场核查

2026 年 12 月 1 日，Paolo 等 Nature 2024 工作的作者仓库、论文所列两个 Figshare 发布记录及训练包目录均可匿名读取。本次**可用于本项目整图船舶定位的公开冻结检查点为 0**。该论文把定位和候选判别分为两个阶段。它的 VV/VH 分类训练样本与本项目六次开发航过中的四次共享雷达采集，不能视作全部独立。[论文与数据声明](https://doi.org/10.1038/s41586-023-06825-8) · [作者仓库固定版本](https://github.com/GlobalFishingWatch/paper-industrial-activity/tree/c5fd585fd4fef409d17a3a60c0d923a994777975)

## 各部分能提供什么

| 作者发表的组件 | 入口与输出 | 核查结果 |
|---|---|---|
| 定位器 | 对 Sentinel-1 聚焦 VH 强度做 CFAR，依据局部背景计算阈值，再聚合候选像素中心 | 提供 Earth Engine 程序和参数。此阶段没有神经网络定位头或训练权重 |
| 船舶判别与长度估计 | 对已居中的 80×80 双极化 SAR 图块，用修改的 ResNet-50 全局池化，预测船舶存在与长度两个数值 | 可以比较候选判别任务；输入还需要相同的聚焦、尺度和辐射定义。代码要求传入已有模型目录，示例指向作者本机路径 |
| 船型与海上设施分类 | 使用各自的候选、上下文变量或时间合成影像 | 属于其他任务，不能作为全图船位检测权重 |

作者在候选图块上的 F1=0.97 是给定候选后的二分类分数。漏掉的第一阶段候选不进入分母，不能换算为 RD 整图检测精度。作者 2026 年的产品更新仍将其 SAR 定位步骤描述为需要按卫星重新定标的 CFAR。[定位程序](https://github.com/GlobalFishingWatch/paper-industrial-activity/blob/c5fd585fd4fef409d17a3a60c0d923a994777975/detector/core/detector.py) · [候选分类说明](https://github.com/GlobalFishingWatch/paper-industrial-activity/blob/c5fd585fd4fef409d17a3a60c0d923a994777975/nnets/vessels/README.md) · [推理入口](https://github.com/GlobalFishingWatch/paper-industrial-activity/blob/c5fd585fd4fef409d17a3a60c0d923a994777975/nnets/vessels/predict.py) · [运行方产品更新](https://globalfishingwatch.org/platform-update/sar-vessel-detection-and-fixed-infrastructure-datasets-issue/)

固定 Git 提交的完整目录包含 153 个文件，GitHub Releases 为 0。Figshare 训练数据 v3 含候选 SAR 图块（142,908,413 字节）、设施图块、上下文特征图块和说明。统计与图件数据 v4 列出 34 个文件。候选训练 ZIP 中的 14,740 个目录项均已检查，两份发布清单均未列出检测检查点。船舶网络的配置将模型和权重写到用户自己的运行目录。仓库 README 表述为 Apache 2.0 与 CC BY-NC 4.0 双许可，LICENSE 另载服务限非商业使用；两个 Figshare 记录本身均标 CC BY 4.0。上述许可按各自发布物记录。项目中未引入第三方权重或影像。[仓库许可原文](https://github.com/GlobalFishingWatch/paper-industrial-activity/blob/c5fd585fd4fef409d17a3a60c0d923a994777975/LICENSE) · [Figshare 模型训练数据 v3](https://doi.org/10.6084/m9.figshare.24309469.v3) · [Figshare 统计数据 v4](https://doi.org/10.6084/m9.figshare.24309475.v4)

## 六次开发航过的训练来源重合

按 HTTP 206 仅读取 3,277,803 字节，解析公开训练 ZIP 的目录、原始 GRD 采集标识、位置与训练划分。作者的全训练池 `train/all/train` 有 8,673 个候选，均可解析采集时间；最早 2017-01-01，最晚 2020-12-31，其中 3,117 个来自 2020 年。对开发 SLC 及源 GRD 按卫星、绝对轨道、采集批号和相交感测时间识别同一次观测，再将候选中心与各自预设的 Natural Earth 搜索海域多边形相交。不同处理级别可具有不同末位产品标识。

| 开发航过（UTC） | 全训练池中同次观测的候选 | 其中中心在开发海域 | 全训练池中任意日期中心在该海域 | 折 0 拟合／验证中同次观测且在海域 |
|---|---:|---:|---:|---:|
| 2020-05-03 | 1 | 0 | 2 | 0／0 |
| 2020-05-11 | 4 | 3 | 8 | 0／3 |
| 2020-05-14 | 0 | 0 | 36 | 0／0 |
| 2020-07-06 | 0 | 0 | 0 | 0／0 |
| 2020-07-19 | 1 | 1 | 17 | 1／0 |
| 2020-11-21 | 1 | 1 | 25 | 0／1 |

作者默认配置中的折 0 包含 6,938 个拟合样本和 1,735 个开发验证样本。已确认 7 月 19 日存在同航过、同海域的拟合候选；5 月 11 日和 11 月 21 日存在同轨同海域的模型选择候选。上表统计图块中心；中心位于边界外，不排除图块边缘跨界。原文发布的区域统计覆盖 2017–2021，表中年月来自公开分类器训练索引。具体生产权重的拟合名单没有随本次可见材料发布。另据 xView3 论文，GFW 卫星候选库也是其上游标注来源之一，数据产品交叉匹配不能额外构成一份独立人工审定。[训练分区说明](https://doi.org/10.6084/m9.figshare.24309469.v3) · [折 0 配置](https://github.com/GlobalFishingWatch/paper-industrial-activity/blob/c5fd585fd4fef409d17a3a60c0d923a994777975/nnets/vessels/config/config.yaml) · [xView3 标注来源，第 6 页](https://proceedings.neurips.cc/paper_files/paper/2022/file/f4d4a021f9051a6c18183b059117e8b5-Paper-Datasets_and_Benchmarks.pdf#page=6)

复核程序 `check.py` 使用 Python、requests、NumPy、Shapely 2 及 numcodecs 0.11.0，原始图块与逐船坐标不落盘。本次仅做来源入场，未运行全景或最终测试推理，未更改任何标注或分数。[逐分区聚合记录](audit.json)
