# 外部聚焦 SAR 开发训练子集

从 LS-SSDD-v1.0 作者发布的原始 ZIP 中实际读取了 **320 张 VV 极化的 Sentinel-1 GRD 裁片**。其中 160 张有船，共有 597 个船框；另 160 张在作者审阅的裁片和整景标注中均为空。每张原图大小为 800 × 800 像素，可用于视觉检测器的外部监督训练。样本来源、分组和输入代表的是聚焦强度图。RD 泛化效果由独立的下游试验评价。[作者发布入口](https://github.com/TianwenZhang0825/LS-SSDD-v1.0-OPEN/blob/55ea07f01091fddaafc0c7e505d119a74dda377a/README.md) · [各景实际采样的图号](admission.json)

## 按整景划分与选片

原包的训练清单含 01–10 号共 10 个完整源场景，各有 600 张裁片。11–15 号归入原作者测试组。按论文表 2 所列日期，全部 15 个外部场景与 OpenSAR 已用 15 个产品的 UTC 日期至少相隔 5 天，本轮采用的 10 个外部训练场景至少相隔 9 天。该核对支持按拍摄日期排除同一次采集。两套数据可能覆盖相同海域；论文表 2 没有逐景 Sentinel 产品 ID。[论文表 2 和划分说明](https://www.mdpi.com/2072-4292/12/18/2997) · [现有采集组汇总](../native_admission.json)

| 源图号 | 区域 | 作者报告的 2020 年日期 | 选取有船 / 空片 | 船框 |
| --- | --- | --- | ---: | ---: |
| 01 | 东京港 | 06-20 | 16 / 16 | 44 |
| 02 | 亚得里亚海 | 06-20 | 16 / 16 | 49 |
| 03 | 斯卡格拉克海峡 | 06-20 | 16 / 16 | 56 |
| 04 | 格什姆岛 | 06-11 | 16 / 16 | 61 |
| 05 | 坎佩切 | 06-21 | 16 / 16 | 39 |
| 06 | 阿尔沃兰海 | 06-17 | 16 / 16 | 46 |
| 07 | 普利茅斯 | 06-21 | 16 / 16 | 107 |
| 08 | 巴西兰岛 | 06-21 | 16 / 16 | 69 |
| 09 | 加的斯湾 | 06-21 | 16 / 16 | 54 |
| 10 | 英吉利海峡 | 06-19 | 16 / 16 | 72 |

完整训练池含 1,123 张有船图和 4,877 张空图，共 3,637 个船框。为让不同位置都能入选，在每景的 20 × 30 裁片网格上划分 4 × 4 个区域；对有船、空片分别逐区轮流选片，区内次序由固定散列决定。训练子集的有船比例为 50%，原池为 18.7%。空片可能包含陆地、近岸或开阔水面，入场类别只表示作者在该幅范围内未标船。

## 数据与权限核验

从作者指定的 Google Drive 归档匿名分段读取，响应为 HTTP 206。原包长度为 8,330,179,676 字节，目录含 9,000 对裁片和 XML，以及 15 张 VV 和 15 张 VH 整景 JPEG。用 01 号 VV、VH 整景各 65,536 个压缩字节核到 JPEG 帧头，二者尺寸均为 24,000 × 16,000。每张入场 JPEG 均完整解码，且本地 CRC 与原包成员一致。将 10 景整图中的船框平移回各裁片后，6,000 张官方训练裁片逐张逐框与裁片 XML 完全一致。训练清单把原始 VOC 的一基、含端点坐标转换为零基、右下端点不含的 xyxy。[独立核验汇总](source_audit.json)

数据归电子科技大学信息与通信工程学院，发布方许可免费教学和科研，要求成果引用或致谢，商业使用需另行联系。论文引用为 Zhang 等，*LS-SSDD-v1.0: A Deep Learning Dataset Dedicated to Small Ship Detection from Large-Scale Sentinel-1 SAR Images*, *Remote Sensing*, 2020, 12, 2997。公开记录仅含来源、图号、运行代码及聚合计数。图像、框坐标和原始 XML 保留在本地。[数据使用说明第 2 页](https://radars.ac.cn/fileLDXB/cms/news/info/2023/01/a7e449da9b9c41e5a05b6c8d878ef16c/LS-SSDD-v1.0%20Usage%20Instruction.pdf#page=2)

## 复算

从研究目录运行以下命令，参数 `LOCAL` 指定存放第三方原件的本地目录。生成的本机训练清单位于 `LOCAL/admitted/train_manifest.json`。公开的入场与质检文件可分别同 [入场计数](admission.json) 和 [质检结果](source_audit.json) 核对。

```text
python external_sar_development/sample_ls_ssdd.py --native native_admission.json --private LOCAL --summary external_sar_development/admission.json
python external_sar_development/verify_subset.py --private LOCAL --out external_sar_development/source_audit.json
```
