# 两次七月航过的连续数据入场核查

**同一次观测的整景原始回波和船舶参考均有公开来源。** 两景 Level-0 原始包均在 NASA CMR 和 Copernicus 目录中精确匹配，时间包住目标 SLC 时段、卫星及轨道号相同。实测匿名读取时，ASF 转往 Earthdata 登录，Copernicus 返回 401。现阶段可在官方账户获准后取得原生数据，尚未核实任一整景原始包内的回波字节、波束连续性及与船位的逐点配准。可以匿名取得的即时配对为**作者选定范围内的实测距压裁片＋同观测参考**，整景层面则有**聚焦数据＋同观测参考**。[7 月 6 日原始产品](https://cmr.earthdata.nasa.gov/search/concepts/G1887669620-ASF.html) · [7 月 19 日原始产品](https://cmr.earthdata.nasa.gov/search/concepts/G1907461781-ASF.html) · [Copernicus 数据级别定义](https://documentation.dataspace.copernicus.eu/Data/Sentinel1.html)

| 实际核对对象 | 2020-07-06 | 2020-07-19 |
| --- | ---: | ---: |
| 发布裁片总数，其中 XML 无对象数 | 68，其中 41 | 364，其中 194 |
| SAFE 预计 ≥75% 像元有效的整景 512 网格数 | 1,774 | 2,368 |
| 上一行中落入发布清单的网格数 | 68 | 184 |
| 整景中高置信参考船，其中落入发布裁片四角内 | 44，其中 26 | 299，其中 196 |
| 同波束、同 burst 的已发布水平 / 垂直相邻对 | 3 / 19 | 188 / 113 |
| 完整的 2×2 相邻裁片组数（可互相重叠） | 0 | 66 |
| 左右各向内取约 32 像元、两侧检查点均在 GSHHG 可搜索海面且中央慢时间索引一致的水平邻对 | 2 | 43 |

OpenSAR 的网格按 512 像元步长切割，再与上游对象关联。发布的 432 张图全部落在相应 burst 的规则网格上，因此“以参考船为中心切片”会误述生成方法。生成器先排除残块及实测零值像元超过 25% 的块，再写图和标签；复算整景数量使用 SAFE 的逐行有效起止采样，数值是几何代理，并非对整景像元做了逐一读取。7 月 19 日另有 180 个发布块未达到该几何代理条件。现有清单也未提供每个候选网格被发布的抽样概率。两景分别至少有 18、103 艘整景参考船位于所有发布裁片之外。单个空 XML 只表示作者在该片列出零个对象。[作者切片说明](https://opensarinsightweb.web.uah.es/dark_vessel.html) · [固定版本生成程序](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/DVD_dataset_generation/main.py#L873-L890) · [7 月 6 日参考覆盖](../third_development_footprint/additional/20200706/reference.json) · [7 月 19 日参考覆盖](../third_development_footprint/additional/20200719/reference.json)

**可立即复核的小段原生信号。** 在两景各按波束、burst、行列顺序取首对满足表中海面条件的相邻裁片，未用模型分数或船位选择。对每对接缝的两侧各实读 64 个慢时间采样 × 32 个相邻距离列，四小块各有 2,048 个有限非零复数值。它们可检验已发布距离裁片边缘的数值行为；两侧检查点为水域，片段的有船或无船状态未知，逐片距压及重采样的绝对相位连续性也待核。该抽取仍以发布范围为条件，不能给出整景自然背景误报密度。[匿名归档及本地接缝复算](observed.json)

**可立即复核的整景影像。** SARFish 作者的两个完整 SLC ZIP 均能匿名返回正确的 128 字节文件头，压缩包约 2.62 和 3.71 GB。其产品映射和同航过专家来源的参考可按整景关联。另从公开云端 GRD 按整景栅格中心选择 VH 的 1,024×1,024 连续瓦片，两景各成功解码 1,048,576 个非零像元；图像读量约 0.84 和 1.20 MB。选瓦片时未查参考船或模型输出，瓦片的海陆、船况均未判读。这是实测聚焦像元，无法据此确认真实成像前 RD 的连续背景表现。SARFish 的 SLC 和 GRD 标签都继承 xView3，双份标签不计为两次独立观测。[SARFish 论文及数据构造](https://openaccess.thecvf.com/content/WACV2024W/CDL/papers/Luckett_The_SARFish_Dataset_and_Challenge_WACVW_2024_paper.pdf#page=4) · [作者整景 SLC](https://huggingface.co/datasets/ConnorLuckettDSTG/SARFish/tree/main/SLC/validation) · [AWS 整景 GRD 归档](https://registry.opendata.aws/sentinel-1/)

本地这两景的 SAFE 标注目录各有 IW1–IW3 三份 XML，提供几何与处理参数。已核对的原生测量来自作者的局部距压数组。ESA 可匿名获得的解码示例属于其他日期和采集，其参考不能迁移到本次两景。现阶段新增整景 RD 评分为零。执行 `python probe.py` 可复核两个固定产品、匿名响应、邻接条件及接缝两侧的距压信号片段；只保存计数、产品号和公开访问状态。影像归属为 Contains modified Copernicus Sentinel data 2020。[ESA 示例的既有核查](../anonymous_sample_audit/README_ZH.md) · [复核程序](probe.py)
