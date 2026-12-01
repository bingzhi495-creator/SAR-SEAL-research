# 哪些公开海事雷达数据同时保留多普勒与逐船参考

后续已实读 **KuRALS-PD** 两段同日海面小船观测：203 帧有处理后的二维 RD 栅格以及同帧船回波的弱标注。它补足了下文海流频谱和导航点云之间的一项选择。其密集区域由带 GPS 的目标位置、回波及模板共同生成；与覆盖整个搜索区域的独立逐船普查还有差别。[作者公开小船样本的复核](../marine_public_rd/RESULT_ZH.md)

在本次核验的民用历史资料中，**WaterScenes 提供了可匿名取得、实读并与船舶实例一起核对的雷达返回点**。每一点带距离、径向速度和反射功率。采集平台是内河航行的无人船，发布层级是已提取点云。对于更严格的需求，即固定岸站、海上完整距离–多普勒功率谱、同一观测有可验证的船级参考、且能匿名取得许可样例，本轮尚未核实同时满足四项的资料。[WaterScenes 原始发布](https://github.com/WaterScenes/WaterScenes) · [作者论文](https://doi.org/10.1109/TITS.2024.3415772)

## 把点、船和帧实际对上

从作者 2023 年发布的样例 ZIP（31,384,831 字节）读取全部 100 份单帧 radar CSV 及 100 份同名实例多边形 JSON。每帧的所有返回点共享一个雷达时间戳。100 个雷达时刻相对同名图像文件戳的差值从 −33.434 到 +33.189 ms，中位 +4.018 ms；文件戳跨 12 个 UTC 日期。样例由作者选取，不能代表整库类别比例。原作者授予 CC BY-NC-SA 4.0。[作者样例](https://drive.google.com/uc?export=download&id=1j6BxP6tpaenYl8ADa9v-kC0I_jWob4Ji) · [字段及许可说明](https://github.com/WaterScenes/WaterScenes#radar-format)

|核对项|实测|
|---|---:|
|具有有限距离、径向速度和功率的返回点|33,648 / 33,648|
|作者标为 ship、boat、vessel 或 kayak 的返回点|6,044（均有正整数实例号）|
|含船类雷达实例的帧|77 / 100|
|帧内船类雷达实例之和|98，四类分别为 20、51、25、2|
|投影像素位于同类图像多边形内的船类点|3,922 / 6,044（64.9%）|
|有至少一个同类船点投影落入的相机船类多边形|88 / 102（86.3%）|

使用原 CSV 的投影像素，按连续坐标检验多边形内部或边界；全部 6,044 个船点均在图像范围内，没有点同时落入两个同类船多边形。其余 2,122 个船点落在相应类别的多边形外，本核查没有指定原因。两套标注及投影均由作者发布，多边形核对衡量标注的一致程度。98 是跨帧相加的对象出现次数，未做跨帧身份联结。原始量是对已保留点量得的径向速度（m/s）；样例没有提供同一时距窗内未检出频点的功率或噪声底。空白格的真实功率不能从这些点还原。[点级与像素级标注方法](https://arxiv.org/html/2307.06505#S3.SS3) · [聚合结果](sample_summary.json)

## 岸站、港区与民用导航近例

|公开项目|同一采集的资料和可读性|使用条件及对本问题的限制|
|---|---|---|
|台湾海洋观测 SeaSonde，成功大学等|2015 年论文用 AIS 检验船回波；2021 年研究在距离–多普勒谱中使用同场 AIS。后者数据声明明确仅可向通信作者申请。|同行评议论文证明该对应在实测上可做。没有经本轮确认可匿名复读的原始谱与对应参考对，论文开放获取不授予底层数据许可。[2015 论文](https://doi.org/10.1109/LGRS.2015.2487363) · [2021 论文及数据声明](https://www.mdpi.com/2072-4292/13/13/2453)|
|佛罗里达 Marathon 岸站，南佛罗里达大学|2019–2022 海洋研究档案同时列出带时间的 CSQ/CSS 距离–多普勒交叉谱和 AIS 校准报告，合计 235,042 个冷归档文件、832.9 GB。|AIS 用途为天线方向图检查；目录未提供可复现逐船匹配的同窗小样。仅核验档案描述，未取冷数据或核实配对使用条款。[GRIIDC 原始记录](https://data.griidc.org/data/U1.x843.000%3A0001)|
|Vigo 大学 SeaSondeR 岸站观测|前序从作者固定版本读过 5 份历年真实谱，各为 63 距离门 × 1,024 多普勒频点。随附 RUV 给出海流。|样例目录没有同观测船级标注；软件许可与样例的独立使用条件须按原始库说明核对。可独立核查轴和海浪峰。[作者数据入口](https://github.com/GOFUVI/SeaSondeR/tree/51278c94c77b6b55dc56e603a6c740b6ad6eb9f3) · [已有测量](../shore_rd_intake/RESULT_ZH.md)|
|汉堡 HAXR 港区岸站（DLR）|最新发布页列出 HDF5 中每个极坐标格的距离/方位边界、强度和时刻；同站每小时位置报告附匿名标识及极坐标。|档案为 CC BY 4.0。格点记录没有多普勒采样轴；仅核验发布格式与时间关联，未读行级位置。[作者档案及字段](https://zenodo.org/records/19824555)|
|韩国 MOANA 民用船载雷达|原文给 X 波段空间雷达图、W 波段极坐标图，以及同步传感器标定。极坐标图中的方位可换算到平面坐标。|SNU 与 Seadronix 发布为 CC BY-NC-SA 4.0。所述极坐标图缺少逐距离门的频谱轴；核验项目入口和论文。[作者项目](https://sites.google.com/view/rpmmoana) · [两类雷达的图像坐标](https://arxiv.org/html/2412.03887v1)|
|英国 STREAM，Gosport 码头|发布真实 79 GHz HDF5 及同步相机。前序在小窗生成 RD，实读同场相机帧与两套时钟。相机可见船及尾迹，公开记录未给每一目标的谱中位置。|此类数据适合重建和检查采集时序；同帧有船无法唯一决定哪一个谱峰受该船贡献。归档与可访问性沿用此前实测。[作者档案](https://zenodo.org/records/14215115) · [前序核读](../../sar_rd_cv_training_20261201/MARINE_DATA_AUDIT_ZH.md)|
|St Andrews 毫米波分类档案|大学发布 10 个原始 .dat，论文报告截取两秒、人工选含目标距离格，八类中的船类共 20 组。前序对最小文件的读取返回 HTTP 403；条目未列可复查的逐片段选格表。|原文件注明 CC BY。不能把整个录制的每个距离门赋船标签，也未核准全域漏检或虚警分母。[大学数据页](https://research-portal.st-andrews.ac.uk/en/datasets/machine-learning-based-approach-for-maritime-target-classificatio/) · [前序核读](../../sar_rd_cv_training_20261201/MARINE_DATA_AUDIT_ZH.md)|

## 复核与使用范围

查找词组包括 “SeaSonde HFSWR ship echo identification AIS data availability”、 “maritime radar range-Doppler boat ground truth repository”、 “coastal HF radar ship Doppler archived AIS”、 “civilian marine FMCW radar dataset annotated navigation” 和 “WaterScenes single frame radar annotations”。原作者库、机构档案、论文的数据可用性声明和实际文件分开核对；方法论文中可视化的谱图并不直接提供可重新评估的底层数据。仅汇总可按民用观测来源核实的条目。本轮未借助同场 SAR 做配对。

取得[作者样例](https://drive.google.com/uc?export=download&id=1j6BxP6tpaenYl8ADa9v-kC0I_jWob4Ji)后运行 `python check_sample.py sample.zip --output sample_summary.json`。读取程序只打开单帧雷达 CSV 与同名图像多边形，并校验 ZIP 摘要及选中成员的 CRC。第三方原始包、逐点数值、图像及附属定位记录不随仓库发布。[程序](check_sample.py) · [预设规则](PROTOCOL_ZH.md)
