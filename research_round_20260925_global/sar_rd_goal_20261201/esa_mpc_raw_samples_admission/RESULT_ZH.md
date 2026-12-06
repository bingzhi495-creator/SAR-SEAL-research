# Sentinel‑1 官方原始样例与独立人工船舶标注的准入核验

验证了新的匿名原始回波入口。ESA 的 SAR Mission Performance Cluster 指向公开的 T‑Systems 对象存储，支持精确 HTTP 206 读取。对原生 Sentinel‑1A IW 场景 A50C，直接读取内嵌 SAFE 两个极化的测量段，验证了共 **10 个完整雷达源数据包**。其足迹位于巴西内陆。新版官方示例的 Sentinel‑1C IW D0EB 覆盖内陆乍得湖区域。当前没有从这些样例取得可开展民用海域盲评分的配对场景。[发布入口](https://sar-mpc.eu/test-data-sets/) · [实读回执](results.json) · [2026 版规范第 13 页](https://sentiwiki.copernicus.eu/__attachments/a_ceadcd1c956d52abe584de88b7d34fc692e82361463a561c2719dad65dc9f966/COPE-GSEG-EOPG-TN-15-0005-S1-L0-Data-Decoding-Package-2026-2.0.pdf?cb=e0b68305f425d1eee7dcf48244c2336d#page=13)

| 样例 | 直接读取 | 对工程验收的适用性 |
| --- | --- | --- |
| 2020-06-08 S1A IW A50C | 发布 ZIP 为 15,280,586,762 B。外层与内层 ZIP 目录、小段测量合计读取 200,294 B。双极化各读取压缩段 98,304 B，并核验 4 和 6 个完整 CCSDS 包，共 174,192 B 完整包。 | 真实同链 IW 输入可用作解码回归。原生目录北纬全部为负，且经度 −69.7435 至 −67.1059，位于巴西内陆。 |
| 2020-06-15 S1B S3 F3E6 | 发布 ZIP 为 17,704,147,508 B，实读 3,362 B ZIP 目录及内嵌 SAFE 元数据，确认双极化测量构件。 | 南印度洋条带模式，未读取信号，也未配到同期独立船位。 |
| 2026-03-12 S1C IW D0EB | ESA 文件库当前正式附录地址返回 HTTP 200 与 ZIP 本地文件头。服务忽略本次字节范围，只读取 256 B 即关闭。旧编号链接返回 404。新版规范列出 D0EB 及 S1A S5 D98B。 | ASF、Copernicus 在线目录均指向内陆乍得湖区域，D0EB 测量成员尚未实读。 |

[A50C 发布 ZIP](https://sar-mpc.eu/files/S1A_RAW_Decoding_sample_20200608.zip) · [F3E6 发布 ZIP](https://sar-mpc.eu/files/S1B_RAW_Decoding_sample_20200615.zip) · [ESA 当前附录](https://sentiwiki.copernicus.eu/__attachments/a_f572669102367ee701c9d0dcb7a31856f75b36aa896a0d49719b6b6faafd27bb/DI-MPC-TN-0474-S1-L0-DecodingPackage-v2.0-appendix.zip) · [D0EB 原生目录](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G4077314455-ASF)

## OSSDD 的原始母景身份

从上海交大原 OpenSARShip v1 官方 ZIP 目录恢复 41 个公开 IW 产品全名。再从 OSSDD 作者 ZIP64 定位 `metadata.csv`，实读 143,728 B 压缩数据并核对完整展开长度 1,431,254 B 与 CRC-32 `4f602607`。15,161 个裁片有 39 个四位前缀，其中 38 个能唯一对应一个原产品后缀。前缀 `8240` 与原档没有完全相同的后缀，保留未映射。原档 41 件采集都在 2015 至 2016 年，与 145 件普通 RFInject 目录的同星、同绝对轨道、同条带且时间相交的配对数为 0。[OpenSARShip 原发布页](https://opensar.sjtu.edu.cn/) · [OSSDD 固定提交](https://huggingface.co/datasets/sylviaHoch/OpenSARShip-Ship-Detection-Dataset/tree/46cee3d) · [关联回执](ossdd_join.json)

作者论文描述按母景分组。当前发布版训练与测试共用四个可唯一对应原母产品的后缀 `a7b3`、`c7e0`、`e9f8`、`ef1c`。训练与验证、测试与验证均无共用前缀，三个划分中也没有共用完整裁片文件名。四件原母产品与 Copernicus 目录一致。公开元数据尚不足以判断裁片像元、重建所用 GRD 和实际原文模型的完整训练清单是否重合。[OSSDD 原文 §§4–5](https://arxiv.org/html/2608.01963v1#S5) · [关联回执](ossdd_join.json)

本项目独立选择的 14 个源产品全部排除了这四个前缀，内部源训练 11 个产品与源留出 3 个产品的日期及同次采集交集均为 0。此前直接向 2020 年 RD 迁移的 360 个源训练窗和 112 个源留出窗来自这 14 个源产品。适配实验沿用这一初值。另一条中心热图支路复用同一选样的 118 张训练与 35 张留出裁片，此前 2020 年及 2024 年配对检索继承该中心特征。四个共享前缀的排查未发现上述项目实验受其影响。[项目来源核验](../ossdd_source_registry/RESULT_ZH.md) · [直接迁移](../ossdd_source_transfer/RESULT_ZH.md) · [适配实验](../ossdd_adaptation/RESULT_ZH.md) · [配对特征](../paired_feature_external/RESULT_ZH.md)

LS-SSDD 五个历史作者测试场景仍以已有明确 GRDH/RAW 关联为准。此处官方 RAW 样例地址仅证明样例读数，未覆盖那五件产品。MMDEC 的直接 AIS 和法国民用海事事件也是独立参考入口。既有时空筛选显示已公开可读的 RFInject 普通过境与 MMDEC 区域无交集，MMDEC 的 SatShipAI 产物保留为模型标注。[LS-SSDD 准入](../ls_ssdd_whole_scene_l0_admission/RESULT_ZH.md) · [MMDEC 发布](https://zenodo.org/records/17491518) · [区域筛选](../new_public_reference_intake/RESULT_ZH.md)

运行 `python -B probe.py OUTPUT.json` 和 `python -B orthogonal.py ORDINARY_RFINJECT_NAMES_JSON PROJECT_SOURCE_REGISTRY_JSON OUTPUT.json` 可复算。没有落盘测量、人工框、原始裁片或个体船位。新的工程验收船舶真值为 0 条，整景覆盖为 0 km²。没有运行训练和候选评分。[原始样例脚本](probe.py) · [母景配对脚本](orthogonal.py)
