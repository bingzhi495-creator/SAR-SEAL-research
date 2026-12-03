# Sentinel‑1 IW 独立反射器坐标核验

已核验 Geoscience Australia 发布的 Surat Basin 40 枚反射器顶点。官方表提供 GDA2020／GRS80 经纬高、地固 XYZ、速度和指向，2020 年记录基于 2018 年现场测量。将这些顶点、CEOS 全球数据库的 55 个公开点和英国地质调查局的 16 个公开点，分别与 RFInject 当前公开元数据的 145 个母景多边形做点面相交。三个目录各得到 0 个相交。两套 CEOS 目录可能重复。此核验用于判断 RFInject 入场，覆盖范围限于所读版本和坐标目录。[GA eCat 144217](https://ecat.ga.gov.au/geonetwork/srv/api/records/c7bdc9d0-0a2a-4cb9-8224-0f0bb2bd7c37) · [CEOS SAR 参考目标数据库](https://calvalportal.ceos.org/fi/web/guest/point-distributed-targets-db) · [RFInject 母景索引](https://huggingface.co/datasets/RFInject/v1)

Wettzell 仍有两个已核验覆盖站点的 RFInject 母景。ESA FRM4SAR 文件记载两枚反射器均以独立棱镜测量其顶点，局部求解精度约 1 mm。它指向的 IERS 站网联测报告发表于 2005 年，早于两枚反射器在 2011 和 2013 年的启用。公开文件已核实测量存在，顶点的地固 XYZ 和坐标历元仍待独立证据。[ESA FRM4SAR，第 25–26 页及参考文献 36](https://calvalportal.ceos.org/documents/10136/11045/UZH-WP100-CALVAL-SETUP_v103.pdf/32295878-10d2-4a72-bb6f-e8353619e771#page=25) · [DLR 安装时序](https://elib.dlr.de/89405/1/p993-balss.pdf#page=2)

匿名实读巴伐利亚测绘部门的 20 cm 正射影像。2024 年影像日期为 7 月 30 日，距雷达采集 27 天，实读 269,342 字节。与 2010 年 7 月 8 日及 2026 年 5 月 2 日的同范围影像比照可见多处小型构筑物，亚米级顶点身份及其椭球高仍待确认。图像临时副本已清理，保留下载日期和摘要供复核。当前实验未读取雷达波形，独立时延迁移得分为空。[巴伐利亚官方正射影像服务](https://geodaten.bayern.de/opengeodata/OpenDataDetail.html?active=SERVICE&pn=dop20rgb) · [Wettzell 原始回波预算与生产时标](../wettzell_calibration_admission/RESULT_ZH.md)
