# 西非历史非船目录的时点核查

上一轮两日历史规则减少了开发域的报警。本次复核发现，五期早期记录的 **2020 年日期来自 Sentinel‑1 产品采集日期**。筛查程序从 SARFish 的 `SLCvalidation.csv` 读标签，以明确类别和置信度形成非船证据。该 CSV 的字段没有标签生成或发布日期。现有公开记录未证明这个衍生标签文件在 2020 年已经可用。先前结果可表述为按采集日向前的历史标签回放，部署时能否取到同一目录仍需核验。[原历史规则及目录源](../historical_site_replay/study.py) · [此前报警结果](../native_confirm_error_strata/RESULT_ZH.md)

## 标签时间线

| 证据 | 可由公开来源核验的时间 | 能确定的范围 |
| --- | --- | --- |
| 五期原始采集 | 2020-04-07、04-21、05-11、05-14、06-30 | 这些日期先于七月开发校准和八、九月应用。记录是观测时间。标签发布不继承这个日期。 |
| xView3 原始类别标签 | 创办方白皮书标 2021-08-31，作者论文记录竞赛为 2021 年 8–11 月 | 竞赛向参赛者提供训练和验证标签。白皮书区分官方检测、广播关联和人工核验的来源。该公开活动在研究的两个应用日之后。[白皮书](https://iuu.xview.us/xview3_dataset_whitepaper.pdf) · [作者数据论文](https://papers.nips.cc/paper/2022/file/f4d4a021f9051a6c18183b059117e8b5-Paper-Datasets_and_Benchmarks.pdf) |
| SARFish 的 SLC 验证分区 | 作者仓库的影像分区提交记为 2023-11-09，论文收录于 WACVW 2024 | 标签继承自 xView3，作者指南将下载地址指向 xView3 网站。现行指南的标签链接回查为 404，本次未获得精确到该 CSV 的最早公开时间。2023-11-09 是影像分区提交时间。[作者仓库指南](https://github.com/DIUx-xView/SARFish#6-download-the-sarfish-labels) · [影像数据库公开历史](https://huggingface.co/datasets/ConnorLuckettDSTG/SARFish/commits/main) · [作者论文](https://openaccess.thecvf.com/content/WACV2024W/CDL/papers/Luckett_The_SARFish_Dataset_and_Challenge_WACVW_2024_paper.pdf) |

## 评估前已发行的海图证据

IHO 公函记录，尼日利亚拉各斯港纸海图 NG2501 第 1 版于 2019-01-22 发行，第 2 版于 2020-04-06 发行，公函还提供订购、月度改正与电子海图维护路径。尼日利亚港务局有正式标注 2020-01-13 发布的《航海通告》01/2020，内容是锚地区域与海图改正，并非逐个固定设施的点要素。公开资料支持当时已有区域海图。本次未取得可大量读取、带当时版本的固定设施点表，现有港口海图也没有证实能覆盖外海实验区。官方水道测量机构的 2019 通告完整 PDF 下载尝试超时。该版海图和通告均没有进入候选评分。[IHO 版本公函](https://iho.int/uploads/user/Inter-Regional%20Coordination/RHC/EAtHC/ChatINTChart/006-DMI-REX-%20region-G-ICCWG-CL-01_2021-FR-EN_20210215.pdf#page=3) · [尼日利亚港务局原通告](https://nigerianports.gov.ng/wp-content/uploads/2020/01/LAGOS-PILOTAGE-DISTRICT-NOTICE-01-OF-2020.pdf#page=1) · [机构存档](https://nha.gov.ng/wp-content/uploads/2024/12/NOTICE_2019.pdf)

## 回顾性设施源的实测覆盖

Global Fishing Watch 作者公告将可下载全球固定基础设施目录发布日标为 **2024-06-27**，其历史观测覆盖起于 2017。OOGPs 创作者的开放矢量文件发布日为 **2026-01-23**。本文实读该作者归档的全部年份点表，校验 977,565 字节文件及原作者 MD5，共 9,334 个全球全年份记录。作者另外提供的 2023 年快照含 5,358 个点，未用于本次重叠统计。用原 UTM 格网将点中心落入 20 m 有效海面格，只保留匿名合计。配对掩膜的格数精确复现既有开发报告，且所有配对中心均在仅回波掩膜内。[GFW 发布记录](https://globalfishingwatch.org/platform-update/2024-june-data-download-portal-global-dataset-release-fixed-infrastructure-detections-from-sentinel-1-and-sentinel-2/) · [OOGPs 原档案](https://doi.org/10.5281/zenodo.18350974) · [复算源码](overlap.py) · [实测汇总](overlap.json)

| 开发采集 | 配对有效海面内中心 | 仅回波有效海面内中心 | 两掩膜内均有 2019 及 2020 年存在标签 | 具 2019 及 2020 标签且明确安装月早于 2020 年 7 月 |
| --- | ---: | ---: | ---: | ---: |
| 2020-08-24 | 24 | 24 | 8 | 0 |
| 2020-09-10 | 33 | 34 | 11 | 0 |

年度标签表明回顾性抽取在相应年度找到证据。原作者使用 Sentinel‑1 月均值和年合成识别设施，并利用 Sentinel‑2 辅助检查。年度汇总可含目标采集之后的影像，月级安装或拆除也是统计估计。由于原始观测与本研究部分共享 Sentinel‑1，不能据该目录宣称完全独立的传感验证。安装月份缺失不意味着当时不存在设施。只计落入海面的目录中心，没有与任何报警做匹配、删减或重评分，三个正式确认仍未读取。[作者方法与时间精度](https://doi.org/10.5194/essd-18-6545-2026)

复算用 `python overlap.py DATA PROJECT`。DATA 为普通开发缓存，PROJECT 为原研究模块根。两次仅回波掩膜文件存在时会同时核对，否则只生成配对掩膜合计。作者档案在内存中解包，临时 GeoPackage 用完随即删除。公开产物不保存原始目录、地点坐标或设施标识。
