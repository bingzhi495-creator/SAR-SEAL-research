# 西非三景的公开海面多普勒读取与速度约定

本轮尝试补齐 2020 年 7 月 24 日、9 月 10 日和 7 月 19 日的同次 Sentinel‑1 IW Level‑2 OCN RVL。三个日期的 Copernicus 名义目录身份均已有核对。7 月 19 日对应相邻两片，其中一片读取失败会使该日整景聚合待定。运行仅准许公开 CEDA ZIP 的目录及一个 VV NetCDF 成员，单个产品最多读 8 MiB，仅存内存。筛选和统计未打开对象标签。

| 日期和范围 | 原点落在名义多边形 | 原点和四个移位均在名义多边形 | 原生 OCN 实测 |
| --- | ---: | ---: | --- |
| 7 月 19 日整域 | 265/265 | 265/265 | 既有运行记录原点 59/265，东、北、西、南各 68、50、96、113。本轮成员读取未完成 |
| 7 月 24 日整域 | 131/131 | 120/131 | 本轮成员读取未完成 |
| 8 月 24 日整域 | 207/207 | 182/207 | 既有运行原点 175/207，全部五点 98/207 |
| 9 月 10 日整域 | 580/581 | 502/581 | 本轮成员读取未完成 |

7 月 19 日的既有原点覆盖和四个方向各自的计数不足以推算共同支持。9 月 10 日的隔离域随实际原生格网读取同时核查。8 月 24 日来自独立历史观测回执。 [名义覆盖](../west_ocn_radial_background/nominal.json) · [既有实测与范围](../west_ocn_radial_background/RESULT_ZH.md) · [本轮机器回执](measurement.json)

## 匿名入口实测

- CEDA HTTPS 在三个日期的分段试验中都未完成数据响应。单独用 32 字节获取测试，新日期和此前可读取的 8 月 24 日对照均出现连接或响应超时。浏览器可回读官网的目录首页，官方状态页未显示当前事件。本次结果限定为本轮机器的下载路径。匿名 FTP 连接成功，该入口列出的三项 NEODC 数据中没有 Sentinel‑1。 [CEDA 官方下载入口说明](https://help.ceda.ac.uk/article/4431-ceda-archive-web-download-and-services) · [服务状态](https://www.ceda.ac.uk/status/)
- CNES GEODES 的官方 STAC `PEPS_S1_L2` 有历史 OCN。以原采集窗口前后约两分钟查询，7 月 19 日和 7 月 24 日返回 0 项，9 月 10 日返回 6 项，未见绝对轨道 `034292`。7 月 24 日的全天查询存在其他产品。按 GEODES 公开路径进行短读测试时，其 S3 下载端点出现超时或连接错误。这些结果限定为所测试的入口和查询条件。 [CNES 产品](https://geodes.cnes.fr/projects/peps_s1_l2/) · [官方端点与 STAC 字段](https://geodes.cnes.fr/metadonnees-offertes-par-lapi-stac-de-geodes/)

## 频移、径向速度和误差如何核对

ESA 的 2015 ATBD v1.7 §4 和 §5.7 式 (27) 用双程 \(\lambda/2\) 将 Hz 变为斜视线速度量级，并说明当时的处理把有限精度的几何和天线偏指项设零。SentiWiki 的处理概览描述几何和指向偏差校正。将说明对应到具体归档 IPF v3 成员，需要逐单元检查。对水平地距向流速，才在所采用的视线地面投影模型下另除以 \(\sin\theta\)。产品中的估计标准差还需独立核对斜距比例及其假设，未量化的系统偏差由外部验证约束。 [ESA 算法定义式 (27)、(34)](https://sentiwiki.copernicus.eu/__attachments/1673968/S1-TN-NRT-53-0658%20-%20Sentinel-1%20doppler%20and%20Ocean%20Radial%20Velocity%20%28RVL%29%20ATBD%202024%20-%201.7.pdf?inst-v=b88bce31-6a7b-41d2-99d5-181e8ab7e5d5#page=24) · [ESA 处理概览](https://sentiwiki.copernicus.eu/web/s1-processing)

既有 8 月 24 日的独立汇总给出整域 `rvlDcObs`、`rvlDcGeo` 和 `rvlRadVel` 中位数约 34.397 Hz、0.639 Hz、−0.938 m/s。按 5.405 GHz 用负号和 \(\lambda/2\) 换算，直接用观测频移得到 −0.954 m/s，减几何项后为 −0.936 m/s。隔离域同样比较得到 −1.155 和 −1.127 m/s，实际产品中位数 −1.127 m/s。三个字段都是边缘中位数，数字仅支持优先核查负号与几何项。逐单元配对的残差和 RMS 留待完成原生字段读取。 [既有逐范围聚合字段](../west_ocn_radial_background/measurement.json)

复算程序沿用之前的原分数门槛、2.5 km 最近海格要求及东西南北各 8 km 对照。在有同一组字段的独立原生中心格上，穷举正负号、LOS 或带入射角的地距、几何及天线项的不同组合，同时报告平均残差、RMS 及绝对残差 90 分位。另用统一样本比较速度 STD 与频移 STD 的两种比例。已用内存中的合成例核对符号、量纲、重复格去重和空支持。实际负号、几何项及 RMS 仍以原生格结果为准。

```text
python -B -W error ocn_day_audit.py DATA PROJECT --days 20200724 20200910 20200719
```

程序在每次尝试后保存聚合回执。`sample_day(data, project, day)` 可在复算程序中使用同一套候选、偏移和海格掩膜，返回内存数组及公开来源回执。
