# 智利巴塔哥尼亚 Sentinel‑1C 原始回波与船位核查

**新日期已实读原始复数回波和同日官方位置报告，暂无可配对的近时船位。** 2025 年 3 月 31 日的 Sentinel‑1C IW 采集可用于公开原始数据接入与仪器复算。当前没有合格船舶真值、实搜水域或正式检测成绩。

## 原始回波与同轨聚焦段

Copernicus 的 `S1C_IW_RAW__0SDV_20250331T094256_20250331T094329_001683_002CF3_C426` 记录了 09:42:56.908–09:43:29.308 UTC。标称图幅位于智利南部的岛屿及峡湾，覆盖 74.5469–70.1920°W、50.5418–47.9858°S。ESA Φ‑lab 公共数据的 `VH/burst_0/echo/c/0/0` 经验证完整返回为 187,892 B，从中解出 89×1,463 个实测复数样本，130,207 个均为有限值，129,726 个非零。该首段阵列的目录尺寸为 1,409×23,406，当前真正读取的是一个完整存储块。[ESA Φ‑lab 原始数据](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [Copernicus 数据目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(9484cbcc-c1d0-48d8-0de6-01075648256d))

Copernicus 的三个 SLC 母片 `183F/41E4/9DC9` 与同一轨道 `001683` 和 datatake `002CF3` 匹配。每个母片有 54 条实际查得的聚焦突发条目，VV 和 VH 各 27 条。用标称原始图幅及母采集起止做几何、时间交会，每个极化在三个母片分别保留 3、27、5 个突发。该结果描述目录范围。回波存储块到聚焦图像素的定位、实际水面及检测格支持尚未验收。[Copernicus 聚焦突发接口](https://documentation.dataspace.copernicus.eu/APIs/Sentinel-1%20SLC%20Burst.html)

## 同日独立官方报告

Sernapesca 同日公开四份报告，已完整流式核验全部 16,807,498 B 并解码 187,660 条地理坐标有效的记录。四份文件实际时间范围均覆盖 09:43 UTC。报告字段没有显式时区后缀，主分析采用智利官方项目方法说明的 GMT/UTC。另试将报表时间解释为 UTC−3，本场 ±10 分钟仍为零。四份报告是渔业船只与养殖相关船只的监控资料，船种及收报覆盖有限。[Sernapesca 报告入口](https://www.sernapesca.cl/informacion-utilidad/posiciones-geograficas-del-sistema-de-posicionamiento-satelital/) · [智利渔业主管机关项目方法](https://www.subpesca.cl/fipa/613/articles-122123_informe_final.pdf#page=97)

| 船队报告 | 完整解码位置 | 原始标称足迹内报告 | 原始中点 ±60 s 唯一键 |
| --- | ---: | ---: | ---: |
| 养殖船 | 109,223 | 27 | 0 |
| 手工渔船 | 57,576 | 16 | 0 |
| 工业渔船 | 12,722 | 0 | 0 |
| 运输船 | 8,139 | 0 | 0 |

足迹内 43 条原始报告有 21 条标作 Orbcomm、16 条 Iridium、6 条卫星 AIS。按可辨认广播键去重，±30、±60、±180、±600 秒和原始采集起止均无可用报告。±1 小时仅有同一运动船的 3 条位置，最接近的一条在中点前 1,699.108 秒，约 28 分钟 19 秒，缺少近时双侧报告，无法为本景确定船位。没有把无报告当作空海或真实虚警的证据。

## 其他原始样例的实测访问

MPC 2026 年发布的解码附录新增 `S1C_IW_RAW__0SDV_20260312T044558_20260312T044631_006726_00D957_D0EB`，官方目录记录 04:45:58.628–04:46:31.028 UTC，标称图幅在乍得湖周边内陆。匿名起始和尾部 Range 均返回 HTTP 200，实收相同的 64 字节 ZIP 起始前缀，未验证任何波形。EOPF Level‑0 官方测试包匿名请求为 401，样本 STAC 查询测试的 Level‑0 路径为 404。ESA 无 FDBAQ 档案的官方 CDSE S3 路径实测 403，原论文说明此次采集模式只有 SM 和 EW。[MPC 解码附录说明](https://sar-mpc.eu/test-data-sets/) · [EOPF 原始测试包说明](https://l0.pages.eopf.copernicus.eu/l0/main/sum/tutorials.html) · [无压缩数据原论文](https://doi.org/10.3390/rs18213682)

复现文件 `probe.py` 和 `catalog_screen.py` 只保存聚合回执。原始位置及身份用于内存内匿名统计，波形用于验证有限值和块尺寸。没有将船只身份、单点位置或波形写到磁盘。
