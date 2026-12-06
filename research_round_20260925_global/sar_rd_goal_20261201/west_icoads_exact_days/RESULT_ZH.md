# 西非两个公开气象日档均未提供同期船舶位置

读取 NOAA／NCAR 的两个完整 ICOADS 日档，核对西非两次 2020 年普通开发过境。**两个过境时段内，ASF 的 SLC 名义足迹和旧 20 米实际搜域均无船载报告。** 扩至各自过境中心前后半小时仍是零。两天不同于先前法国气象档，实际完整读取了五个匿名字段，共 8,190,376 字节。当前强 RD 加早期历史目录后剩余的 229 条未关联报警，依然缺可用的独立身份。 [固定查询](PROTOCOL_ZH.md) · [时窗与公开产品](lock.json) · [匿名回执](results.json)

| ASF SLC 采集 UTC | 日档有效时空行数 | 名义足迹内整日船载报告 | 名义足迹内采集中／前后 30 分钟船载报告 | 旧 20 米实际搜域内整日船载报告 |
| --- | ---: | ---: | ---: | ---: |
| 2020-08-24 05:21:55–05:22:25 | 170,564 | 0 | 0／0 | 0 |
| 2020-09-10 05:30:04–05:30:34 | 170,679 | 1 | 0／0 | 0 |

九月唯一的名义足迹内船报距过境中心 **12,581 秒**（约 3 小时 30 分），在旧实搜海面之外。同日该足迹另有 24 条 PT 7 漂流浮标报告，其中一条距中心 15–30 分钟，旧实搜面内仍零。时段内各类型报告均为零。数据中 PT 5 为报告平台类别，气象报告按条计数，缺报告无法判断同期海面是否有船。[NOAA 日产品说明](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc:C01687) · [ICOADS 平台字段表](https://rda.ucar.edu/OS/web/datasets/d548001/docs/R3.0-stat_trim.pdf#page=13) · [八月日档](https://thredds.rda.ucar.edu/thredds/dodsC/files/d548003/netcdf_r3.0.2_2020/IMMA1_R3.0.2_2020-08-24.nc.html) · [九月日档](https://thredds.rda.ucar.edu/thredds/dodsC/files/d548003/netcdf_r3.0.2_2020/IMMA1_R3.0.2_2020-09-10.nc.html)

尼日利亚港务局的官方匿名船期页面实际返回 HTTP 200，解码 805,935 字节，28 个表中共核到 690 个日期字段，最早为 **2024 年 5 月 1 日**，目标两日均没有字段。页面可以读取预计到港、待泊和靠泊信息，所读公开页面未提供按 2020 年日期查询的表单，也没有逐船地理位置。历史官方网站仍保有较早个别日报，尚未取得两次过境的同期日报和位置。此次页面核查无法给西非剩余报警补身份。 [港务局公开入口](https://shippos.nigerianports.gov.ng/) · [官方日报原样例](https://nigerianports.gov.ng/wp-content/uploads/2019/09/Ships-Expected-Onne.pdf#page=4) · [网页匿名回执](port_snapshot.json)

原时窗、整个日档的观测维度和每条记录的 UTC 小时均有程序校验。复算可用 `python -B evaluate.py DATA PROJECT`，港务站点可用 `python -B probe_port.py` 复查当时公开状态。没有保存逐船、逐浮标、候选坐标或原始文件。正式独立验收未评分。[日档程序](evaluate.py) · [港务页程序](probe_port.py)
