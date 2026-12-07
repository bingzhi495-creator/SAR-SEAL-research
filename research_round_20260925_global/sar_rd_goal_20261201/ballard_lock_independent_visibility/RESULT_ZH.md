# Ballard 同次 AIS 与摄像记录的公开可用性

Sentinel‑1C 闸区突发起始是 **2026 年 11 月 30 日 02:01:35.543531 UTC**，即西雅图 **11 月 29 日 18:01:35.543531 PST**。官方过闸记录与该时间重叠。为缩小船舱及曝光时的位置不确定性，实测了 NOAA 当日公开对象以及摄像提供方的小型公开页面。 [船闸过闸与精确时钟](../ballard_lock_operational_native_candidate/RESULT_ZH.md)

- **AIS**。NOAA InPort 的年度记录当前实际覆盖 1 月 1 日至 6 月 30 日。实读其链接的 26,539 字节官方索引，列出 **181** 个每日 Zstandard 对象，最后一天为 6 月 30 日。最后一天实读首 8 字节，HTTP 206 且 Zstandard 文件签名正确；目标 11 月 30 日同系列对象返回 404。旧 ZIP、Parquet 及月航迹候选另查，目标均未读到位置数据，2024 旧路径的两个正对照均返回正确文件首字节。确认的是这些已测公开路径和当前归档的覆盖，年级目录标题无法证明 11 月已发布。 [NOAA 当前覆盖](https://www.fisheries.noaa.gov/inport/item/80362/full-list) · [NOAA 日档案索引](https://noaaocm.blob.core.windows.net/ais/csv2/csv2026/index.html)
- **摄像**。实读 LockPush 的摄像说明，计数在 9 月 4 日停止，历史计数仅白天运行。西雅图当日日落 16:20、民用暮光结束 16:55，早于目标时刻。Salmon Bay 码头发布的是附近水域直播和选取的船舶记录，完整公开记录页中没有目标日期的两种明文拼写。另一独立站仅介绍拟部署服务。三处均无已核实该时窗帧。日光限制仅用于排除 LockPush 历史计数，其他站点的录像或夜间观测能力未知。 [LockPush 观测范围](https://lockpush.app/cameras) · [Salmon Bay 公开记录](https://www.sbmc.com/interesting-traffic/) · [LockViewLive 当前说明](https://lockviewlive.com/) · [西雅图日照时刻](https://www.timeanddate.com/sun/usa/seattle?month=11)

本轮没有实际 AIS 报位或曝光帧供匹配，尚未获得当次原始回波及完整船舶清单。正式评分面积 **0 km²**。用 `python -B probe.py` 从小型公开读取重算，访问状态随发布变化。 [代码](probe.py) · [聚合回执](receipt.json)
