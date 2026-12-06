# Kattegat、Hesselø 与 Kriegers Flak II 航摄时钟核验

既有目录筛查得到的 9 个同日同区航摄日期，共 17 个 Sentinel‑1 IW RAW 产品，均查得官方技术飞行日志及至少一个与相机序列同名的 GPS 或帧时间附件。限量读取 84 个相机关联附件的头尾，结合飞行日志的在测起止时刻构建保守包络。对未确认时区的记录，包络前后各放宽两小时。7 日共 13 个 RAW 产品在放宽后仍与包络相距超过 ±180 秒窗口。[丹麦能源署调查目录](https://ens.dk/en/energy-sources/ongoing-offshore-wind-tenders/preliminary-investigations-ongoing-offshore-wind-farm) · [回执](receipt.json)

| 航摄日 | 海区 | RAW 数 | 扩展包络后最近差/s | 航摄记录原样最近差/s |
| --- | --- | ---: | ---: | ---: |
| 2023-02-27 | Kriegers Flak II | 2 | 7123 | 14323 |
| 2023-03-04 | Kattegat / Hesselø | 1 | 3299 | 10499 |
| 2023-04-04 | Kriegers Flak II | 2 | 1003 | 8203 |
| 2023-10-18 | Kriegers Flak II | 2 | 0 | 4465 |
| 2024-04-06 | Kattegat / Hesselø | 2 | 671 | 7871 |
| 2024-04-15 | Kriegers Flak II | 2 | 449 | 7649 |
| 2024-06-21 | Kriegers Flak II | 2 | 0 | 218 |
| 2024-08-13 | Kriegers Flak II | 2 | 1711 | 8911 |
| 2024-10-12 | Kriegers Flak II | 2 | 1589 | 8789 |

两个剩余日期用正式调查工作簿 `Trip data` 的明示 UTC 统计起止字段完成核对。2023-10-18 的调查区间是 06:40:00–11:00:00 UTC，最近 RAW 时间差 4465 秒。2024-06-21 的调查区间是 05:21:08–09:45:06 UTC，最近差为 226 秒，超出阈值 46 秒。全部 17 个候选的已记录调查活动都没有通过 180 秒门限。June 的较窄差值来自相机时代的调查 UTC 字段，表中用于保守筛查的 218 秒来自飞行日志记录到分钟的 on-survey 起点。[正式调查 UTC 回执](published_utc_review.json) · [官方匿名数据入口](https://agis.energinet.dk/portal/apps/experiencebuilder/experience/?id=076151a9f31d433d9cce60e154af723e)

两日的完整公开飞机 GNSS 文件另行校验，2023-10-18 恢复 104 条有效 UTC 记录，范围 06:04:37–06:07:02，2024-06-21 恢复 830 条，范围 04:50:13–05:04:02。两段都比正式调查开始早，因此仅用于核对公开记录的 UTC 内容，无法单独描述飞机过境、全部飞行或海面的实际相机覆盖。调查时钟通过是必要筛查条件，海面评分还需独立覆盖和逐船核验。本次新增整景评分为 0。[飞机 GNSS UTC 回执](utc_review.json) · [NMEA RMC UTC 字段说明](https://docs.novatel.com/OEM7/Content/Logs/GPRMC.htm)

## 重放

Python 需安装 `requests` 和 `openpyxl`。旧航摄目录回执取自 `../rfinject_danish_digital_ecology_aerial/receipt.json`，也可给第一个命令指定同内容的发布副本。

```pwsh
python -B -X utf8 probe.py ../rfinject_danish_digital_ecology_aerial/receipt.json receipt.json
python -B -X utf8 verify_two_utc_logs.py
python -B -X utf8 check_published_survey_utc.py
python -B -X utf8 verify.py
```

仅在内存中读取获公开匿名访问的技术附件。没有保存完整第三方航摄工作簿、GPS 轨迹、影片、AIS、原生雷达载荷或逐对象标注。
