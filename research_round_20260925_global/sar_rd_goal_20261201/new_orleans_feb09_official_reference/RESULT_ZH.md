# 新奥尔良公开相位历史与同期独立船位核验

Umbra‑08 于 2025 年 2 月 9 日 **03:59:12.002628–03:59:22.217789 UTC** 掠过新奥尔良港区。这次首次实读同次公开 CPHD 的 **128 个有限且非零的 VV 复数样本**，同时核对 CPHD、SICD 和 STAC 的产品身份与时间，三方共同名义足迹 **24.666608 km²**。从 NOAA 全船型日档的有限实读中核得 **3 艘**较紧时序民船位于共同足迹，均无至少 1 kn 的报位速度证据。已读样本低于每景 4 艘的入场线。 [Umbra 官方开放对象](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/7eed79b0-ce73-4044-8a57-c775567e4168/2025-02-09-03-59-17_UMBRA-08/2025-02-09-03-59-17_UMBRA-08.stac.v2.json) · [实读与全船型匿名回执](result.json)

| 同期参照条件 | NOAA 全船型前缀，足迹内民船 | 完整货船及油轮日成员，足迹内民船 |
| --- | ---: | ---: |
| 实际发射时段直接报位 | 1 | 0 |
| 中心 ±30 秒内最近报位 | 3 | 0 |
| 中心两侧各 ≤60 秒内插 | 2 | 0 |
| 较紧三组去重并集 | 3 | 0 |
| 两侧各 ≤120 秒内插 | 3 | 0 |

官方 NOAA 压缩对象总长 203,508,681 B。在 ETag `0x8DE89A8EF9B2805` 下验收连续 **41,943,040 B**，解码 1,486,042 条完整报位。中心前后各 180 秒有 27,551 条全国记录，扩大的雷达包围盒内为 71 条。文件前缀未完成整个压缩帧。报告数与唯一船数有别，3 艘是该前缀的实测下界。另按 ZIP 成员精确范围和 CRC32 `5366942b` 验证公开归档的完整当日货船、油轮子集，1,345,174 个范围响应字节解出 137,460 条报位。扩框的 8 条没有在表列时序下入足迹。两条获取路径共享 NOAA 上游，后一结果只约束归档发布的类别和时窗。 [NOAA 元数据](https://www.fisheries.noaa.gov/inport/item/77594) · [完整子档发布](https://zenodo.org/records/22169952) · [独立复算汇总](map_and_complete_cargo_tanker.json)

市政地图的原图层查询未开放相应操作。由同一机构的另一个官方图层取得两个 `FCode=46000` 的河／溪多边形，再与雷达共同足迹相交，制图水面为 **2.037278 km²**，水岸缓冲内缩 20 m 后为 **1.903951 km²**。几何响应实际接收 384,542 个压缩字节。全船型内存报位在市政图层恢复前已释放，3 艘中有多少落入内缩水域仍未知。真实雷达可搜面积与 RD 船舶检出也未测，地图面积未计入工程分母。 [市政官方水域图层](https://gis.nola.gov/arcgis/rest/services/Basemaps/VectorSwitch/MapServer/6) · [USGS 水域分类](https://www.usgs.gov/ngp-standards-and-specifications/25k-recreational-ondemand-topo-cartographic-specifications-3)

`python -B verify_scene.py --first-map` 可复算原回波和全船型前缀，保留原图层调用状态。省去 `--first-map` 可以用现已证实可行的水层在同次运行中限定期船位。`python -B verify_map_and_complete_cargo_tanker.py` 可复算分段 CRC 与市政地图。所有船位、逐报记录与复数样本仅在内存处理，公开输出无逐船坐标或信号数据。三个正式确认仍未评分。
