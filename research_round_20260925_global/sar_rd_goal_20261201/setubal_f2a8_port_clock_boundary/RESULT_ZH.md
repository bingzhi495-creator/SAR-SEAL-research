# 塞图巴尔港 F2A8 同次位置与独立船舶记录核查

**本次实读了 F2A8 近港原生回波，并找到覆盖四处港区锚点的同轨旁片 3133。港口公开逐船接口无法回读 2020 年 5 月 16 日的航次，尚未建立该日期的独立船位。** [匿名回执](receipt.json)

| 核查 | 实测结果 |
|---|---|
| F2A8 原生组 33，VV | HTTP 206/200 读取 **886,694 B**，距离匹配及慢时间 FFT 得 **32×512** RD。首脉冲 **06:34:35.597435 UTC**，对同次官方 IW3 突发 052_110390 差 **+5 μs**，直接计算最大相对误差 **1.091×10⁻¹⁵**。该官方足迹覆盖 0/4 港区锚点。 |
| 覆盖港区的官方 IW3 052_110391 | 足迹覆盖港务楼、内港、渡口水道与 Mitrena 船坞四处锚点。首时钟 **06:34:38.355707 UTC**，较 F2A8 名义终点晚 **1.355707 秒**。同轨原始旁片 **3133** 的目录时段是 **06:34:30–06:35:02 UTC**，其名义足迹也覆盖 4/4。 |
| 旁片 3133 波形 | ESA RFInject 检查的 5 个精确同名分组入口均为 404。ASF 原品试读 1024 B 的首跳为 307，本次未取得 3133 波形。 |
| 塞图巴尔港 APSS | 当前无筛选入口实返 35 条进港和各 34 条出港／在港。加上历史日期参数后逐字节与各自无筛选响应相同，全部明示 UTC 时刻均非目标日。ETA/ETD 是计划字段，实际报告点时刻和实际进港字段也纳入统计。 |
| NOAA ICOADS | 公开同日文件 **4,607,675 B**，有 **160,529** 条平台记录，F2A8 名义足迹全天 0 条。该档采集参加气象上报的平台，未覆盖的水域不能作为无船样本。 |

2020 年 5 月 23 日才恢复 Setúbal—Tróia 双体客船，暂停双体客船时车辆渡轮仍按缩减班次运营。运营和复航公告没有提供 5 月 16 日 07:34 葡萄牙夏令时的实际船位。项目的旧报告已用 CSIC 数据尝试同日导航，本轮新增港务、气象和旁片证据。 [港务数据](https://portodesetubal.pt/movimentacaoportuaria) · [同期复航公告](https://setubalmais.pt/carreiras-de-catamarans-para-troia-retomadas-a-23-de-maio/) · [NOAA 日档](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc%3AC01687) · [前序 CSIC 筛查](../iberian_open_fleet_admission/RESULT_ZH.md)

已知的 F2A8 组 33 回波和真正覆盖港区的旁片分开记账。本轮实测水域面积未建立，新增正式评分面积为 **0 km²**。使用 `python -B probe.py <普通目录缓存> receipt.json` 复算，跨环境读取 HDF5 可加 `--hdf-python <Python 路径>`。使用 `python -B verify.py` 离线核验。输出保留范围与时钟、来源回执及计数，港务完整记录和原始波形均未落盘。 [可复算结果](receipt.json) · [覆盖港区的同次突发](https://cmr.earthdata.nasa.gov/search/concepts/G3028455738-ASF.umm_json) · [原始旁片 3133](https://cmr.earthdata.nasa.gov/search/concepts/G1745785475-ASF.umm_json)
