# Warnemünde 97AF 独立船位来源核验

2026 年 12 月 6 日 **16:52:20.960373–16:52:24.045763 UTC** 的 Warnemünde 突发，目前仍没有可独立验算并与回波位置匹配的同期船位。港口双视角相机提供过境前后的船舶存在旁证。此次实读新增的是丹麦 AIS 的发布延迟证据、港口停留统计的使用边界，以及一个可在后续扩展的民用研究船 GPS 来源。新增正式评价船舶 **0 艘**，可评分水域 **0 km²**。[ASF 突发](https://cmr.earthdata.nasa.gov/search/concepts/G4442603137-ASF.umm_json) · [双视角结果](../warnemunde_97af_optical_truth/RESULT_ZH.md)

## 目标日资料

- **丹麦官方 AIS。** 12 月 7 日匿名检查目标日和相邻对象。12 月 5、6 日的日档均返回 404，12 月 4 日的档案已发布，全长 650,014,247 字节。另有 6 个更早日期的正对照。7 个已发布对象的响应均显示在数据日后第 3 天的 00:16–00:19 UTC 写入。按这一观测规律，目标文件可在 12 月 9 日复查，仍需逐窗核验 Warnemünde 的实际报位覆盖。匿名读取 AIS Trail 数据源登记表，其丹麦输入正是同一官方日档，当时也标注只到 12 月 4 日。该轮只读取日档头部响应字段，未下载 ZIP。[丹麦官方说明](https://www.brs.dk/da/om-os/organisation/sikre-farvande/ais-data/) · [目标日档地址](https://s3.eu-central-1.amazonaws.com/aisdata.ais.dk/aisdk-2026-12-06.zip) · [AIS Trail 数据源登记表](https://api.aistrail.com/v1/sources)
- **港务与民用渡船。** 港务公开表记录到港分钟，运营方的跨河渡运页面提供约 4 分钟航程和约 20 分钟间隔。Voydar 暂存的到离港表有 10 条仍显示在港且登记开始早于突发的粗区间。对可从当时页面展示的离港时刻和舍入时长复算的闭区间，跨越突发中点的为 0。此动态窗口可能漏掉较早离港记录。统计依据是公里级 AIS 停留围栏，且公开表过滤不足 30 分钟的停留。三种记录都没有在目标秒内给出渡船位置，粗区间也未与相机中的船身份相连。[港务在港表](https://www.rostock-port.de/schiffsverkehr/schiff-im-hafen) · [运营方时刻](https://www.frs-weisse-flotte.de/fahrplan/warnow-faehre) · [Voydar 港区统计](https://www.voydar.com/port/dewar-warnemunde) · [围栏方法](https://www.voydar.com/methodology)
- **独立的德国气象局相机。** 实读 1,200 × 675 的西北向图像，画面标出 **16:50 UTC / 17:50 CET**。可见近处岸灯，雾中看不到可与港口相机互相识别的船体。标称曝光 15 秒。对应 EXIF 时刻是 **16:55:45.30**，发布响应的最后修改时刻是 **16:52:06 UTC**，三个邻近 EXIF 中均无时区或 GPS 时戳字段。独立画面支持当地钟面的时区对应和夜间低能见度，港口相机的历史快门偏差仍待校准。[DWD 相机目录](https://opendata.dwd.de/weather/webcam/Warnemuende-NW/) · [实际校验图的来源](https://opendata.dwd.de/weather/webcam/Warnemuende-NW/Warnemuende-NW_20261206_1650_1200.jpg)

## 可实检的独立船载 GPS

德国海洋调查机构的航次表和 PANGAEA 同时登记同一搜寻线索。民用研究船的 **EMB407 ShIPPeRS** 航次计划为 **11 月 30 日至 12 月 11 日**，Rostock 出发和返回。检查时它仍处在计划时段。PANGAEA 序列的该航次条目中无数据链接，按编号查询公开数据索引返回 0 条。已发布的同船多个历史航次具有基于船上多个定位传感器的 1 秒 DSHIP 校核轨迹，其导航来源与岸基 AIS 独立。航次计划不能确定船是否在目标时空窗。[德国 BSH 航次计划](https://www2.bsh.de/aktdat/dod/fahrtplanung/Borgese.htm) · [PANGAEA 船舶航次](https://www.pangaea.de/expeditions/bybasis/Elisabeth%20Mann%20Borgese) · [EMB407 公开索引](https://www.pangaea.de/advanced/search.php?q=EMB407)

作为前置实测，完整读取同船 **EMB404 与 EMB405** 的 10 分钟表，分别得到 **714 和 1,860** 个定位时刻。对照覆盖港口代表点的 ASF 双极化 IW RAW 母片，有 **4 和 12** 件返回。距母片时窗中点 ±900 秒且落在名义多边形内的 GPS 记录，出现在 **5 件**母片，最近点距港口代表点 **26.53 km**。这两份 10 分钟表在任一母片的实际目录时间内且距离港口代表点 3 km 内的样本数为 **0**。这一筛查可选出离港水域的单船定位验证线索，仍需分别核实 1 秒记录、真实采样区域和波形。10 分钟采样无法排除采样间隙里有船经过。未保存任何原始位置或报位值。[EMB404 10 分钟表](https://doi.pangaea.de/10.1594/PANGAEA.998863) · [EMB405 10 分钟表](https://doi.pangaea.de/10.1594/PANGAEA.998861) · [1 秒控制样例目录](https://doi.pangaea.de/10.1594/PANGAEA.998864)

`python -B probe.py new_receipt.json` 可重读公开资料和重算回执。港口在离港表和 AIS 发布截止日会随访问日期变化。源码只输出带时间的聚合和散列，实测没有下载 AIS 日档、1 秒整航次、卫星或岸雷达原始回波。[代码](probe.py) · [聚合回执](receipt.json)
