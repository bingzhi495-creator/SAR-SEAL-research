# Warnemünde 97AF 港口双视角光学旁证

2026 年 12 月 6 日的公开港口档案在 Sentinel‑1 突发前后的相机帧中确实拍到民用船舶。南向在前一帧可辨认载车渡船，北向的近西岸停靠船体可在前后两帧辨认。正式可评分水域仍为 **0 km²**，可提交给雷达报警做逐船匹配的已定标船位为 **0**。相机时间只核到本地时区和显示帧序列，夜间雾和眩光限制了可见范围。

## 突发与相机时钟

- 采用 ASF 的 `G4442603137-ASF` IW1 突发 311771，覆盖 **16:52:20.960373–16:52:24.045763 UTC**。港口两视角档案各自解码，可读钟面的 11 个共同采样时刻逐一一致。突发在 **17:51:59** 和 **17:52:29** 两个显示时刻之间。采用 CET 时，前帧距突发起点 **21.960 s**，后帧距突发终点 **4.954 s**。这些差值针对 ASF 的完整突发，尚未计入相机的时钟偏差。[ASF 突发元数据](https://cmr.earthdata.nasa.gov/search/concepts/G4442603137-ASF.umm_json) · [Rostock Port 双相机](https://www.rostock-port.de/livecam) · [此前南向原生样本回执](../warnemunde_dual_shore_camera_native/near_97af_transport.json)
- 在同一南向相机 10 月 25 日季节回拨夜的公开实帧，报告列出的回拨前、后两段，MP4 样本序号随显示时钟均增加约 **6 个/分钟**。在显示 **02:14:59–02:56:59** 段则为 **11.976 个/分钟**，多张画面出现相同秒标。该结果符合档案在本地时钟回拨的 02 时额外保留一个小时的影像。德国 PTB 的法定时间资料独立确认冬季 **CET = UTC + 1 小时**，夏令时结束时 02 时重复。当前网络图像回包另有 UTC 文件时戳，未发现能校验历史快门的时间字段，因此相机 UTC 偏差上限仍待验证。[10 月档案回读和分段速率](clock_evidence.json) · [德国 PTB 法定时间资料](https://www.ptb.de/cms/fileadmin/internet/publikationen/broschueren/About_Time_2019en.pdf#page=3) · [当前相机 HTTP 时间回执](live_clock.json)

## 船体和固定地理旁证

- 南向 17:51:29 与 17:51:59 可看到一艘有甲板、护栏和车辆的渡船，画面中相对近岸渡口位置发生变化。17:52:29 的近岸眩光与边缘遮挡使同一船体无法再可靠辨认。北向 17:51:59 和 17:52:29 都能辨认西岸泊位一艘船的船体和上层建筑。两视角分别记录到画面内有船，未建立跨视角同一船身份，雷达接收秒内的逐船定位也未获独立验证。[北向回执](north_bracket.json) · [港口双相机](https://www.rostock-port.de/livecam)
- 用州级正射影像查验两岸渡口，并用公开渡运线路和 ASF 突发多边形在 ETRS89 / UTM 33N 复算。两端之间的绘图线路长 **342.545 m**，全长在 ASF 名义覆盖内，距最近边界超过 **9.26 km**。线路向两侧各扩展 40 m 或 80 m 的地理包络面积分别为 **0.03242 km²** 和 **0.07486 km²**，也在突发覆盖内。包络包含岸边陆地，仅用于核验渡口地理关系。相机内外参、船体水线位置或相机可查全区域均待验证。[州级正射影像服务](https://www.geodaten-mv.de/dienste/adv_dop) · [公开静态渡运线路](https://www.openstreetmap.org/way/15701714) · [重叠面积和来源回执](geometry.json)

## 复算

下列命令从本目录执行，输出只含回执、公开固定地理和聚合数字。第一条读北向档案的 MP4 头和对应 H.264 帧所需字节，实际各返回 HTTP 206，共 **1,140,623 字节**。第二和第三条重查南相机回拨前后片段。完整回拨核对的额外锚点及散列在 `clock_evidence.json`。暗光船体和可见性判断来自实际解码画面的人工核读。

```text
python -B probe.py north_transport_recheck.json --mode bracket --anchor 3450 --count 33
python -B probe.py dst_before_recheck.json --mode bracket --video 17929086722608702 --anchor 6694 --count 45
python -B probe.py dst_after_recheck.json --mode bracket --video 17929086722608702 --anchor 7202 --count 42
python -B geometry.py geometry_recheck.json
```
