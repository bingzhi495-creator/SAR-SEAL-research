# 威尔士 82C1 可疑固定地物的外部位置核验

对同次 Sentinel‑1 IW 母景多边形进行外部固定站点核对。从爱尔兰 Marine Institute 实读 M5 海洋浮标 2020 年 12 月 3 日 16–20 时 UTC 的 5 个小时报位。18:00 的显著波高为 **1.953 m**，档案质控旗标为 0。实测档所列站点落在雷达外接框内，却距精确原始母景多边形 **约 17.0 km**。这条海况观测不能用作场内精确的浮标位置。 [小时记录来源](https://erddap.marine.ie/erddap/info/IWBNetwork/index.html) · [几何复算](results.json)

爱尔兰政府的同一部署说明文本经度与其链接所指官方 CSV 的经度不同，相差约 **40.9 km**。按部署文字的位置计算，距雷达母景约 **58.7 km**。两个位置均不入场。这里保留两种来源和实际小时记录，未用任何一个位置赋予 RD 目标或虚警身份。 [该部署期的原始条目](https://data.gov.ie/dataset/y-observation-network-imdbon-deployment-of-weather-buoy-at-m5-celtic-sea-january-2020-september-2021/resource/1123c4de-d518-434f-8711-d0f7a2c1c782)

Cefas 发布的 South Pembrokeshire 与政府报告所列 Scarweather 名义固定站点均落在母景内。South Pembrokeshire 的站点资料记录上次采集之前一次重新部署为 **2020 年 11 月 6 日**。正式历史档的访问流程要求登入，本次没有读到过境附近的两站原始报位。它们目前只可作为待核实的固定非船候选。站点是否落入有效 RD 水面、是否产生可辨响应均须另测。 [South Pembrokeshire WaveNet 站点](https://wavenet.cefas.co.uk/details/SPEMBROKWN/INT) · [Scarweather 位置](https://assets.publishing.service.gov.uk/media/623358078fa8f504a99f7356/Appendix_1d_-_Water_environment.pdf#page=29) · [历史档访问说明](https://www.cefas.co.uk/data-and-publications/wavenet/data-download-procedure/)

结果没有使用船位、光学像素或雷达输出。正式指标未评分。运行 `python -B check.py` 可复算两种位置口径和小时观测条件。 [复算代码](check.py) · [复验](verification.json)
