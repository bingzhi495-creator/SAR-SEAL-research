# ESA 旧卫星海事原始回波与历史 AIS 的可得性

ESA 官方在线目录在 2009-01-01 至 2012-04-08 可返回 Envisat ASAR 与 ERS SAR 的原始回波产品标识、UTC 采集范围、公开足迹及官方交付 URL。对三个民用港区以固定检验点过滤目录原始多边形。点被目录足迹覆盖仅作为入场证据。实际可搜索水面仍需原生时钟、有效回波与水域相交后核定。[Envisat 原始目录](https://esar-ds.eo.esa.int/socat/ASA_IM__0P_Scenes) · [ERS 原始目录](https://esar-ds.eo.esa.int/socat/SAR_IM__0P_Scenes) · [脚本](catalogue.py)

| 港区 | ASAR 覆盖检验点产品／日期 | ERS 覆盖检验点产品／日期 |
| --- | ---: | ---: |
| San Francisco Bay | 80／79 | 11／9 |
| Long Beach | 123／91 | 38／38 |
| Newark | 2／1 | 31／28 |

Newark 两个 HH Envisat 产品都在 2010-07-26。可见的 UTC 采集段为 02:43:28.863—02:43:43.953 和 14:55:35.353—14:55:50.443。对目录给出的 37 个指定交付链接发送匿名 `Range: bytes=0-0`，35 个返回 HTTP 302 到 ESA 登录域，2 个因网络代理错误未确认。复查两个 Newark Envisat 产品，标识、时刻及 302 的登录目标均一致。仅核对响应头，未读原始回波。本轮未取得可生成 RD 的实际波形。[访问和采集回执](intake.json) · [两景独立核验](verification.json)

NOAA 官方 2010 年历史点按月与 UTM 区打包，公开点已抽稀到一分钟。另一官方入口已验证 Newark 对应的 2010 年 7 月 Zone 18 ZIP 的匿名精确 206。对象长 508,914,868 字节，只取末端 65,536 字节的目录，核对 62 个非目录成员。其中最大的文件为 Deflate 压缩的 320,621,536 字节地理数据库表。本轮未展开任何成员，未读取同期 AIS 位置或验证两景的船只总数。该时间分辨率适合筛选公共期次，具体匹配仍需核验时差及空间不确定度。此批媒体只作跨传感器数据准入，工程评分仍未进行。[NOAA 2010 官方说明](https://www.fisheries.noaa.gov/inport/item/48841) · [官方 ZIP](https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2010/07_July_2010/Zone18_2010_07.zip)
