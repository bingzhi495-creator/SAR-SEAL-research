# 2025-08-16 长滩港公开同次采集的预锁

实读 Umbra-10 的公开 CPHD 头、XML 和部分 PVP，证实全发射窗内有 1 艘货船或油轮直接报位。三个预选 64 脉冲短窗各有 0 艘同期直接报位。按参与报位速度均至少 1 kn 的条件，所有本轮统计均为 0。这个案例可以用于后续静态或低速条件下的同次几何核对。运动船检出和整景误警率仍缺独立参考分母。[公开采集条目](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/3cdd6b5c-3ea7-4835-934f-a680416838a7/2025-08-16-06-13-06_UMBRA-10/2025-08-16-06-13-06_UMBRA-10.stac.v2.json) · [AIS 作者数据](https://zenodo.org/records/22169952)

## 同次产品与时钟

公开 CPHD 匿名范围返回 206。头、XML 及五次 PVP 范围共 99,633 字节。VV 通道包含 92,488 个矢量，每个矢量含 72,900 个 CF8 复数，PVP 每矢量 376 字节。XML 的发射时限与首尾 PVP 一致。以 `Global/Timeline/CollectionStart` 和真实 `TxTime` 相加，得到 UTC **06:13:00.002143955–06:13:12.170567864**。目录名义间隔为 06:13:00–06:13:12.400 UTC。三段和首尾共 200 条抽检 PVP 的 `SIGNAL` 均为 1。SICD 与 GEC 公共副本各验了开头 32 字节与 HTTP 206。[CPHD](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/3cdd6b5c-3ea7-4835-934f-a680416838a7/2025-08-16-06-13-06_UMBRA-10/2025-08-16-06-13-06_UMBRA-10_CPHD.cphd) · [SICD](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/3cdd6b5c-3ea7-4835-934f-a680416838a7/2025-08-16-06-13-06_UMBRA-10/2025-08-16-06-13-06_UMBRA-10_SICD.nitf) · [GEC](https://s3.us-west-2.amazonaws.com/umbra-open-data-catalog/sar-data/task-data/3cdd6b5c-3ea7-4835-934f-a680416838a7/2025-08-16-06-13-06_UMBRA-10/2025-08-16-06-13-06_UMBRA-10_GEC.tif)

| 预定短窗 | 起始矢量，零起算 | 实际首尾发射时刻 UTC | PVP 平均脉冲间隔 | 全距离 CF8 字节 |
|---|---:|---|---:|---:|
| 20% | 18,465 | 06:13:02.442773–02.451086 | 131.945 µs | 37,324,800 |
| 50% | 46,212 | 06:13:06.096313–06.104594 | 131.445 µs | 37,324,800 |
| 80% | 73,958 | 06:13:09.739565–09.747832 | 131.213 µs | 37,324,800 |

短窗起点按 `floor(N × fraction) − 32` 固定。预定读取三段共 111,974,400 信号字节。按 `35,443,456 + start_vector × 72,900 × 8` 给出三段各自的首字节偏移。短窗时钟、文件范围与候选评估角色已记录，本次信号读取为 0 字节。[CPHD 处理和产品说明](https://docs.canopy.umbra.space/docs/delivered-product-types) · [机器可读回执](intake.json)

## 独立水域的预定分层

以 2024 年美国 Census TIGER/Line `AREAWATER` 两县官方档案与目录足迹相交，EPSG:32611 足迹为 24.994601 km²，其中水域 13.042497 km²。水域内缩 20 m 后为 12.196778 km²，内缩 50 m 后为 10.950048 km²。洛杉矶县 6 个面与足迹相交，橙县 0 个。水域由预先存在的地图给出。实际 RD、反向和聚焦共同网格的有效面积须在盲锁时以共同有效单元计算。当前边界有近岸、时间差和水位影响。[TIGER/Line 2024 AREAWATER](https://www2.census.gov/geo/tiger/TIGER2024/AREAWATER/)

USGS National Hydrography Dataset 的大比例尺水体切片有 8 个要素实际触及足迹，合计 0.003339 km²。该服务显著缺少港外海水面。NOAA 现行港图 `US5CA62M`、`US5CA61M` 分别在公开范围响应中验证为 730,709 和 390,861 字节，均验到 ZIP 头。本轮独立水域面积采用已验 TIGER/Line，NOAA 图件保留为另一个可复算来源，尚未解析 S-57 水域面。两 NOAA ENC 图的真实适用范围以 NOAA 港区测深正式报告为准。[USGS NHD](https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/12) · [NOAA 测量 H13198](https://www.ngdc.noaa.gov/nos/H12001-H14000/H13198.html) · [NOAA ENC US5CA62M](https://charts.noaa.gov/ENCs/US5CA62M.zip) · [NOAA ENC US5CA61M](https://charts.noaa.gov/ENCs/US5CA61M.zip)

## 参考分组与下一次对照

同日公开货船和油轮分区验读 1,466,764 压缩字节，成员 CRC 为 `394d38ed`，共 142,819 行。作用域为单一目录足迹，暂未与有效雷达网格相交。正速度筛选依据 AIS 已发布 SOG。计数按船去重，前后括弧指在前后各自时限内均有报位并线性插值至目录中心。较宽的直接时间带与前后插值为不同证据，单列报告。[公开分区](https://zenodo.org/api/records/22169952/files/national_port_ais_2025.zip/content) · [NOAA 原始数据说明](https://coast.noaa.gov/accessais/)

| 参考规则 | 全部 | 参与报位均 ≥1 kn |
|---|---:|---:|
| 目录名义窗直接 | 1 | 0 |
| 真实全发射窗直接 | 1 | 0 |
| 预定 20%／50%／80% 各短窗直接 | 0／0／0 | 0／0／0 |
| 中心 ±30／60／120 秒直接 | 8／11／16 | 0／0／0 |
| 前后各 30／60／120 秒括弧 | 0／0／5 | 0／0／0 |

如执行盲测，先按三段实际发射时钟和各自量测支持生成地理网格，在共同水域以既有统一搜索器锁定 RD、反向控制和聚焦对照。20 m 岸线余量用于主覆盖面积，50 m 为灵敏度对照。锁定后仅在实际共同支持内按 20、50、120 m 逐级核对完整采集直接报位。120 秒括弧仅呈为次级参考。对未匹配报警保留未知，对单一完整窗低速参考按个案呈现。本轮无科学信号、影像块、轨迹、船号和逐报位写出，无雷达候选、评分或正式验收输入。[既有盲测评估方案](../public_motion_rd_transfer/PROTOCOL_ZH.md)
