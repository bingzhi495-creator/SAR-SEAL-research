# 44A7 船载实测时空核对

NOAA SOCAT v2026 全量观测中的一艘船在 2024 年 10 月 26 日 44A7 过境附近确有观测。把母景时间前后各扩大 15 分钟、外接矩形四边各向外扩大 1°，区域内返回 30 条船载实测记录。精确母景多边形内为 0，最近记录离母景约 111.2 公里。扩大区域的整天数据有 402 条实测，仍全部来自同一航次，最近约 26.4 公里。母景外接矩形当日没有资料。这是同一时钟附近真实海上观测的空间排除。距离用 EPSG:3035 中的母景多边形和观测点计算，成果没有船位行、观测值或轨迹。[SOCAT v2026 数据与 DOI](https://socat.info/index.php/version-2026/) · [NOAA 公共查询接口](https://data.pmel.noaa.gov/socat/erddap/tabledap/socat_v2026_fulldata.html) · [逐项回执](receipt.json)

对已选的 15 个曾进入公开原生 RD 或外部参照核验的母景，分别执行母景外框前后各 180 秒，以及扩大区域前后各 900 秒的查询。所有母景外框的窄窗均明确返回 0 条。扩大后的区域中，除 44A7 的船载观测外，5996 返回 1 条既有固定浮标记录，落在其母景外。其余 13 景扩大区域均为 0。这 15 景和 NOAA 已发布的 SOCAT 观测是本轮适用范围。雷达过境时的船舶总量和水域真值仍未知，新增可进入正式评分的同域候选为 0。[5996 既有 ICOS 站点核实](../baltic_icos_ship_admission/RESULT_ZH.md) · [逐项回执](receipt.json)

## 重放

`python -B -X utf8 probe.py ../../independent_pass_inventory/catalog_cache`，随后 `python -B -X utf8 verify.py`。使用 Python、requests、Shapely 和 PyProj。时钟取母产品 ID 内的秒级区间，外扩窗口用于准入筛查。未读取原生波形。
