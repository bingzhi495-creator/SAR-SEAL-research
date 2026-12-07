# 西雅图船闸实录与同次 Sentinel‑1 IW 候选

USACE 的公开 Ballard／Chittenden 船闸日志确认，**2026 年 11 月 30 日 01:48–02:12 UTC** 有一个过闸作业区间，驳船数字段为 **1**。同一绝对轨道和 datatake 的两个 Sentinel‑1C IW Level‑0 候选，以及闸区的一个实际聚焦突发，均落在上述过闸区间内。该参照在地理上限于船闸，管制记录没有逐秒的船体坐标。 [USACE 船闸说明](https://www.nws.usace.army.mil/Missions/Civil-Works/Locks-and-Dams/Chittenden-Locks/) · [过闸日志公开接口](https://ndc.ops.usace.army.mil/ords/lpms/open-api-catalog/json/) · [聚合回执](receipt.json)

| 同次对象 | UTC 采集时段 | 名义空间和独立时钟 |
|---|---|---|
| Sentinel‑1C Level‑0 `7D1D` | 02:01:10.937–02:01:43.337 | ASF 科学母景，与 CDSE 独立目录相差小于 1 ms。[ASF 母景](https://cmr.earthdata.nasa.gov/search/concepts/G4432569638-ASF.umm_json) |
| Sentinel‑1C Level‑0 `42DC` | 02:01:35.937–02:01:51.786 | 同绝对轨道 `010560`、datatake `0151E2` 的邻接母景，两景只计一次过境。[ASF 母景](https://cmr.earthdata.nasa.gov/search/concepts/G4432568952-ASF.umm_json) |
| ASF 同次聚焦母景 `1186` 中覆盖闸站参考点的 `137_292399_IW2` | 02:01:35.543531–02:01:38.641254 | VV 和 VH 对应一个物理突发，整个突发落在 `7D1D` 母窗内。[ASF VH 条目](https://cmr.earthdata.nasa.gov/search/concepts/G4432587608-ASF.umm_json) · [ASF VV 条目](https://cmr.earthdata.nasa.gov/search/concepts/G4432587667-ASF.umm_json) |

## 两个证据边界

- **船位及调查分母。** 官方窗口返回 532 行带可解析过闸起止的记录，其中 294 行采用合并的休闲船类别。过闸区间证实船闸作业发生在卫星经过时，具体船闸舱号、船体点位和其他船艇覆盖均仍需核验。第三方的扩长记录复用了同一 USACE 数据，公开的 2,683 行中也有同一次过闸。 [USACE 公开报告范围](https://ndc.ops.usace.army.mil/ords/r/lpms/corps-locks/home) · [第三方归档处理说明](https://lockwait.com/architecture.html)
- **公开雷达回波。** ASF 两个目标 ZIP 在试读首 4,096 B 时依次重定向到 ASF 和 Earthdata 登录域。未跟随登录。Copernicus 数据对象匿名返回 HTTP 401。RFInject 两个按该采集命名的候选目录均返回空清单。这些实测请求未得到科学回波，母景与突发的目录多边形不能充当 RD 搜索格或评估面积。 [Copernicus 下载文档](https://documentation.v1.dataspace.copernicus.eu/APIs/OData.html) · [匿名访问回执](receipt.json)

`python -B probe.py receipt.json` 使用对象首 4 KiB 小范围请求和公开元数据重算。滚动服务中的过闸数量会随后续日期变化。`python -B verify.py` 验证本次回执。未保存船舶名称、船号或原始位置记录。此轮新增一个独立过闸运行参照，正式独立整景仍未得分。 [复现代码](probe.py) · [离线核验](verify.py)
