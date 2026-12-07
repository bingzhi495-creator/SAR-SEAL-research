# 2BCB 第 21 组的公开科研船与航管记录

爱尔兰海与北欧的 ICES 科研拖采数据、挪威海岸局 NorVTS 航管事件数据，为 2019 年 6 月 10 日的 `2BCB` 公开 SAR 回波提供了两条新增独立核查路径。母景 UTC 为 **05:29:01–05:29:33**，Lillevik 附近的 IW3/VH 第 21 组位于同次 **05:29:19.672306–05:29:22.804974 UTC**。两条来源均未找到满足实际时间和名义足迹的船位。 [公开母产品](https://cmr.earthdata.nasa.gov/search/concepts/G1618034231-ASF.umm_json) · [第 21 组同次公开突发](https://cmr.earthdata.nasa.gov/search/concepts/G3053868896-ASF.umm_json) · [第 21 组原始回波实读](../norway_2bcb_lillevik_camera_native_join/RESULT_ZH.md)

## 可读的实际拖采取样

2019 年 6 月 ICES EH 响应实读 **611,260 B**，解析四个调查平台的 561 条拖采测站记录。公开字段定义给出拖采起始 UTC 的小时和分钟、起始经纬度。日期筛选采用 UTC，时间差按所报分钟的起点计算，精度受分辨率为一分钟的原字段限制。挪威 IMR 指认 `2019836` 航次由 Brennholm 在 6 月 9–29 日执行，NOAA 编码表给出其船码 `58BQ`。 [ICES 公开接口说明](https://eggsandlarvae.ices.dk/webservices) · [EH 时间字段](https://datsu.ices.dk/web/selRep.aspx?Dataset=130) · [挪威航次及测站图](https://www.hi.no/templates/reporteditor/report-pdf?id=30564&nc=52882975372#page=154) · [NOAA 船报码](https://www.nodc.noaa.gov/OC5/WOD/CODES/s_3_platform.html)

| 调查范围 | 6 月记录／目标日 | 母景时间窗前后各 180 秒，不限地理 | 最近记录距母窗／母足迹约距 | 最近记录距第 21 组／该组足迹约距 | 时间和空间同时符合 |
|---|---:|---:|---:|---:|---:|
| 所有 EH 平台 | 561／33 | 1 | 87 s／2,297 km | 97 s／2,372 km | 0 |
| Brennholm | 163／12 | 0 | 2,761 s／857 km | 2,780 s／939 km | 0 |

以上检查中的任何拖采起始位置都未落入母景及第 21 组名义足迹，即使忽略日期。所报距离来自近似地理投影，足以判定相隔数百至数千公里。测站归属的范围仅限目标月份的 EH 来源，不能用于推断两站之间的船舶航线或水域船舶数量。 [汇总回执](receipt.json)

## NorVTS 公开航管事件

按挪威海岸局官方文档匿名请求只读公开 POST 接口。目标日成功返回 0 条全国事件，2019 年 6 月整月返回 15 条，均在 `2BCB` 母景外。作为服务覆盖对照，2024 年同月同日返回 1 条，同月返回 40 条，其中 2 条位于旧母产品的名义足迹。公开响应的所有非空事件日期均显示为午夜，不能从该字段确认真正到场时钟。该记录覆盖上报事件，水域没有上报也无法判定船舶缺席。 [公开接口合同](https://kystdatahuset.kystverket.no/ws/swagger/index.html) · [汇总回执](receipt.json)

正式复算只读取 **631,347 B** 的公开响应体，按产品全名和同次 datatake 关联。未保存逐条位置、航管案件编号或原始数据。`python -B probe.py receipt.json` 可匿名重跑。`python -B verify.py` 离线检查数值。独立同次船舶标注和整景计分面积仍未建立。 [读取代码](probe.py) · [离线核验](verify.py)
