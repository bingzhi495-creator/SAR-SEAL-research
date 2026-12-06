# 爱琴海 DD75 与希腊 POSEIDON 船载参考的时空核验

在这版公开 RFInject 的 145 个 IW Zarr 名称和 144 个可用 ASF 名义足迹中，只有 **DD75** 与希腊 POSEIDON 发布的比雷埃夫斯—伊拉克利翁参考航线有空间交点。实际读取航线表 20,661 字节，483 个经纬点中有 **32 个**落在 DD75 名义足迹内。按经纬有序连接相邻点，再用平均地球半径计算，足迹内折线约 **20.541 km**。表格仅有经纬度两列，逐点 UTC 未发布。这是历史航线地理覆盖证据，同次渡轮位置仍未知。[航线发布页](https://www.ferrybox.org/routes_data/routes/mediterranean_sea/index.php.en) · [原始航线表](https://www.ferrybox.org/imperia/md/images/ferryboxusergroup/hcmr_piraeus-heraklion_poseidonfb_2019.xlsx) · [聚合回执](receipt.json)

DD75 是 Sentinel‑1A IW 科学母产品 G2525061474-ASF。官方时间为 **2022‑10‑25 16:15:27–16:15:59 UTC**。在线查询的科学足迹与既有公开目录中的对应四边形一致。这次只核对雷达目录，没有读取雷达科学回波。[ASF 科学母产品](https://cmr.earthdata.nasa.gov/search/concepts/G2525061474-ASF.umm_json) · [RFInject 产品目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20221025t161527-20221025t161559-045601-0573d8.zarr)

| 独立时间来源 | 可以确认的范围 |
| --- | --- |
| HCMR 同年 9 月运营报告 | 9 月 28–29 日报告称船载设备正在重新安装，预计 2022 年 11 月起提供新数据。该日期是当时预期，实际复测日期及 10 月 25 日的记录仍未确认。[HCMR 原始报告，第 4 页](https://www.ferrybox.com/imperia/md/assets/microsites/ferrybox_workshop/ferrybox_workshop_2022/frangoulis_constantin_hcmr.pdf#page=4) |
| NOAA NCEI 同一船载系统公开条目 | 实际读取官方元数据，列出的航行时间为 2023‑08‑02 至 2023‑09‑05，与 DD75 日期无交叠。[NCEI 元数据](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.nodc:0312025) |
| 爱琴海大学 Syros AIS 发布 | 实际读取 Zenodo 发布元数据。含 UTC 有序的匿名位置记录，档期为 2024 年 7–9 月，与 DD75 日期无交叠。[AegeaNET 数据集](https://zenodo.org/records/18267789) |

算法复算需要既有普通公开足迹缓存与 openpyxl、requests、shapely。命令为 python -B probe.py <普通公开目录缓存> <新回执路径>。下载物仅在内存解析，产物保留公开来源、计数与校验值。此次没有同期可独立确认的民船标签，未计入原生 RD 检测评分。[复算代码](probe.py) · [公开目录复核代码](../new_public_reference_intake/check_overlap.py)
