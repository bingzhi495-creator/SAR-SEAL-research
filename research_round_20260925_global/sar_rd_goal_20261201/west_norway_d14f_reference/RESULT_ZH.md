# 挪威西海岸 D14F 独立参照准入复核

`2021-07-30` Sentinel-1B IW VH D14F 的基线复数回波可公开读取。可按同次取数、子波束和时钟链接官方聚焦 burst。同期独立正样本仍缺，D14F 暂不计入检测精度、召回、误报或跨场景泛化结论。

## 可重放雷达输入

- 原始产品 `S1B_IW_RAW__0SDV_20210730T163839_20210730T163912_028026_0357E5_D14F`。NASA CMR 返回 `G2097271738-ASF` 和 `G2097271873-ASF` 两条同产品记录，按一次过境计。RFInject 37 个 VH 组的首包用经验证的 HTTP 206 读取，脉冲覆盖 `16:38:39.645607–16:39:12.045036 UTC`。末时刻来自既有终包审计，本次重放各组末时刻按首包 PRI 和行数估算。[NASA CMR 检索](https://cmr.earthdata.nasa.gov/search/granules.json?provider=ASF&producer_granule_id=S1B_IW_RAW__0SDV_20210730T163839_20210730T163912_028026_0357E5_D14F) · [ESA Φ-lab RFInject](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1b-iw-raw-s-vh-20210730t163839-20210730t163912-028026-0357e5.zarr)
- 近时窗 NASA ASF 返回 124 条聚焦 burst 目录记录，其中同轨道、同次取数、VH 的 62 条可在 Copernicus Data Space 目录复核，足迹 IoU 均为 1.0。37 个原始分组各有一个相交的同子波束 SLC burst 编号，编号由子波束与 burst ID 联合标识。21 个名义足迹完整落入 D14F 四边形，15 个部分相交，1 个完全在外。该链接按目录和脉冲窗口建立，裁切边沿处有聚焦足迹超出 D14F 整景四边形的情况，全部场景与各距离—多普勒单元的空间支持仍待标定。[NASA ASF Sentinel‑1 Burst](https://search.asf.alaska.edu/) · [Copernicus Data Space Sentinel‑1 SLC bursts](https://documentation.dataspace.copernicus.eu/APIs/OData.html)
- 组 0 为 IW2，声明尺寸 512 × 23,996。关联 `S1_374118_IW2_20210730T163837_VH_6909-BURST`，按首脉冲、PRI 和行数估算交叠 0.327217 s。该 SLC 名义足迹全部位于 D14F 四边形内。本次实读基线 echo 第一块 280,412 字节，内存解压 64 × 3,000 个复数，192,000 个均非零有限。样本未落盘。[首块公开入口](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/s1b-iw-raw-s-vh-20210730t163839-20210730t163912-028026-0357e5.zarr/burst_0/echo/c/0/0)

## 独立参照

| 来源 | 实际核验 | 可支持的结论 |
| --- | --- | --- |
| ICES 船载海洋观测 | `GetStationListForAP` 中 `58J3` 在 7 月 27 日至 8 月 9 日返回 76 条站点，7 月 30 日 2 条均不在 D14F 四边形。最接近过境的记录 16:53:01。另一个公开别名 `58JH` 的相同查询为空。全平台对七种公开数据集逐类测试，整景外接矩形的当日及过境前后 180 s 均返回 0，CTD 同时空阳性对照返回 1。 | 该门户未提供合格站点定位。站点覆盖稀疏。 [ICES API](https://ocean.ices.dk/scalar/) |
| Sentinel‑2 L2A 与 Landsat Collection 2 L2 | 同日外接矩形查询分别 8 景与 2 景。最晚 `11:06:21.024 UTC` 和 `09:07:30.827542 UTC`，均早于过境 5 小时以上。Landsat 后续页为空。 | 这些光学目录中的当日结果无法提供同期船舶标注。 [Copernicus Data Space](https://catalogue.dataspace.copernicus.eu/odata/v1/Products) · [Earth Search STAC](https://earth-search.aws.element84.com/v1/) |
| 挪威 SafeSeaNet 港口申报 | 官方匿名接口对 `16:33:39–16:44:12 UTC` 返回 4 条申报。有 ETA、ETD 与港口编号，响应字段无实测经纬度或实际到离港时间。 | 港口计划不能提供过境时刻的独立坐标。 [Kystverket API](https://kystdatahuset.kystverket.no/ws/swagger/index.html) · [EMSA SafeSeaNet](https://www.emsa.europa.eu/ssn-main.html) |
| IHO/NOAA 众包测深 | `/count` 直连返回研究日期/矩形零计数。文档给出的挪威示例对照也返回 0，无法确认索引覆盖。 | 这项访问诊断不参与负证据或准入。 [NOAA IHO DCDB](https://www.ncei.noaa.gov/iho-data-centre-digital-bathymetry) · [只读计数定义](https://github.com/CI-CMG/pointstore-api-docs/blob/main/pointstore_api.md) |

`probe.py` 使用 `requests`、`numpy`、`shapely` 和 `zstandard`。执行 `python -B probe.py` 可生成匿名 `receipt.json`，其中保留公开雷达产品标识、时间与聚合计数。候选检索无须凭据，未保存单船定位、港口身份、图像或复数原始数据。精确像元地理对应、候选模型得分与盲评均未执行。
