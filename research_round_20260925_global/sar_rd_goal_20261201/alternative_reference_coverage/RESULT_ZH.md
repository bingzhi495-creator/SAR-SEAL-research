# 145 个公开回波产品在美国和澳大利亚可获得的民船参考

**这两条官方档案路线均未为现有 145 个回波产品新增能够在观测前后各 30 秒核验的海上民船参考。** 美国路线在历史过航覆盖与雷达地理位置的交集这一步就没有入选景。澳大利亚路线同时受地理范围和公开点位时间间隔限制。两条路线均未据此产生新的检测成绩。

对 RFInject 逐一使用同一批 145 个公开原始产品的真实目录足迹，其中 144 个来自 NASA CMR，一个来自 Copernicus。43 景的足迹与 Natural Earth 1:10m 大洋面有正面积交集。筛选单位是原始产品，每个产品的基线回波独立列入。海域按产品足迹筛选，原始回波有效内区需在入选后另查。[原产品目录及足迹来源](../independent_pass_inventory/RESULT_ZH.md) · [ESA 回波目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [Natural Earth 大洋面](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-ocean/)

## 美国

美国陆地的 7 个权属要素与 5 景足迹相交；这 5 景连同整幅产品边缘都没有与上述大洋面相交。独立合并美国本土、海外属地及共同管辖的 17 个海域要素，再与大洋面相交，145 景中命中 0 景。程序按经度连续性处理跨日界线的环，再折回世界边界。在这批产品中跨线源环为 0；人工构造的跨线 2 平方度小框在 ±179.5° 两侧都命中，在本初子午线排除。夏威夷、关岛、波多黎各、美属萨摩亚和阿留申换日线两侧共 6 个近海地理正对照全部通过。海域多边形用于筛查管辖范围，岸台的实际接收距离还受设备和传播条件影响。[地理汇总](coverage.json) · [Marine Regions 海域数据](https://www.marineregions.org/eez.php)

再与每次雷达采集**当年**的 NOAA 原生 100 m 过航计数栅格对照，2019–2025 七个年度的官方 GeoTIFF 均可匿名按需读取。127 景在对应栅格覆盖矩形以外，18 景与栅格矩形相交；逐一解码相交图块并仅统计实际产品多边形内的像元中心，18 景中有正过航计数的为 **0 景**。各足迹边缘外扩 100 个投影米后仍为 0 景，包含了仅由像元边缘相交的情况。同法检查 2024 年纽约港邻近的固定正对照窗，得到 **35,744 个**正计数像元。另用 NOAA 地图图层逐景复核可访问的六个年度，结果一致；2019 年的五景用原始 GeoTIFF 核验。年度栅格检验测的是公开轨迹经过的 100 m 格网；不能由此推出完整船舶普查。[原生栅格汇总](native_noaa.json) · [地图交叉核对](noaa.json) · [NOAA 2019 原生数据说明](https://www.fisheries.noaa.gov/inport/item/61037) · [NOAA 后续年度图层](https://github.com/NOAA-OCM/ocm-marinecadastre-ais-vessel-traffic)

NOAA AccessAIS 明示覆盖美国近海，包括夏威夷、阿拉斯加、波多黎各和关岛，公开点位经过一分钟抽稀。阿拉斯加资料在该页面注明可用至 2021 年 3 月。按严格时间条件，必须有同船两条读数分别位于观测前、后 30 秒内；一分钟发布间隔本身不能证明存在合格夹持。主管部门同时说明年度过航参考图未纳入所有内陆航道。图上无过航记录不能推出当日全域无船。[NOAA AccessAIS 数据及覆盖说明](https://coast.noaa.gov/accessais/) · [NOAA 常见问题](https://coast.noaa.gov/data/marinecadastre/ais/faq.pdf)

## 澳大利亚

AMSA 的全区发布范围是澳大利亚搜救责任区，其范围大于澳大利亚近海。使用署名 AMSA 和国际海事组织的实际责任区多边形，并纳入与新喀里多尼亚共同负责区，145 景中有正面积交集的产品为 0。该结果覆盖全澳月度产品以及位于其中的巴斯海峡、大澳大利亚湾、西北三块高密子区。[官方责任区说明](https://www.amsa.gov.au/safety-navigation/search-and-rescue/australias-search-and-rescue-region) · [责任区矢量服务](https://services.arcgis.com/UpqbsAzIhYvD0Asu/arcgis/rest/services/Search_and_Rescue_Regions_view/FeatureServer/2)

2024 年 12 月官方元数据规定，全区按每船相邻报告至少 **60 分钟**抽稀；三个较高密度子区按至少 **15 分钟**抽稀。同船若要在雷达时刻两侧各 30 秒内都有一条记录，两条报告的间隔最多为 60 秒，两种月度产品均无法满足。IMOS 提供的公开转换档保留可供时间核对的匿名船键。实读该月全区 1,817,436 行源表的类别、匿名键、时间三列，五类民用记录共 899,063 行，形成 893,125 对同键相邻读数。最短间隔 3,600 秒、中位间隔 3,891 秒，间隔不超过 60 秒的为 0 对。范围读取约 9.20 MB，全程无需读取经纬度。月度时间核查以该月全区资料为限；子区间隔依据主管部门该月元数据。[全国月度产品与元数据](https://www.operations.amsa.gov.au/spatial/DataServices/Download?contentItemId=6009) · [高密子区产品与元数据](https://www.operations.amsa.gov.au/spatial/DataServices/Download?contentItemId=6010) · [IMOS 官方分发说明](https://imos.org.au/news/mapping-vessel-traffic-across-australias-oceans) · [实读汇总](australia.json)

## 复现

使用已有 145 景目录的普通缓存，向下列程序传入公开目录缓存和本次独立临时缓存。仅发布普通程序和匿名计数；数据申请、船位、身份或航迹均不在本成果中。

```text
python coverage.py --inventory-cache <原目录缓存> --cache <本次缓存>
python annual.py --inventory-cache <原目录缓存> --cache <本次缓存>
python native_annual.py --inventory-cache <原目录缓存> --cache <本次缓存>
python australia.py --cache <本次缓存>
```
