# 悉尼公开同次观测的水面支持核查

从发布方取得 Capella 2023-08-01 的 CPHD 和 GEC 两个 STAC 多边形，从新南威尔士州公开 Oceans_Bays 图层裁出同一范围的地图水面。官方 CPHD 与聚焦 GEC 的名义交集为 **23.6325 km²**，与州水域图层相交为 **10.3031 km²**。再向内收缩 8.485 m，约为 24 m 栅格四分位探针到格心的最大距离，缩进后水面的总面积为 **9.8838 km²**。该值没有采样到实际 RD 支持，不能用作误警率分母或直接计入独立测试。[聚合回执](water_receipt.json)

37 个公开水面多边形响应经修复、合并，再按 UTM 56S 计面积。接口几何简化容差为 0.00002 度。州图水面不能替代卫星过境时的实际水面变化。Capella 读取 8,885 B 的两个 STAC 对象，州几何查询 497,291 B。没有读取 CPHD 科学样本、船舶参考或发行水面多边形。另一路独立的粗粒度广播覆盖表明，实际过境及中心前后 60 秒在能与足迹相交的网格内均无合格记录，当前数据不足以为该景构造评价参考，未计算任何船舶得分。[同时刻广播可用性](../sydney_public_phase_reference/RESULT_ZH.md) · [NSW 水域与 CC BY 4.0](https://www.nsw.gov.au/environment-land-and-water/spatial-data-and-mapping/foundation-spatial-data-framework/water) · [官方水面多边形接口](https://maps.six.nsw.gov.au/arcgis/rest/services/public/NSW_Hydrography/MapServer/16)

```text
python -B water_footprint.py
```

环境需 PyProj、Shapely 和带 TLS 验证的 curl。同一轮两次独立在线查询得到逐字节相同的聚合回执。在线服务可更新，复算时核对响应大小与方法。
