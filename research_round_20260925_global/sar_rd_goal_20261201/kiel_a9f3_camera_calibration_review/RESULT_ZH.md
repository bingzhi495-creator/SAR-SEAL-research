# Kiel A9F3 独立岸基相机配准复查

使用 2026-07-14 NikolaiKam 原机位样本 10713。原帧 1920×1080，显示观读坐标 1000×563。公开 AV1 索引与局部解码块实读 254,047 B，州 DOP20 正射图实读 650,547 B。相机标签显示当地 19:00:22，卫星 IW1 公开精确感测区间名义为 UTC 17:00:21.888977–17:00:22.763111。既有时间审计保留真实曝光的绝对校准未定。 [相机发布方](https://www.kielmonitor.de/webcam/st-nikolai/) · [Copernicus 目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Bursts) · [州正射图](https://www.govdata.de/suche/daten/digitale-orthophotos-dop20276fd)

本轮完整读取州测绘机构 LoD2 Kiel 574/6019 原 XML 10,249,048 B，解析出 504 个建筑父项。用港务局页面确认画面中的 Schwedenkai 办公塔并对读建筑记录 DESHPDHK0005bb1n。屋面最高点 45.206 m，地面模型示值 1.829 m，高差 43.377 m。人工标记屋面轮廓 3 个候选角点，模型均在同一屋面高度。廊桥和遮挡边界高度各异，画面近处屋顶遮住真实岸线。已确认的水线控制点和未参与拟合的独立控制点各为 0。 [州 LoD2 数据说明](https://www.schleswig-holstein.de/DE/landesregierung/ministerien-behoerden/LVERMGEOSH/Service/serviceGeobasisdaten/geodatenService_Geobasisdaten_LoD.html?nn=429e93da-5b83-423e-a7a3-7ce7bd596f23) · [LoD2 官方原块](https://geodaten.schleswig-holstein.de/gaialight-sh/_apps/dladownload/massen.php?file=LoD2_32_574_6019_1_SH.xml&id=4&live=2024&km=32570_6010) · [港务局地标](https://www.portofkiel.com/immobilien/immobilien-schwedenkai.html) · [公开教堂位置](https://www.visit-a-church.info/sacred-buildings/church/detail/1714010519743)

3 个同高点的一般透视矩阵约束秩为 6，扣除整体尺度后仍有 5 个自由度。另用方像素无畸变针孔模型，以教堂参考位置为粗中心，水平偏移各限 ±25 m，分别设 30、40、50、60 m 相机绝对高程。相机参数和水面高度均为敏感性假设，屋顶角点凭轮廓就近配对。四组屋顶拟合 RMS 依次为 1.558、1.484、1.566、1.783 显示像素。上一轮固定开水候选 0.011396779 km² 的投影面积依次为 1,226、1,628、2,026、2,417 显示 px²，最大约为最小的 1.97 倍。四组投影与人工划定无遮挡水带（2,462.5 显示 px²）的交集均为 0 显示 px²。零重叠只适用于这四组候选投影，实际能否看见该地图水域仍未确定。

当前可确认的同一地图水域 0 km²，正式可评分面积 0 km²。红色船形未参与配准，未定位或判定类别。可复算文件使用上轮公开正射 ROI 顶点及本轮 CityGML 固定摘要。获得可靠水面几何仍需有身份且跨水域分布的物理要素，配合独立留出校验及真实曝光定时证据。
