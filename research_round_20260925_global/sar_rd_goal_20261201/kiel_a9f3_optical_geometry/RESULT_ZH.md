# 基尔港 A9F3 光学可见水带与公开岸线

**确定了 A9F3 单机图像可复找的民用岸线方向，并在公开正射划出约 0.01140 km² 的民用港池候选。** 正射范围和历史相机水带分别人工勾画，尚没有可靠的图像到地图变换。不能保证这块陆图水域全部进入相机视野。独立可评分面积仍为 **0 km²**。 [州测绘 DOP20 数据与署名](https://www.govdata.de/suche/daten/digitale-orthophotos-dop20276fd) · [NikolaiKam 机位](https://www.kielmonitor.de/webcam/st-nikolai/)

- 匿名实际读取 Schleswig-Holstein 州测绘 WMS GetCapabilities，核验层 `sh_dop20_rgb`。内港有界 GetMap 读取 650,547 B，解得 1,450×1,150 JPEG。另实际读取 756,508 B 的港务局 Norwegenkai 岸图。正射是可追溯地理底图，非过境时刻的船况。 [开放 WMS](https://dienste.gdi-sh.de/WMS_SH_DOP20col_OpenGBD) · [Norwegenkai 岸图](https://www.portofkiel.com/files/pok/Downloads/Hafenskizzen/Norwegenkai.pdf)
- 目标画面第 10713 帧的斜塔、泊位方向与港务局公布的 Schwedenkai 地标一致。按两处公众渡轮码头之间、避开泊位和突出构筑物的水面，在正射上勾六顶点。陆图范围中心约 10.142821°E、54.319236°N，局部平面面积约 11,397 m²。这个中心仅代表审核范围，不代表任何船位。 [Schwedenkai 港务局地标](https://www.portofkiel.com/immobilien/immobilien-schwedenkai.html)
- 对独立单机照片在中央开阔水带单独勾九顶点，排除远岸贴泊、近岸屋顶和前景。1,000×563 检视图上的面积为 2,462.5 像元²，约等于原始 1,920×1,080 图的 9,070 像元²。图像面积不转换为平方米。该兴趣区可复找，岸角缺少足量的共同水线控制点。斜塔只用于方位辨认，高架顶角不能作为水面同高控制点。
- 对岸红色形态分属远岸位置不明的靠泊候选，观读支持船形，但没有足够地面控制、可审核船位或民用身份。未发布对应船点，不用来配雷达响应或代表清查结果。光学烧录秒位及偏差限制见 7 月 14 日的 [独立对时报告](../kiel_july14_unstitched_daylight_time/RESULT_ZH.md)。

运行 `python -B probe.py receipt.json` 可复算公开地图读取、两个兴趣范围坐标与面积。照片使用上一轮已固定档案的同一帧另行匿名小读，人工落点与遮挡判断可由两份回执复找。没有保存第三方图像或原始雷达数据。
