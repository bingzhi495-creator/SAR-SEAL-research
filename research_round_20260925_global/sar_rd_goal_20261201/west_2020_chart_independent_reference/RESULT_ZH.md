# 西非 2020 年固定设施来源与实测验证边界

另有一处固定金属结构得到两个年份的航海资料支持。运营方 2010 年航行手册的公开镜像与 UKHO 官方 2021 年第 42 周航海通告均记载该结构。资料分别以 0.1 和 0.01 弧分记录经纬度，两个坐标相差约 158 m。分辨率与坐标差均不能作定位精度。两份资料的记载时间夹住 2020 年观测日，仍缺少可以证明三次卫星过境时实际结构状态的同期通过记录。 [运营方手册镜像](https://doczz.net/doc/6174309/escravos-terminal) · [UKHO 官方汇编](https://msi.admiralty.co.uk/nms/annual/Amends_to_SDs_2022.pdf#page=15)

逐点与 ASF 目录名义多边形核对，两套坐标均落在 **2020 年 7 月 24 日、8 月 24 日和 9 月 10 日**的 SLC 足迹内。后两个日期的配对 GRD 也覆盖两套坐标。7 月 19 日用于项目校准的母产品在北海，不能与西非三次观测合并解释。以上只是目录足迹，尚未核对该结构与实际共同搜索域或现有重复报警之间的对应。 [日期、目录条目及查询回执](source_receipt.json) · [原西非复现非船汇总](../west_common_water_nonship_recurrence/RESULT_ZH.md)

沿用原固定设施光学复核的同一准入规则，在上述坐标附近选取 2020 年 7 月 21 日至 9 月 14 日的八个不同日期 Sentinel‑2 观测，仅按范围读取相同大小的 SCL 窗。合计读取 **142,152 字节**。中央背景水体比例全部低于 90% 门槛，最高一次为 75.17%，该次有六个有效错位对照。未进入近红外峰检验。该结果限定于这八次影像的可用性。 [同一光学准入规则](../west_public_clutter_corroboration/RESULT_ZH.md) · [各日元数据及水体筛选](source_receipt.json)

另以 Météo-France 2020 年船载气象公开点档查三次西非目录包围框。每次采集首尾外扩各四分钟、以及对应整个 UTC 日的框内记录均为零。三日各有 326、286 和 410 条全局当日记录，但三个近时窗的全局计数也都是零。该档案仅覆盖装有观测站的参与船只，无法用来判断当时是否有船。 [气象局公开档案](https://www.data.gouv.fr/datasets/archives-annuelles-des-observations-navires) · [匿名查询计数](source_receipt.json)

NASA FIRMS 尼日利亚年度标准表可匿名读到带观测时刻和类型的表头，国家切片对目标海面的覆盖尚未检验。另一份 2020 年全球镜像的尾部核验显示 456 个行组均缺少可按地理范围筛选的几何统计，本轮未取其点表。未使用逐报警身份、保护中的运行材料或评分。 [NASA FIRMS 档案说明](https://firms.modaps.eosdis.nasa.gov/download/) · [2020 年全球镜像](https://data.source.coop/portolan-mirrors/firms-catalog/detections/year=2020/2020.json)
