# 巴塔哥尼亚 C426 航道引航和海事记录范围核查

用 Sentinel‑1C C426 的真实目录多边形核对南智利公开引航路线。Canal Icy 和 Canal Grappler 参考点位于多边形内，Canal Wide 参考点距初筛边界约 9.0 km，Puerto Edén 约 20.8 km，Canal Messier 公共地名参考点约 49.7 km。距离先在经纬度平面求最近边界点，再用球面尺度换算，适于排除这些指定点。参考点来自航道识别用的近似位置，结果未覆盖整个命名水体。已有 C426 原始 VH 测量只进入一个完整存储块，未建立这些地点的实际波束范围。 [公开原始目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(9484cbcc-c1d0-48d8-0de6-01075648256d)) · [官方引航路线](https://www.directemar.cl/directemar/site/docs/20220526/20220526083013/c_22_reglamento_de_practicaje_y_pilotaje.pdf#page=18) · [既有原始波形](../patagonia_iw_vms_admission/RESULT_ZH.md)

实际匿名读取两份 Chile DIRECTEMAR 民用海难公报。Canal Messier 渡轮火情网页返回 53,250 B，事件是 2021 年 12 月 13–14 日，并非 C426 的 2025 年 3 月 31 日。另一份网页返回 52,019 B，记载 2025 年 3 月 17–18 日、Atacama 和 Coquimbo 之间约 1,800 km 外的渔船救助，在时空上均不能配对。主管部门公开的引航章节给出航行规程，海事统计入口发表分期统计。所读材料未交付 2025 年 3 月 31 日 09:42:56.908–09:43:29.308 UTC 船位或航段全览。 [渡轮事故](https://www.directemar.cl/directemar/autoridad-maritima-coordino-despliegue-ante-amago-de-incendio-en-ferry) · [渔船事故](https://www.directemar.cl/noticias-y-comunicaciones/noticias/2025/autoridad-maritima-coordino) · [统计口径](https://www.directemar.cl/directemar/site/edic/base/port/boletin_maritimo.html)

已有 C426 四份 Sernapesca 同日报告的最近域内观测距雷达中点 1,699.108 秒。本轮未重新读取该船身份或位置行，新增同步船位和正式评分面积均为 0。 [既有 VMS 时限核验](../patagonia_iw_vms_admission/RESULT_ZH.md) · [独立范围回执](receipt.json)

`python -B verify.py PUBLIC_CATALOGUE_CACHE` 使用普通目录缓存重算边界，按回执保留公告公开 URL、响应规模和摘要。本目录无观测者身份、逐船坐标及回波文件。
