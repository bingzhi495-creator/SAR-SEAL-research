# Gdynia 2AE9 公开民用船舶参考核验

采样窗口为 **2024-12-18 16:28:40.619102–16:28:40.655785 UTC**，当地为 17:28:40。三条独立报道支持风电安装船 Svanen 当日仍在港内活动范围内，报刊同日记录还确认油品船 Khatanga 在港并发生系泊异常。两条证据均未提供过境时刻船位。**本次未获得可纳入正式船舶评估的过境真值。** [已锁定搜索网格](../gdynia_2ae9_blind_ocean/lock.json)

## 同日船舶证据

| 对象 | 独立时间与地理证据 | 可支持的范围 |
| --- | --- | --- |
| Svanen，民用海上风电安装船 | Baltic Power 在 2024-11-08 确认进港。11 月报道记录靠泊 Angielskie 码头，12 月 18 日报道记录船在 Khatanga 附近，12 月 26 日离港报道确认进出港期间的码头名称和当日约 07:00 开始的拖带作业。 | 当日在港的报道直接支持候选。靠泊码头由前后报道支持。现有材料只定位到码头尺度，缺少 16:28:40 UTC 的泊位记录或影像船位。 [项目运营方](https://balticpower.pl/news/a-heavy-lift-vessel-has-arrived-in-the-port-of-gdynia-which-will-begin-construction-of-the-baltic-power-offshore-wind-farm-in-early-2025/) · [进港及靠泊](https://www.gospodarkamorska.pl/wielki-dzwigowiec-goruje-nad-gdynia-potezny-svanen-przygotowuje-sie-do-prac-nad-pierwsza-polska-morska-farma-wiatrowa-81561) · [同日报道](https://www.trojmiasto.pl/biznes/Doszlo-do-zerwania-cum-na-rosyjskim-zbiornikowcu-zatrzymanym-w-Gdyni-n197143.html) · [离港及靠泊](https://www.naszbaltyk.com/aktualnosci/4784-svanen-opuscil-gdynie) |
| Khatanga，留置油品船 | 同日报告指向旧 Nauta 船厂，记载其艉缆断裂、船体偏离泊位、拖轮协助、新缆当天装设。港方及波兰基础设施部记录其长期留置，至 2025 年 6 月离港。后来的现场报道将旧 Nauta 系泊岸段联系至 Wendy 泊岸一带。 | 长期在港和同日事故可独立复核。固定地理坐标只可约束岸线区域，系泊事故使按静止船位外推的假设缺乏依据。 [同日事故](https://www.trojmiasto.pl/biznes/Doszlo-do-zerwania-cum-na-rosyjskim-zbiornikowcu-zatrzymanym-w-Gdyni-n197143.html) · [港方](https://www.port.gdynia.pl/en/khatanga-departs-port-of-gdynia-regains-its-quay-successful-cooperation-between-polish-and-danish-institutions/) · [基础设施部](https://www.gov.pl/web/infrastruktura/koniec-impasu-khatanga-opuscila-port-gdynia-po-osmiu-latach) · [现场叙述](https://www.gospodarkamorska.pl/weszlismy-na-poklad-khatangi-tankowiec-juz-gotowy-do-opuszczenia-portu-gdynia-84687) |

运营方开放 AIS 路由以同日和中心前后三分钟为两个区间分别查询。Svanen 两次返回 HTTP 200、0 点位，Khatanga 两次返回 HTTP 404，这些状态只描述该匿名档案。波兰官方 `dane.gov.pl` 的港口历史目录有 18 项，Gdynia 文件至 2020 年 6 月，实时目录有 18 项并给出 Gdynia 进出港与在港列表链接，未找到目标日期的发布资源。海事机构确实在内部管理系统保存船舶进出、泊位和挪泊记录。 [Open Waters 档案定义](https://openwaters.io/api/ais/) · [官方历史目录](https://dane.gov.pl/en/dataset/1468) · [官方实时目录](https://dane.gov.pl/en/dataset/762) · [Gdynia 海事局 VTS 说明](https://www.umgdy.gov.pl/en/marine-safety/vts-zatoka-gdanska-en/supporting-systems-of-vts-zatoka-gdanska/)

检索到港方、当地大学计算中心和摄像服务的实时页面，以及有明确采集日期的独立商业目录条目。所查公开索引未发现 12 月 18 日 17:28 当地时间可用画面。已核对的商业条目日期为 2024 年 10 月 11 日，未取得视频或截图。 [港方直播](https://www.port.gdynia.pl/kamera-online/) · [TASK 码头直播](https://task.gda.pl/pl/multimedia/kamery/kamera-gdynia-marina) · [商业目录的 10 月条目](https://www.webcam-news.pl/pl/kamery/miasta/3/gdynia/34900/video-gdynia-widok-z-mir/202/)

## 泊岸参考与锁定水域的关系

每个范围从公开源重新计算 250 m EPSG:6933 水格，逐一核对锁定坐标 SHA-256、有效面积和采样时刻。表格为以同一岸线点在水格中坐标夹取后得到的最近 UTM 距离，括号为 500 m 内实际水格中心数。在三个范围中，四个参考点均落在有效水格外。没有任何参考点等同于 2024 年船位。 [港方第 II 港池规划图](https://www.port.gdynia.pl/wp-content/uploads/2021/09/Zalacznik_nr_7_do_SIWZ-Plan_zagospodarowania_basenu_II.pdf) · [NAVIGA 27/2018 公告](https://www.naviga.pl/komunikaty/) · [海图灯表第 23 页](https://www.wojtekzientara.pl/files/521.pdf#page=23) · [PRNG Wendy 固定地点](https://pzgik.geoportal.gov.pl/prng/ObiektFizjograficzny/PL.PZGiK.204.PRNG.00000000-0000-0000-0000-000000229544-349870)

| 独立岸线点 | 严格共同 4.75 km² | 标称共同 21.50 km² | 距离和相位 256 km² |
| --- | ---: | ---: | ---: |
| Angielskie 码头，2018 年另一船靠泊位置 | 825.0 m（0） | 570.7 m（0） | 570.7 m（0） |
| Angielskie 码头东角灯 | 663.8 m（0） | 154.8 m（2） | 154.8 m（4） |
| Śląskie 码头东角灯 | 903.2 m（0） | 287.0 m（1） | 165.6 m（4） |
| Wendy 码头登记中心 | 1,001.8 m（0） | 407.9 m（0） | 166.7 m（4） |

单独的聚焦时钟共同域为 5.0625 km²，最近的 Angielskie 东角灯仍距水格约 561 m。聚焦时钟的其余详情、地址时钟域和 100/250/500 m 水格中心计数收在 `result.json`。两艘船的报道不支持对实测告警赋予真阳性、假阳性或漏检，也不足以确认每个网格的库存完备性。查准率、召回率与单位面积真实误报均保留为未评分。

## 复现及允许发布材料

`measure.py` 与 `result.json` 复核水格及公共岸线点。`archives.py` 和 `archive_receipt.json` 保存本次匿名查询及汇总回执。两段代码依赖相邻的 `gdynia_2ae9_blind_ocean` 或 `baltic_nonais_log_frontier` 普通公开复现源码。仅保存公共固定设施坐标和档案聚合计数，无回波、船舶轨迹、第三方全文、凭据、权重或运行载荷。
