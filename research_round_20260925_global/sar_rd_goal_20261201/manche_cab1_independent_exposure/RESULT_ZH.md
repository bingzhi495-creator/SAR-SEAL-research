# CAB1 三起 Jobourg 事件的独立曝光时间核查

**尚未取得三起事件中任何一艘船的独立曝光船位。** 2020 年 12 月 27 日，CAB1 母景在 **06:06:40–06:07:13 UTC** 采集，原生组 19、22 的短窗均约 18 ms。三份 CROSS Jobourg 登记均通过 VHF 接警，结局均为排除困难后复航。公开行未填船舶注册字段，也没有复航时刻、航迹或曝光船位。行政事件的时间覆盖仍只用于筛选。 [SECMAR 字段](https://mtes-mct.github.io/secmar-documentation/schema.html) · [原生时钟](../manche_cab1_secmar_point_geometry/RESULT_ZH.md) · [聚合回执](receipt.json)

NOAA ICOADS 公开逐平台日文件实读 **4,733,214 B**，解析 **166,923** 条。CAB1 名义足迹当天有 **53 条船载气象报告、48 条锚定浮标报告**。过境中点 ±180 秒内无发布的船载或浮标报告。将观测时间按 ICOADS 的 0.01 小时精度放宽半步 **18 秒**，仍没有观察记录与母产品采集区间或两个实际 32 脉冲窗相交。各登记地点距 25 km 内最近船载报告距过境中点分别为 **419、419、4019 秒**。时间差及位置范围都没有建立涉事船身份或穿越时的船位。ICOADS 按平台气象上报采样，未提供海面船舶查全范围。 [NOAA 日档和时间覆盖](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc%3AC01687) · [平台类别定义](https://www.nodc.noaa.gov/archive/arc0106/0162250/1.1/data/0-data/R3.0-stat_trim.pdf#page=13)

英国 MAIB 按事故发生日期 2020 年 12 月 26–28 日筛选，官方目录返回 **0** 项公开报告。法国 BEAmer 2020、2021 年技术调查清单和英吉利海峡—北海海事行政区 2020 年度简报共 **93 页**可检索文本，未查到可匹配三条的船位记录。同日 SNSM 转载的 Carantec 下午救助时间及地点不合。公开调查报告、简报与新闻的覆盖边界是所选事件。 [MAIB 发生日期查询](https://www.gov.uk/maib-reports?date_of_occurrence%5Bfrom%5D=26%2F12%2F2020&date_of_occurrence%5Bto%5D=28%2F12%2F2020) · [BEAmer 2020](https://www.bea-mer.developpement-durable.gouv.fr/IMG/pdf/beamer-fr_rapport-activite_2020.pdf#page=20) · [BEAmer 2021](https://www.bea-mer.developpement-durable.gouv.fr/IMG/pdf/beamer-fr_rapport-activite_2021.pdf#page=18) · [英吉利海峡—北海海事行政区 2020](https://www.premar-manche.gouv.fr/uploads/manche/dossiers/9a5d874a8d3182ece8d3e28345595e9a.pdf) · [SNSM 公开转载](https://www.lereportersablais.com/snsm-france-littoral-les-sauveteurs-en-mer-particulierement-actifs-durant-les-fetes-de-fin-dannee/)

新增评分面积为 **0 km²**。所有公开船位和事件坐标仅在内存筛选，保存匿名统计。通过 `python -B check.py <普通母产品目录缓存> receipt.json` 复算，读取 HDF5 需要 h5py，可用 `--hdf-python` 指向已装该库的 Python。 `python -B verify.py` 离线检查匿名回执。 [复算](check.py) · [检查](verify.py)

