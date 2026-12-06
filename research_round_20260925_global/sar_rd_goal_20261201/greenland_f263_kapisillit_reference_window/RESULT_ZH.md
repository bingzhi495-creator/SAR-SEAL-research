# Kapisillit 原生 HH 雷达窗邻近时刻的海冰与船舶资料

丹麦气象局西格陵兰作业冰图的生效时刻为 **2024‑01‑16 21:55 UTC**，比 F263 选定 HH 脉冲窗末尾晚 **4,102.382 秒**，约 68 分 22 秒。同版本 PDF 实读 **604,393 字节**，另从官方 WGS‑84 SIGRID‑3 矢量文件限长实读 **28,942 字节**，包括 27 个区域图形索引头、属性和 5 个局部冰多边形的完整几何。5 个局部冰多边形中 3 个与 ASF IW1 HH 名义突发面相交。 [DMI 作业冰图](https://download.dmi.dk/public/ICESERVICE/ICECHARTS/2024/SouthWest/202401162155_SouthWest_RIC_Colour_200.pdf) · [同次官方矢量](https://download.dmi.dk/public/ICESERVICE/SIGRID3/2024/202401162155_SouthWest_RIC/) · [ASF 足迹](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2837299425-ASF)

渔业卸货码头近水、北侧进港水面、东湾锚位各检查港图中心和 4 个固定邻点。**15 个点均未进入已解码的冰多边形**。三处中心至最近已解码冰区的短距平面近似分别为 **5.584、5.302、5.201 km**。最近图斑的 `CT=92`，该码表示 10/10 总冰浓度。覆盖宽水面的第 27 条记录共有约 2.8 MB，本轮仅实读记录头。15 点无图斑命中不能据此作为无冰硬标签。冰图是区域环境产品，现行矢量字段也未提供该图斑逐点观测时戳或船位。 [SIGRID‑3 编码规范](https://download.dmi.dk/public/ICESERVICE/2024_download_readme/ETSI6-Doc-3%201%202-SIGRID-3_1_App_A_SIGRID3_rev3-1_v5.pdf) · [原生 HH 选窗](../greenland_f263_kapisillit_native_support/RESULT_ZH.md) · [限读回执](receipt.json)

DMI 公共海洋观测 API 实际查询南北纬 **64.30–64.65°N**、西经 **50.65–50.05°W**，返回 0 个观测站。该框在 **20:41–20:52 UTC** 查询实测记录也返回 0 行，均无后续页。另实读同地 2024 潮汐预测表 **62,708 字节**，表时为 UTC−2，属于预报。两套资料均无船舶判读能力。 [DMI 海洋观测接口说明](https://www.dmi.dk/friedata/dokumentation/apis/oceanographic-observation-and-tidewater-api) · [Kapisillit 2024 潮汐表](https://www.dmi.dk/fileadmin/user_upload/Bruger_upload/Tidevand/2024/Kapisillit.pdf)

格陵兰渔猎管理机构公开监督资料给出船舶装备条件和年度检查汇总。2024 年公布的观察员覆盖率为 **15.5%**，定义为受航海日志要求的渔船航次中带观察员的作业天数占比。渔获数据 API 实读字段仅有年、月、国别、渔区和品种。现有两个公开入口均未提供这次过境所需的逐船时间、位置或完整观测覆盖。新增可评分船舶 **0**，可评分水域 **0 km²**。 [渔船监测说明](https://gfjk.gl/en/fisheries-control/vessel-surveillance/) · [检查与观察员统计](https://gfjk.gl/en/fisheries-control/inspection-statistics/) · [公开渔获 API](https://bank.stat.gl/api/v1/en/Greenland/FI/FI10/FIXFISH.px)

仅保存可复现程序和匿名聚合。用 Python、Requests、Shapely、PyPDF 与原生 HH 核查的依赖运行 `python -B probe.py NEW_RECEIPT.json`。复核使用 ASF 和 DMI 数据字段摘要，比对时排除每次签发会变化的 HTTP 响应体摘要。 [复现程序](probe.py)
