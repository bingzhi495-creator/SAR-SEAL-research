# 开发海面的公开身份资料

核查限于 2020 年 8 月 24 日和 9 月 10 日两个既有开发海域。目的是检验第三方船载导航或现场调查能否给历史 RD 报警增添身份依据。检索从海域和采集时间出发，独立于模型分数和个体身份。

## 三个公开入口

- 佛罗里达州立大学 SAMOS 汇集参与研究船等海上平台的机载导航与海气观测，通常每分钟报告一次。枚举 research、intermediate、quick 三个公开目录下的全部平台及 2020 年子目录。以平台和 UTC 日期去重，按上述等级选最高质量可用文件，同级选最新版本。通过 OPeNDAP 只读时刻、经纬度和元数据。每个日期抽同规则下排序第一份原始日文件，用 netCDF 第二种解码检验时钟及坐标小数转换。上述选择仅使用版本与文件名。[NOAA 归档说明](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.nodc%3ACOAPS-SAMOS) · [FSU 总目录](https://tds.coaps.fsu.edu/thredds/catalog_samos.xml) · [项目数据管理方案](https://samos.coaps.fsu.edu/html/docs/SAMOS_DMP_for_NOAA_6Nov2019_v05.pdf)
- NOAA NCEI 的 ICOADS 收录船舶、漂流浮标、锚泊浮标等来源的海面报告。请求 UTC 当天涵盖名义水域、各边另扩 0.01 度的矩形，并在本地复核水域、边缘和报告时间。该集合与其他海气资料可能共享报告，数量不能跨库相加作为独立个体数。[NOAA 数据与版本说明](https://www.ncei.noaa.gov/products/international-comprehensive-ocean-atmosphere-data-set) · [NOAA 数据服务](https://www.ncei.noaa.gov/support/access-data-service-api-user-documentation)
- 尼日利亚 NOSDRA Oil Spill Monitor 提供源于联合调查走访的事故记录。使用官网日期筛选接口只下载两个日期的记录，检查事故日期、位置、设施类型和现场调查日期是否齐备。调查单位是事故；同日记录本身不能把某个散射峰归为船或非船。数据由监管机构更新，属于回顾检索。[NOSDRA 数据说明](https://www.nosdra.oilspillmonitor.ng/data.html) · [监管部门的公开筛选与下载入口](https://nosdra.oilspillmonitor.ng/osm-2019/)

## 资格与复算

沿用两日公开受理的水域边界及 20 m 有效面积定义。用 EPSG:32631 检查名义水域与向外 250 m 的上界。后者涵盖原有 200 m 配对容差、有效格边缘及取整误差。时间距离取报告时刻到产品完整接收时段的最小距离，同时报告 30 秒和 5 分钟两道门槛。海面外的报告、观测时段外的移动船位、仅到日的事故记录均不能独立确认单个报警身份。如果在宽松上界内发现同期位置，还须核对实测有效格、对象类别和原报警关联。

从本目录依次运行 `python -B audit.py`、`python -B independent.py`。两者均接受 `--project`、`--data` 和 `--out`。工作缓存只存于数据根同名目录。对外只交付通用源码、方法、匿名汇总及研究结论。
