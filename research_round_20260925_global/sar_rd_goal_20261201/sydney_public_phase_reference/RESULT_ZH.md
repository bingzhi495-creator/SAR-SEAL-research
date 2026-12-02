# 悉尼港同次采集公开相位历史及独立船舶参照核验

## 雷达与时间

候选为 2023-08-01 悉尼民用港区的 Capella C10 X 波段 HH 聚束采集，发布方 collect ID 为 `7568ed3e-d323-41c8-8b8f-1817a6f73211`。CPHD、GEC、SLC、SICD 同属这一采集。四个科学对象均实际返回匿名 HTTP 206，文件总长分别为 33,543,276,736、312,354,602、1,168,351,533、3,854,670,641 字节。各对象和原始 STAC 链接见 `radar_archive_receipt.json`。读到 CPHD 1.1.0 的 XML、五个脉冲向量记录及一段 128 字节实际复数样本，样本有限且非零。采集维度为 193,820 个脉冲向量 × 43,200 个频率采样，信号格式 CI4。此源允许按有限字节范围读取真实成像前相位历史。发布方对开放集合使用 CC BY 4.0，衍生数据按其条款署名并说明变更。[Capella 海事目录](https://capella-open-data.s3.us-west-2.amazonaws.com/stac/capella-open-data-by-use-case/capella-open-data-maritime/collection.json) · [许可](https://www.capellaspace.com/legal/data-licensing)

先用同采集 GEC 提供的 134 个带时间戳的 ECEF 位置与速度做三次 Hermite 插值，再各用 CPHD 中心一条记录对准发射与接收相对时间。发射偏移为 −19.795161318 s，余下四条保留记录最大位置残差 2.312 mm。发射区间为 11:39:07.204838684 至 11:39:27.202738844 UTC，中点向量为 11:39:17.254812998 UTC。修正后最后一个接收时间与发布方 GEC 停止时间相差约 61.6 μs。上述检验约束同传感器产品的时间对准，匹配船轨还需计入外部报文时差、运动和雷达投影误差。地理范围固定为两份官方 STAC 几何的交集。

## 独立船舶参照

澳大利亚海事安全局（AMSA）的 CTS 船位来自地面和卫星 AIS 接收机。IMOS/AODN 提供匿名范围访问的 2023 年 8 月 Parquet 对象，实际总长 30,891,450 字节。只读 65,536 字节文件尾可取得页脚和 UTC 统计，确认 1,420,970 条报告、两个排列范围横跨整月的行组及可分别读取的时间、位置、航向、速度和匿名标识列。两个行组的经纬度列总计 15,065,767 个压缩字节，按时间过滤仍须处理其行组布局。独立 AIS 供覆盖范围内的正例和运动一致性参考，船位沉默需保留为未验证。IMOS 版本为 CC BY-NC 4.0。数据源署名：Australian Maritime Safety Authority and Australia’s Integrated Marine Observing System, enabled by the National Collaborative Research Infrastructure Strategy (NCRIS)。[原始 AMSA 月档入口](https://www.operations.amsa.gov.au/spatial/DataServices/DigitalData/Download?contentItemId=450) · [AODN 来源与条款](https://portal-edge.aodn.org.au/details/2a5739e7-0cb8-444a-b83b-b2bc841b0ce8?tab=summary) · [IMOS 公开访问说明](https://imos.org.au/news/mapping-vessel-traffic-across-australias-oceans)

Transport for NSW 的独立 GPS 车辆位置提供另一条证据来源。历史 API 文档收录 SydneyFerries 的 `VehiclePosition`，运营方说明车船定位数据来自 FOCIS 船载系统。公开数据目录标明下载须登录，日期文件的无签名对象实测返回 404，因而这次无需账户的途径未取得该日 GPS 位置，也未核实实际 GPS 报文时间覆盖。另核查了 Sentinel-1C/D 自带 AIS。Copernicus 官方支持在 2026 年 3 月确认该产品仅供指定实体访问。[TfNSW 历史档案](https://opendata.transport.nsw.gov.au/dataset/historical-gtfs-and-gtfs-realtime) · [渡轮定位技术说明](https://developer.transport.nsw.gov.au/sites/default/files/2023-08/TfNSW_Realtime_Ferry_Technical_Doc.pdf) · [Copernicus AIS 可用性](https://forum.dataspace.copernicus.eu/t/availability-of-sentinel-1-ais-data/4798)

## 粗粒度覆盖与下一次可复核提取

用 `python verify_sydney.py source_lock.json` 保存同次雷达验证、时钟与档案页脚。随后用 `python verify_sydney.py --lock source_lock.json coarse_coverage.json` 运行未使用模型的可行性检查。它在内存中只投影 `eventDate`、`h3Index` 和 `craftID` 三列，限制传输不超过 8 MiB，按固定孔径或固定中心时间窗求交。以 H3 与雷达共同足迹相交为上界，以整个 H3 单元在足迹内为可确认的地理下界。只保存各时间窗的聚合计数。用 `--release-receipt source_lock.json radar_archive_receipt.json` 可从原始核验副本生成公开收据，包含官方来源链接、足迹算法、官方几何内容摘要及与粗覆盖收据一致的核验副本 SHA-256。公开收据省略足迹顶点，准确船位、标识、逐报文时间和 H3 值均未保存。

实际通过七次 HTTP 206 在内存中读取 8,193,459 字节。观测到的 H3 层级为 4，官方给出的典型单元面积约 1,700 km²。孔径时段和中心 ±60 s 两个窗口中，与足迹相交的单元内都为 0 条。放宽至 ±120 s 和 ±300 s 则分别有 2 条和 12 条，对应 2 个和 12 个不同匿名标识。各窗口内没有整格落入足迹的报告。即便放宽至 ±300 s，所有相交单元中也只有每个标识一条报告，未得到可在孔径中点两侧内插的同船轨迹。相交计数只给出粗空间上界，未核验单条位置。AMSA/AODN 这一来源因此暂不具备所需的参照密度，停止继续读取经纬度列或为此获取成像数据。

后续盲验证使用同一雷达源和校正时钟，先冻结雷达点位、算法配置和核验规则，再按预定 UTC 时间窗读取两组经纬度及速度/航向列，选择 AIS 位置处于两份官方雷达多边形共同覆盖且有孔径中点双侧报文的轨迹。内插前登记最大报文间隔和几何误差界，并记录将固定位置或移动船位投影到雷达几何和图像几何的方法。若公开档案的时空覆盖不足，保留该景可检验雷达物理对应关系的资格及独立船舶评分的未完成状态。当前未运行模型，未得出场景命中率，未计入已预先保留的正式确认集。

