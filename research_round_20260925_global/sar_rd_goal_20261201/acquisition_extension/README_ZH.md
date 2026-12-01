# 新开发航过的实测回波与海域误报核验

公开验证参考中找到了两个有船舶标注、能与真实 Sentinel-1 Level-0 目录对上的新航过。2020 年 2 月 21 日的 S1B 是较完整的候选，目录时间覆盖了目标 SLC 的 27 秒。两景的目录和文件列表均可匿名读取，实际测量文件的匿名字节请求均被归档服务拒绝。本轮新增可训练或可计分的实测航过数为 **0**。[访问核验及轨道队列](public_access_observed.json)

## 两个开发候选

固定版本的 SARFish 卫星产品对应表含 50 个原始验证 SLC 产品。用既有普通汇总中的 15 个产品编号排除已用采集后，余 35 个。进一步要求卫星和绝对轨道组合、UTC 日期均与已用采集不同，剩 34 个产品，分属 32 个轨道组、30 个 UTC 日期。每颗卫星选最早符合条件的一景。相邻切片应按整个轨道组划分；这些场景仍与既有参考共享 SARFish/xView3 标注体系。[官方产品对应表](https://github.com/DIUx-xView/SARFish/blob/bfef9694946d192ce7f66c5c5f97d5be364de02c/reference/labels/xView3_SLC_GRD_correspondences.csv) · [固定版本的公开验证源表](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/DVD_dataset_generation/SLCvalidation.csv)

| UTC 日期与卫星 | 绝对轨道 | 源表不同事件 | HIGH / MEDIUM 船 | HIGH / MEDIUM 明确非船 | 同次采集 RAW 段数 | RAW 目录重叠并集 / SLC 文件名义时长 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2020-02-21 S1B | 020363 | 206 | 52 / 66 | 3 / 46 | 3 | 27.000 / 27 秒 |
| 2020-02-26 S1A | 031419 | 344 | 45 / 73 | 166 / 0 | 2 | 28.944 / 30 秒 |

表中对象按源表的采集与检测编号去重，属于整景计数。每个 RAW 产品在 Copernicus 和 NASA CMR 中均能交叉核对；匹配要求同卫星、IW 模式、双极化、绝对轨道、datatake 编号和时间重叠。2 月 26 日的 RAW 目录覆盖从名义 SLC 起点后 1.056 秒开始。后续如获得实测文件，仍需用脉冲时刻、各子波束 burst 和有效孔径确定能保留的目标与海面面积。[S1B 主 RAW 段官方记录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(042c62e7-21c6-58f6-9cd5-66d42800c721)) · [S1A 主 RAW 段 NASA 记录](https://cmr.earthdata.nasa.gov/search/granules/G1700848926-ASF.json)

## 目录与实测字节

两景的 5 个对应 RAW 产品在 CDSE 目录均为在线，CDSE 与 NASA CMR 查询均为 HTTP 200。对每个产品只请求前 16 字节。CDSE 的产品下载和文件节点均返回 401。S1A 节点为 ZIP，S1B 节点包含真正的 VH 测量 DAT，文件目录本身返回 200。ASF 下载按 307、302、401 跳转至 Earthdata 登录端点，CMR 列出的 S3 数据对象匿名请求均为 403。CDSE 另有三个 S1B 解包测量文件的 S3 路径，匿名读取也都返回 403。各入口的响应主机、状态码及字节范围均列于观测记录。[ASF 获取说明](https://asf.alaska.edu/services/) · [CDSE 数据接口](https://documentation.dataspace.copernicus.eu/APIs/S3.html) · [访问核验](public_access_observed.json)

同一程序访问受 ESA 资助的 SAR Mission Performance Cluster 公开样例，状态码依次为 301、302、206，归档长度为 15,280,586,762 字节，前 16 字节的 ZIP 标识验证通过。该样例的日期是 2020 年 6 月 8 日，可作为匿名读取和独立解码的对照；本轮没有与其配对的船舶地面参考。观测记录仅保留状态、长度和文件类型；未保存归档字节、签名查询串或账户信息。[样例官方入口](https://sar-mpc.eu/test-data-sets/) · [NASA 的 Sentinel-1A Level-0 说明](https://data.nasa.gov/dataset/sentinel-1a-raw-be15d)

## 独立复核海域虚警的公开来源

| 公开来源 | 可核验的对象 | 可用范围 |
| --- | --- | --- |
| LS-SSDD-v1.0 | 专家标注 15 景 Sentinel‑1 GRD，完整保留 9,000 个裁片，包括无船背景。公开了参考船框。 | 可在相应独立海域评价模型相对公开标注的误报。作者说明 AIS 有覆盖和时差，Google Earth 使用相近日期，对全部未知告警仍需同时相复核。发布的图像是 GRD 强度产品。[原始论文第 3 节](https://www.mdpi.com/2072-4292/12/18/2997) · [作者数据入口](https://github.com/TianwenZhang0825/LS-SSDD-v1.0-OPEN) |
| JRC 与合作者的四检测器对照 | 专家结合可用 AIS 逐一复核四个系统的所有报告，并补入漏检船，采用独立的 RADARSAT‑2 和 COSMO‑SkyMed 影像。 | 给出了适用于新验证批次的告警复核方法。检索到的机构记录提供论文和结果，尚未核实可下载的逐告警判定、同期独立全域观测及对应 Sentinel-1 回波。[机构记录](https://publications.jrc.ec.europa.eu/repository/handle/JRC101032) · [原稿第 III 节](https://upcommons.upc.edu/bitstream/2117/90564/1/SMMSW_JSTARS-2015_revised.pdf#page=5) |
| OSPAR 海上设施历史清册 | 提供设施位置、运营状态和生产起始时间，可用相邻年份资料筛查当时存在的固定设施。 | 可为部分离岸非船候选提供独立依据，邻近作业船仍需同时相图像核实。清册覆盖特定设施和地理范围。[历史版本和资料下载](https://odims.ospar.org/en/submissions/ospar_offshore_installations_2023_01/) |

在上述公开源中，尚未核实与这两景同时相、覆盖全部可搜索海面，并对每个未知告警给出独立类别判定的公开资料。真实海上虚警密度保持未评分。能够取得授权的同次 RAW 后，队列优先核验 S1B 的中央 RAW 段，随后核对聚焦产品、几何和分母。后续模型每个工作点的全体告警须按实际复核状态保留“船、非船、未决”三类。[工程中真实海上目标判定的限制](https://www.mdpi.com/2072-4292/9/3/246)

在研究目录执行下列命令可重新生成队列和访问记录。输入只有上游公开元数据以及既有采集的普通汇总。独立测试保持未评分。

```text
python acquisition_extension/probe_public_raw.py --metadata engineering_local --native-admission native_admission.json --out acquisition_extension/public_access_observed.json
```
