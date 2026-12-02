# 亚得里亚海同次公开回波、聚焦图与历史固定设施

2022 年 10 月 6 日的一次 Sentinel‑1A 观测同时具备可匿名读取的 VH 复回波、同轨聚焦 VH 产品，以及独立于雷达的固定海上设施档案。在原始产品、匹配的聚焦突发和名义海水三者的公共足迹内，两期官方档案交叉确认 **50 处固定水面设施**，其中 **22 处在 2020 年已明确登记生产支持、转运或增压用途**。这使该过境可用于后续检验模型是否把特定类型的固定设施识别为船。[公开基线](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vh-20221006t051943-20221006t052016-045317-056af5.zarr) · [设施入场汇总](structures.json)

| 实际核验项目 | 结果 |
|---|---:|
| 原始采集及极化 | 05:19:43–05:20:16 UTC，VH |
| 公开原始接收段，与两个聚焦目录均唯一对应 | 37 / 37 |
| 名义突发足迹覆盖部分海水的接收段 | 18 |
| 原始产品名义海水面积 / 再交聚焦突发后的名义海水面积 | 13,453.64 / 12,099.73 km² |
| 两期档案符合条件的设施，原始海区 / 公共突发海区 | 57 / 50 |
| 公共海区有固定设施 / 有明确早期用途的突发数 | 8 / 6 |
| 可匿名读取 TIFF 文件头的同次 VH GRD 图幅 | 3 |
| 实测回波生成的原生 RD，方位多普勒 × 斜距格数 | 64 × 512 |
| 已完成原生像元归属的设施数 | 0 |
| 实测可评分海域、全海船舶数、全海虚警密度 | 尚未建立 |

**空间和时间配对。** 父产品为 `S1A_IW_RAW__0SDV_20221006T051943_20221006T052016_045317_056AF5_E642`。按源采集、绝对轨道、子波束、极化和时间匹配 NASA ASF 与 Copernicus Data Space 的聚焦突发目录。对应的两份多边形最小交并比超过 0.999999；该数衡量目录一致性。各段起点来自首个仪器包，最后一段终点由其脉冲数与首包 PRI 推算。面积来自与 Natural Earth 海水相交后的等积投影，尚未扣除脉冲窗、成像边界及实际搜索格支持。三个同次 GRD 图幅都以 HTTP 部分读取验过 TIFF 头。[核验代码](admit.py) · [聚合面积及日期](catalogue.json) · [NASA ASF 突发集合](https://cmr.earthdata.nasa.gov/search/concepts/C2709161906-ASF.html) · [Natural Earth 海水底图](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-ocean/)

**设施身份与时间。** 欧盟 EMODnet 的油气设施汇编在父产品内列有 86 条记录，其中意大利 71 条、克罗地亚 15 条。意大利条目引用本国主管部门，未作为第二份独立身份佐证。实际入场采用意大利 UNMIG 的早期工作簿和海上安全委员会截至 2022 年 12 月 31 日的议会报告。早期工作簿内部写明资料截至 2020 年 6 月 30 日、2020 年 10 月 19 日更新；网站目录所示的较晚日期不能替代该档内的日期。以同名、两期位置相距不超过 100 m、2020 年及以前已安装、海拔高度为正、年末列为固定类型等条件交叉确认，排除了注明海底、浮式、停用等记录。22 处有早期明确用途，逐设施在过境当天的实际运行状态没有直接观测。克罗地亚设施未计入 50 处。设施可能与维护船等共处；登记点也没有天然指定某个 RD 像元。[早期官方工作簿](https://unmig.mase.gov.it/wp-content/uploads/2018/08/piattaforme.xlsx) · [2022 年度议会报告](https://www.mase.gov.it/portale/documents/d/guest/all_1_relazione_al_parlamento_2022-doc-pdf) · [筛选代码](structures.py)

**成像前实读。** 在至少有 1,024 个脉冲、名义海水覆盖至少 75% 的段中，按时间取第一段，在其距离轴中部取连续样本。选择过程没有使用设施位置。3 个原始回波块合计 590,964 字节，读取连续 64 个脉冲与 3,883 个快时间样本，复数样本非零率为 93.23%。按实测发射啁啾匹配滤波，再经慢时间 Hann 窗与傅里叶变换，获得 64 × 512 的有限功率矩阵。频率间距为 26.8301 Hz，斜距采样间隔为 2.3296 m。直接复数相关、显式傅里叶和能量检验的相对误差均低于 2.1 × 10⁻¹⁵。该小段尚未地理定位；现有结果仅证明普通基线支持原生 RD 构建。单设施可见率、整海查准率、召回率或误警率目前均无分数。[复算代码](native.py) · [回波与聚焦入口实读记录](native.json)

**许可与数据范围。** 基线发布方 RFInject 在许可文件中使用 CC0-1.0，原始 Copernicus Sentinel 数据按其使用条款注明来源。EMODnet 元数据标示 CC BY 4.0，资料整编方为 Cogea Srl。意大利主管部门法律声明对未另行注明的站点材料采用 CC BY 4.0。这里仅提供通用代码、匿名汇总与官方入口。聚焦文件头和设施登记不能提供同期逐船标签；这次入场尚未取得具有足够时间分辨率及覆盖证明的民船参考，也没有机构保证对全部非船物体编目。[RFInject 许可证](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/LICENSE) · [Copernicus 数据条款](https://dataspace.copernicus.eu/terms-and-conditions) · [EMODnet 产品与来源](https://ows.emodnet-humanactivities.eu/geonetwork/srv/api/records/ddbe3597-4e3f-4e74-8d31-947c4efef2e9/formatters/xml) · [意大利主管部门法律声明](https://www.mase.gov.it/portale/web/guest/note-legali-e-informativa-privacy)
