# Oulu EB0C 同期泊位记录和原生回波核验

2021 年 9 月 22 日 15:49:39–15:50:12 UTC，Sentinel‑1B EB0C 采集覆盖芬兰 Oulu 港。Fintraffic 的公开历史港务记录显示，Oritkari 102 和 Nuottasaari 201 两个泊位各有一个不同登记的实际到离泊区间覆盖整段采集。两区官方代表点进入同一 IW2 突发的标称足迹，且已从同一突发实读组 1 的 VV 原生回波。港务时间、突发时间和波形时间已对齐到各自的定义，泊位到原始斜距格的映射仍待验证。新增可正式评分的船舶和海面积均为 0。 [Fintraffic 海事数据](https://www.digitraffic.fi/meriliikenne/) · [母景元数据](https://cmr.earthdata.nasa.gov/search/granules.umm_json?provider=ASF&producer_granule_id=S1B_IW_RAW__0SDV_20210922T154939_20210922T155012_028813_03704F_EB0C)

## 港务记录和空间约束

| 港区和泊位 | 实际靠泊 UTC | 实际离泊 UTC |
| --- | --- | --- |
| Oritkari `OR/102` | 2021‑09‑22 11:55 | 2021‑09‑23 11:15 |
| Nuottasaari `NS/201` | 2021‑09‑21 03:20 | 2021‑09‑24 04:45 |

同一港务 API 的 6 日查询返回 6 条，14 日查询返回 15 条，两者均保留相同的两个去重登记及同泊位区间。四个实际到离时间的来源均标为 `Agent`。记录提供接报的历史到离泊事件，缺少采集时刻实测船心、船型边界和港池全水面查全率。Kemi、Tornio 和 Raahe 的回执只用于相邻港务来源检查，未建立另一个得分区。 [Portnet 历史查询](https://meri.digitraffic.fi/api/port-call/v1/port-calls?locode=FIOUL&from=2021-09-17T00%3A00%3A00Z&to=2021-10-01T00%3A00%3A00Z)

港务字典给出两个港区代表点，并确认泊位编号归属，泊位记录本身没有坐标。Oulu 港务 2017 年图第 33 页及公开限深表均实读核对了两个泊位编号。港图未做地理配准。Traficom 在该港区的 `Berths_L` 空间查询返回 0 条，Oulu 港公开相机已知 JPEG 路径在 2021 年 9 月 21–23 日的 Internet Archive 索引返回 0 条。实际泊位几何、水侧船体位置和同期相机帧仍未取得。 [港务字典](https://meri.digitraffic.fi/api/port-call/v1/ports) · [港图第 33 页](https://ouluport.com/wp-content/uploads/2018/04/jatehuoltosuunnitelma2017liitteineen.pdf#page=33) · [港区限深表](https://ouluport.com/en/berth-specific-draft-restrictions-for-vessels/) · [港区相机](https://ouluport.com/en/live/webcam/)

## 同一突发的真实波形

两个港区代表点均落入 `185108 IW2 BC54` 的官方 VV 与 VH 多边形，时间为 `15:49:40.246432–15:49:43.358544 UTC`。公开 RFInject `burst_1` 的 32 个连续 VV 脉冲实读时间为 `15:49:40.246437–15:49:40.267784 UTC`，首包比官方突发起点晚 5 微秒。三块压缩回波共 668,274 B，计入包头和数组元数据共 878,941 B。对中心斜距样窗生成 `32×512` RD，直接距离相关和直接 DFT 互校相对误差分别为 `4.72×10⁻¹⁶` 和 `1.19×10⁻¹⁵`。中心样窗验证了同一突发的物理处理链，未划定对两个泊位的有效波束和斜距覆盖。 [CMR VV 突发](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2988786797-ASF) · [CMR VH 突发](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2988787072-ASF) · [RFInject 公共入口](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

既有 EB0C 海面盲扫按距岸 350 m 内退和 250 m 全角格验收，原口径单列 278.625 km²。本次未复查旧域单元，也未把新的近岸泊位记录或原生局部样窗计入其真值、面积或得分。 [既有盲扫方案](../finland_eb0c_fixed_positive_blind/PROTOCOL_ZH.md) · [既有盲扫结果](../finland_eb0c_fixed_positive_blind/RESULT_ZH.md)

`python verify.py` 离线核验固定回执。`python probe.py new_receipt.json` 可重查匿名公开来源并生成新回执。联网复算复用已有 Ballard 有界读取和 CAB1 原生样窗代码，需要保留同级工程目录及其中的公开依赖。港务和索引服务可以回填，保留本次响应摘要和哈希供核对。 [固定回执](receipt.json) · [联网复算](probe.py) · [离线核验](verify.py)
