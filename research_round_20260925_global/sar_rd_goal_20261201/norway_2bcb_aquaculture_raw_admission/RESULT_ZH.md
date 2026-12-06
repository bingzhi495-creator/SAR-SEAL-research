# 挪威 2BCB 同日独立海上养殖调查与原生回波

Sentinel‑1A 公开原始产品 `2BCB` 提供一处新的固定非船候选场景。在挪威渔业局 2019 年 5 月 11 日至 7 月 10 日的 C 类海底环境调查数据中，`2BCB` 母产品外接矩形内共 7 条记录，名义原始足迹内有 6 处有许可的海水养殖调查地点，其中 1 条与卫星采集同日（2019‑06‑10）。当天记录的位置落入同次 SLC `72EE` 的 `140283` IW2 和 IW3 VH 名义轮廓。在这个查询窗内共有 8 个 `72EE` VH 突发覆盖至少一个调查地点。C 类调查提供独立于雷达图的海上养殖地点证据。调查只给日期，无时分秒。 [渔业局环境监测说明](https://www.fiskeridir.no/akvakultur/miljoovervakning) [公开 C 类调查层](https://gis.fiskeridir.no/server/rest/services/eksterne_tjenester/FiskeridirAPI_akva_feature/FeatureServer/7) [原始产品科学目录](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G1618034231-ASF)

| VH 原生组 | 原生首包 UTC | ASF 突发及首个输入时刻 UTC | 时差 | 实读原生复算 |
| --- | --- | --- | ---: | --- |
| 26，IW2 | 05:29:24.110832 | `G3053868825-ASF`，05:29:24.110823 | 9 µs | 733,996 字节，16×512 RD |
| 27，IW3 | 05:29:25.188866 | `G3053869113-ASF`，05:29:25.188860 | 6 µs | 755,836 字节，16×512 RD |

两组均实际匿名读取了连续 16 个回波的原生字段及其复数阵列块。用各组包头记录的发射参数进行距离压缩，并对慢时间加 Hann 窗做傅里叶变换。各得 8,192 个有限非零系数，距离压缩独立直接求和的相对误差均小于 3×10⁻¹⁶。复算选择了突发开头和中间斜距的固定控制窗，当前匹配证据只到整突发层级。 [RFInject 复数波形](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) [IW2 同次科学条目](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3053868825-ASF) [IW3 同次科学条目](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3053869113-ASF)

同日调查的原始报告链接返回 HTTP 404。该地点在渔业局另有网箱安装范围记录，证书日期为 2021‑01‑08。现有证据无法确认 2019 年该过境时刻的网箱轮廓或原生像素命中，因此尚未计入经确认的非船误警，也未增加可评分海域。复算文件仅保留聚合数值，无场址明细、复数样本或船舶位置。 [公开安装范围层](https://gis.fiskeridir.no/server/rest/services/eksterne_tjenester/FiskeridirAPI_akva_feature/FeatureServer/39)
