# 三套公开海事标注接回 Sentinel‑1 IW 原始采集

本轮核对三个公开来源和既有 **145 个**可匿名实读的 RFInject Sentinel‑1 IW Level‑0 母产品。东地中海 DARTIS 从完整产品号可直接查采集，新加坡候选表由作者公开筛选条件重建正式 GRD 产品号，德国 BSH／DGzRS 船摄影像的 MaCVi 公开版可直接读取船框。三条途径没有增加同次回波可核验的船舶真值、空海域或正式评分面积。 [公开原始数据目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [核查回执](receipt.json)

| 来源 | 实读与用途 | 匿名原始母景匹配 |
| --- | --- | --- |
| [DARTIS 作者数据](https://doi.pangaea.de/10.1594/PANGAEA.980773) | 5,515 条记录、3,621 个裁片名。从组合字段拆出 1,063 个 Sentinel‑1 IW GRD 产品。作者标签针对油膜和类似散射，公开表提供产品首尾时刻和裁片四角。 | 5 个 UTC 日相同；同卫星、绝对轨道和 datatake 的配对为 0。 |
| [新加坡船舶项目固定版本](https://github.com/Jeevithaswan/SAR-Ship-Detection/tree/7118b933ec51ba17605adc698941a955de9caf23) | 11,914 条模型候选来自 15 个开发采集。作者以 Sentinel‑1A、IW、VV/VH、升轨、相对轨道 171 和明确区域及日期规定 18 个采集，逐日 ASF 复原正式 GRD 编号。 | 有候选的 15 场与公域原始母景无同条带／同期配对。船舶与航标定位由作者算法提出，AIS 关联只支持部分候选。 |
| [德国 BSH／DGzRS 的 MaCVi 船摄红外发布](https://macvi.org/workshop/macvi26/challenges/thermal_object_detection) | 三个公开 COCO 分区共 1,258 图。877 张训练／验证图附 1,136 个船框和 1,392 个航标框。381 张测试图的参照框由挑战方持有。 | 全部公开索引只给数字帧名、图像大小、索引及部分许可号。逐帧曝光 UTC、GNSS、拍摄方向和采集编号缺失，时空配对待核定。 |

DARTIS 发布数据的同日相合不能抵消条带和实际地理范围的差异。油膜类和无油膜的海面裁片无法用于定义有船与无船。即使取得新的同次原始回波，也需要对相应海面另行核定船舶。 [DARTIS 论文与标注范围](https://essd.copernicus.org/articles/17/6807/2025/)

新加坡的产品号按作者列表顺序生成场景编号，并逐日要求 ASF 返回唯一 GRD。表中的模型候选不进入真值，其中三场作者留出的测试日期没有发布候选行。独立参考仍需有同步定位与地面覆盖的可审计记录。MaCVi 红外标注来自独立实船观测，可用于图像检测基准。只有原始曝光时钟、相机几何和所选水域的覆盖明确后，才有条件与原始 RD 进行逐对象连接。 [ASF 搜索接口](https://docs.asf.alaska.edu/api/keywords/) · [MaCVi 固定标注分区](https://github.com/alemamm/macvi26-thermal-od/tree/f8267f79e9ba85938d7dab719b7ce3606cd28c79/data) · [BSH 原始资料登记](https://api.datacite.org/dois/10.60751/z1w9-t249)

复算只读公开清单、标注表与目录，输出仅保存来源、哈希、官方采集编号和聚合计数，没有复制逐船标注、第三方全文或原生回波。

```powershell
python -B probe.py D:/SAR_PUBLIC_RD_CONTINUATION_20261201/independent_pass_inventory/catalog_cache receipt.json
python -B verify.py
```
