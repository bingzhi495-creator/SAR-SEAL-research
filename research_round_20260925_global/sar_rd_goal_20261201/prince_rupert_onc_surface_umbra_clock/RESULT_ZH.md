# Prince Rupert 科学岸基相机与原生 Umbra 时窗核验

Ocean Networks Canada（ONC）的 Ridley、Digby 两台科学相机在 2024-05-29 均有实际公开日回放，在 Umbra-05 的 22.638337 秒采集两侧也各有两台相机的绝对 UTC JPG 档案记录。**最接近雷达的 JPG 时标晚 84.360978 秒。** 实读视频可见 Ridley 机位有人造码头、一艘近岸小船及可见航道的一部分；同批 Digby 画面主要是树丛和天空。日回放没有逐帧绝对时钟或经标定的水面覆盖。新增独立可评分水域仍为 0 km²。

| 记录 | 实测 UTC 或可解码的证据 |
| --- | --- |
| Umbra-05 名义目录中心 | 2024-05-29 18:18:25.300001 |
| 已核验 CPHD 实际首尾脉冲支持 | 18:18:14.000685–18:18:36.639022 |
| 两机位时间单独登记的前一张照片 | 18:15:01，早于首脉冲 193.000685 s |
| 两机位时间单独登记的后一张照片 | 18:20:01，晚于末脉冲 84.360978 s |

每个机位的整日文件元数据为 00:00:00–23:59:59 UTC。文件经官方公开网页使用的媒体端点真实返回 HLS。Ridley、Digby 分别为 5 个、6 个 TS 分组，播放总长均为 57.60 s。两组媒体索引均没有 `EXT-X-PROGRAM-DATE-TIME`。整日视频的压缩时间比不是正式曝光时钟。实际读了两个机位各四个分组的 1,499,864 B 前缀并解码首帧，两个机位均为 1,280×720，8 个视频前缀共 11,998,912 B。源日视频大小分别为 71,094,013 B 和 141,332,302 B，未下载全视频。公开播放器以只读端点列明历史文件，注册用的 OpenAPI 端点在匿名查询情况下返回 401。这里的 HLS 路径来自公开网页组件。[ONC 港区公开仪表盘](https://data.oceannetworks.ca/PrinceRupertPort) · [ONC 开放档案 API 文档](https://oceannetworkscanada.github.io/api-python-client/Code_Examples/Download_Archived_Files.html)

ONC 明确说明 Ridley 视向北、跨主航道。在实际样帧中可见的局部水域缺少官方标定、物理面积、最小可识别船长和遮挡范围。独立绝对钟照片记录在所查 18:15–18:21 UTC 内每机位恰好两条，真实雷达时窗内为零，未实读近时绝对钟 JPG 的像元。本次取得同日、独立、非 AIS 光学候选，但没有把样帧中肉眼看到的小船作为过境时正例，也无法证明其他海面无船。只保留聚合、源地址和响应摘要，未保留视频、图像或个人/船只身份。[Umbra 固定产品条目](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/sar-data/task-data/224090df-a9b9-4a6f-8527-c1567bc5dfd1/2024-05-29-18-18-25_UMBRA-05/2024-05-29-18-18-25_UMBRA-05.stac.v2.json) · [此前 CPHD 科学时窗核验](../japan_canada_reference_intake/RESULT_ZH.md)

`python -B probe.py receipt.review.json` 复算官方当前提供的日期档案和两路 HLS 各一个近时播放片段的首帧，依赖 `requests`、`Pillow`、`ffmpeg`。正式脚本只复算两个必要视频前缀。
