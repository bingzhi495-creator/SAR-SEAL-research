# ICEYE Rotterdam 与 Durban 视频的实际采集时间

**采集日期就是卫星实际照射并记录回波的日期。** Rotterdam 影像采于 **2024 年 9 月 4 日 00:35:36.213–00:35:57.436 UTC**，Durban 影像采于 **2024 年 3 月 5 日 10:55:17.300–10:55:40.341 UTC**。两份开放文件的创建日期是 2025 年 12 月 18 日，属于产品打包。两段 MP4 都按每秒一帧播放 25 秒，这个播放时钟也不表示卫星采集了 25 秒。[两景实读回执](availability.json)

## 三种时钟的核验

| 样本 | 卫星采集长 | MP4 播放规则 | 本次实读 TIFF／MP4 元数据 |
|---|---:|---|---:|
| [Rotterdam](https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/stac-items/2024/09/ICEYE_U14ZW3_20240904T003536Z_4228243_X38_SLEDP.json) | 21.223 s | 25 帧，1.000 s／帧 | 26,430／1,066 B |
| [Durban](https://iceye-open-data-catalog.s3.us-west-2.amazonaws.com/stac-items/2024/03/ICEYE_KDWN1B_20240305T105517Z_3521349_X23_SLEDF.json) | 23.041 s | 25 帧，1.000 s／帧 | 26,662／1,086 B |

ICEYE 规格明示逐帧中心时间相对于 SAR 采集起点，逐帧 GeoTIFF 标签命名为 FRAME_MID_TIME、FRAME_DURATION、FRAME_POS 和 FRAME_VEL。实际开放的两幅 COG 各有一个根目录和三个概览目录，四个目录的标签类型、数量及所有可定位的文本元数据均已核对。根 GDAL XML 只给 25 个波段各自的 NAME、OFFSET 和 SCALE，波段名称均为 Frame。四个时间与轨道标签也未出现在嵌入的 ICEYE_PROPERTIES 或逐产品 JSON 中。嵌入属性给了每景 50 条带 UTC 的轨道状态，覆盖整次雷达采集，未明确关联到 25 个视频子孔径。[厂商 VID 逐帧标签定义](https://sar.iceye.com/5.2.8/productFormats/vid/) · [当前 VID 规格](https://sar.iceye.com/latest/productspecification/dataproducts/)

MP4 经匿名范围请求定位到 moov，只读容器和索引。两份媒体时基都是每秒 16,384 单位，25 个样本各为 16,384 单位。编辑列表为从零开始、正常速度的 25 秒单段，展示时刻为第 0–24 秒。媒体创建和修改时间字段均为零，无逐帧捕获 UTC，也无把播放器时间锚到雷达采集时钟的元数据。容器时序可用于播放与帧索引复核，实际量化船速应使用采集时钟。[Apple MP4/QuickTime 样本时序说明](https://developer.apple.com/documentation/quicktime-file-format/time-to-sample_atom)

## 可以复算的角度与逐帧推算边界

用嵌入公开轨道状态的位置、速度做三次 Hermite 插值，以厂商景中心和平均场景高度为同一地面点，计算实际采集首末的视线。Rotterdam 的首末三维夹角约 **14.029°**，水平投影方位分别为 **84.538°／58.166°**；Durban 约 **17.907°**，水平投影方位 **79.586°／126.163°**。这些是公开轨道在采集首末的地面名义几何。厂商单独给出的整幅合成孔径角是 13.874°／17.095°。厂商处理定义与这里选定的地面点、时间端点不完全一致，两类角度各自保留。[轨道状态、角度和孔径字段说明](https://sar.iceye.com/6.0.8/productFormats/metadata/) · [计算结果](availability.json)

波段布局有一个可利用的线索。用 25 个子孔径、各自带宽及 9.47% 的相邻频带重叠计算覆盖宽度，Rotterdam 为 112,642.367 Hz，Durban 为 141,471.138 Hz，与厂商标注的总处理带宽分别只差 0.445 和 0.425 Hz。若假定 25 带等步长铺满整段观测频带，并按静止景中心的单站几何多普勒反解时间，相邻中心间隔分别约为 **0.840–0.855 s** 和 **0.907–0.935 s**。按同样覆盖比例直接在时间轴均布，得到 **0.845 s** 和 **0.918 s**。两种假设的中心时间最大相差 30 ms 和 55 ms。这个差值只度量两个模型之间的差异，不能用作实际逐帧时间误差上限。输出主表保留逐带的条件时刻、条件入射与方位角及频带反演下的有效时长和转角。[两套条件序列](availability.json)

可以先按 GeoTIFF 波段检查像素位移和背景配准，以邻近静物及多帧重复性为对照，并报告每帧或跨固定波段的位移。需要给出 m/s 或按视线速度纠偏时，应先取得能确认这两份产品的 FRAME_* 表或使用带自身相位中心和逐脉冲时间的 CPHD。采用上述两套推算作为敏感性分析时，结论须保留这一条件。全程只读约 114 kB 的公开元数据及容器索引，没有读取视频样本流或 TIFF 像元。[复算程序](inspect_frames.py)
