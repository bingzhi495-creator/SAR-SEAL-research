# Lillevik 历史岸基相机与 2BCB 原生距离—多普勒

实际读取了 Gimsøy Lillevik 在 2019 年 6 月 10 日的历史照片，并配对同次公开 Sentinel‑1A 过境 `2BCB` 在相机附近的 VH 第 21 组。照片的档案时刻是当地 **07:30:09**，按相机图库代码所用 `Europe/Oslo` 转为 **05:30:09 UTC**，晚于第 21 组目录突发 46.195 秒，晚于母产品目录结束 36 秒。全天档案的 276 个文件时间都未进入母产品 32 秒时窗。JPEG 的 EXIF 和 XMP 均无独立的曝光时间字段，当前公开图库配置支持时区解释，2019 年相机钟差、传输和现场标定仍未知。 [历史档案](https://lilleviklofoten.no/webcam/?type=day&date=20190610) · [目标帧页面](https://lilleviklofoten.no/webcam/?type=one&image=20190610073009) · [图库时区](https://github.com/cloveras/webcam/blob/main/WebcamConfig.php)

目标全幅 JPEG 返回 **29,648 B**、**640 × 480**。实帧中近岸和对岸间可见水道，云层遮住远景上方，画面未提供可确认的独立船位。运营者指向西侧 Middagstind 与 Kvalnes，公共地名数据核对的参考方位为 **262.716°** 与 **290.525°** 附近。运营者脚本保留文件名时间后缀并为匹配照片写入版权标记，未核实这张照片的开放再发布许可。成果只保存证据链接、元数据和 SHA‑256。 [运营者视野说明](https://lilleviklofoten.no/en/webcams/) · [站址](https://lilleviklofoten.no/en/location/) · [地名字段](https://www.kartverket.no/en/api-and-data/stedsnavndata) · [图库重命名和版权代码](https://github.com/cloveras/webcam/blob/main/cron/rename_and_make_mini_images.sh)

## 足迹与水域范围

ASF 所查附近 10 条条目对应 5 个实际突发和 VH/VV 两种极化。相机在 **066_140281_IW3** 名义足迹内，距此前 LoVe Node 1 的 **066_140278_IW3** 名义突发约 **47.112 km**。以发布者的西向说明设置方位 **225–315°** 的诊断扇区，扣除 Natural Earth 陆地面。该几何近似未定标相机的真正视野，也未剔除岸线遮挡或核实雷达有效格，仅用于核对可能的水域重合。 [同次母产品](https://cmr.earthdata.nasa.gov/search/concepts/G1618034231-ASF.umm_json) · [相机附近 VH 突发](https://cmr.earthdata.nasa.gov/search/concepts/G3053868896-ASF.umm_json) · [LoVe VH 突发](https://cmr.earthdata.nasa.gov/search/concepts/G3053869139-ASF.umm_json) · [Natural Earth 公开陆地版本](https://github.com/nvkelso/natural-earth-vector/blob/v5.1.2/geojson/ne_10m_land.geojson)

| 西向扇区半径 | 母足迹内名义水域 | 第 21 组名义水域交集 | LoVe 第 12 组交集 |
|---|---:|---:|---:|
| 5 km | 16.248 km² | 16.248 km² | 0 km² |
| 8 km | 28.578 km² | 28.578 km² | 0 km² |
| 12 km | 68.889 km² | 68.889 km² | 0 km² |

12 公里诊断扇区还与南侧重叠突发 `066_140282_IW3` 相交 **2.808 km²**，这个范围与第 21 组存在重复，未作面积相加。 [南侧突发](https://cmr.earthdata.nasa.gov/search/concepts/G3053869134-ASF.umm_json)

## 原始回波实读

匿名读取 RFInject VH 第 21 组包头、配置及压缩回波共 **754,497 B**。首包 **05:29:19.672310 UTC**，与 ASF 目录起时仅差 **4 μs**。按原包线性调频参数距离匹配，再作 16 条慢时间 Hann 加窗和傅里叶变换，得到 **16 × 512** 的有界原生 RD，8,192 格全有限且非零。直接距离内积核对相对误差 **2.08 × 10⁻¹⁶**。抽读的中心距离窗与图示近岸水道的精确逐格关系未建立。当前检得真实照片和新 RD 控制窗，独立同期船舶标注为 0，评分水域仍未建立。 [公共原生数据](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vh-20190610t052901-20190610t052933-027613-031dc6.zarr/burst_21)

`python -B probe.py receipt.json` 可重读小额公开输入。`python -B verify.py` 可离线核查时间、几何和原生 RD 收据。照片和复数回波均在内存使用。 [复现代码](probe.py) · [聚合实读回执](receipt.json) · [离线核查](verify.py)
