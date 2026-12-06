# 丹麦大贝尔特海峡的同次双岸相机与卫星原始档案

在此前按区域突发筛出的三张图之外，对 2025 年 11 月 22 日大贝尔特两台岸相机的公开归档做全目录复核。与 01CF 的整片名义采集时段 **16:53:11.409264–16:53:43.808616 UTC** 相交的文件名时刻共有 **七帧**。七个标签均实读并校验，其中六帧带框，一帧空表。另实测 VV、VH 两极化各三个 DAT 的匿名请求均返回 401。新增正式评分海域 **0 km²**。 [DTU 数据包](https://doi.org/10.5281/zenodo.21218315) · [光学标注论文](https://doi.org/10.1109/IGARSS60577.2026.11730961) · [Copernicus 原始产品目录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(ececc5b1-24e1-49ba-afbe-2acdf0c43ed7))

同日固定场址框的目录给出两次 IW RAW 过境。早晨 05:40 的 500D 不在相机公开时间覆盖内。对 DTU v4 的 716.8 MB 相机 ZIP，实际按字节读取完整中心目录，共 17,491 项，其中 8,742 张 JPG 各有一个同名标签。CRC 核验的配对元数据为 1,762 行。窗口内的七个标签成员也经 CRC 核验。只读取标签和索引，未取得或判读相机像元。 [逐项回执](receipt.json)

| 站点 | 严格采集窗影像／标签 | 放宽 ±180 秒影像／标签 | 严格窗 AIS 配对元数据行／站内不同标识计数 |
| --- | ---: | ---: | ---: |
| 斯普罗岛 | 4／4 | 40／40 | 4／2 |
| 大贝尔特桥东塔 | 3／3 | 39／39 | 3／1 |

七行配对元数据的 AIS 位置均在母片名义足迹内，归并后共两个不同 AIS 标识。文件名时间及 AIS 关联延续作者数据口径。此前已实读的三个区域突发候选，画面时钟与文件名有 20–53 秒偏差（在假定显示 UTC+2 的条件下），各帧真实曝光时刻仍待核。作者元数据的 `view_footprint` 是视向文字。用于估计海面积的地理覆盖多边形、局地波束实际照射、夜间目标漏标和无 AIS 船可见性仍待核。框和 AIS 条目是逐帧观测，无法由此推断整个母景的船舶总数。 [先前区域突发与原帧时钟](../great_belt_camera_frame_validation/RESULT_ZH.md)

01CF 名义范围与固定海峡框相交，VV、VH 的测量、注记、索引六个 DAT 均可列出。六次匿名单字节请求及官方 CDSE ZIP 均返回 401。ASF CMR 精确确认 RAW 与元数据两条记录，真正的 RAW ZIP 匿名范围请求由 NASA Earthdata 登录端点返回 401。公开 RFInject 的两个精确双极化目录均返回空。这一复读补齐两极化对称的 DAT 级状态。该母景未进入原生 RD 固定工作点评分。 [既有单极化交付核验](../great_belt_raw_delivery_crosscheck/RESULT_ZH.md) [ASF 档案](https://search.asf.alaska.edu/) · [原始公开波形库](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

执行 `python -B study.py NEW_RECEIPT_JSON` 可独立复读官方目录、ZIP 中心目录、元数据和指定标签。程序需要 requests 和 Shapely，输出仅保留公开时间、来源、状态和汇总数字。 [复算程序](study.py)
