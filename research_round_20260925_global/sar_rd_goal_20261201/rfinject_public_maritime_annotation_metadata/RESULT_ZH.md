# 公开船舶标注与 RFInject 母景的时空核查

本轮核查了 **145 个已核定 Sentinel‑1 IW 原始母景**。WaterScenes 有可实读的 GPS 和采集时钟，SeaDronesSee 的公开镜像有目标框，Seatizen Atlas 有公开无人机航次。当前三条路线均未增加可用于原生距离–多普勒船舶检测的同期真值或评分面积。 [匿名回执](receipt.json)

## WaterScenes 有 53,777 个可定位帧，无同期母景

从公共镜像实读 **18,480,439 字节** GPS 档案和 **2,308,461 字节**帧索引。帧索引有 54,120 条，档案中读到的 53,777 个逐帧 GPS 文件均能关联帧索引、解析地理坐标和 Unix 秒。另有 343 条帧索引没有 GPS 成员。Unix 秒按 UTC 转换，覆盖 2022-09-22 至 2022-12-03 的 13 个不同观测日。原论文的传感器对时用于组内同步，本轮用 ±8 小时对时区解释做外部敏感性核查。 [作者论文](https://doi.org/10.1109/tits.2024.3415772) · [作者数据规范](https://github.com/WaterScenes/WaterScenes) · [所读 GPS 镜像](https://huggingface.co/datasets/oges/waterscenes/tree/main)

共检查 **7,797,665 对**帧与母景。**0 对**进入母景多边形或距其 5 km 内，区域内最近母景边界约 **169.491 km**。仅按原 Unix 时间比较，最近仍相差 **71,839.676 秒**。将时钟统一前移或后移八小时，最近分别仍相差 **57,655.286** 和 **43,039.676 秒**。三种时钟均无 ±180 秒内的母景，5 km 是对局部相机视野的宽松空间排查界限。所用地理点为拍摄平台的位置，未用于推断逐船绝对位置或相机全海面足迹。 [逐规则汇总](receipt.json)

## SeaDronesSee 的公开验证标注有船框，缺逐帧 UTC 和 GPS

实读完整的公开检测 v2 验证镜像元数据 **1,547 行、692,414 字节**。存在图像名、无人机、帧号、部分飞行参数和目标框字段，0 行具有绝对时间或 GPS 字段。作者仓库的跟踪格式示例另提供一个真实采集点及两列相机时钟。两列均无时区标记，读数相差 **7,199.824 秒**。分别按 UTC 解释时和 145 个母景的最小时间差都超过 17 日，位置未落入任何母景。MaCVi 下载网页实读能跳转到公共分享站点，本次匿名网络未取得该站点的文件响应。完整原始检测／跟踪档配对保留为未知。 [原项目及示例](https://github.com/Ben93kie/SeaDronesSee) · [MaCVi 分发说明](https://www.macvi.org/dataset) · [本轮所读镜像](https://huggingface.co/datasets/dronefreak/SeaDronesSee)

## Seatizen Atlas 的 8 个同日航次没有空间重叠

从 Zenodo 实读 359 个航次索引，识别 33 个无人机航次，均在塞舌尔。8 个航次与两片 RFInject 母景同日，逐航次实读 8 个元数据归档并校验发布方 MD5，合计 **88,654,486 字节**。其中 **1,865** 帧都有拍摄位置与相机原始时钟，无一帧在同日母景 5° 的宽松空间排查范围内。相机时钟未含 UTC 偏移，此处依据空间分离排除，不推断不足的绝对拍摄时钟。档案原目标是海岸生态与栖息地记录，尚无经证实的可见船舶完整标签。 [Zenodo 固定版本](https://zenodo.org/records/15196438) · [作者论文及 GPS 方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC11733269/) · [逐航次公开读取](receipt.json)

本轮资料均仅在内存解析，保留聚合、请求范围与摘要。没有保存帧、GNSS 行、数据集目标框或卫星回波。运行 `python -B study.py ORDINARY_RFINJECT_CATALOG_CACHE NEW_RECEIPT_JSON` 可重新读取相同的公开元数据；离线核验使用 `python -B verify.py`。
