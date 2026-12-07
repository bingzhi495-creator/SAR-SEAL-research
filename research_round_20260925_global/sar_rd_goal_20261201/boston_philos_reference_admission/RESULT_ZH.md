# 波士顿 MIT 独立船舶观测与 Sentinel‑1 RAW 的共时核对

MIT Sea Grant 公开了 Charles River 与波士顿港的船载雷达、相机和激光雷达联合实测。作者档案页中的 **5 段实验另配两艘帆船的独立 GPS**，均为 **2021-10-29**，原始数据在配套 ROSBag 中。两套官方卫星目录当日均未返回与波士顿港和研究河段保守范围相交的 Sentinel‑1 IW RAW，因此该组没有共时卫星候选。本次实读档案说明，未读取 GPS 文件。 [MIT 作者数据入口](https://seagrant.mit.edu/auvlab-datasets-marine-perception-2-3/) · [独立目标定位设计](https://marine-robotics.mit.edu/pavlab/pmwiki/pmwiki.php?n=Proj.Prodromos)

作者入口实读到 37 个有明确日期的场景，分布在 12 个日期。其中 20 段说明直接给出 POSIX 首末秒，程序将其转换为 UTC，共查询 ASF 与 CDSE 的 24 个时空目录响应。两边科学产品集合完全相同，4 个观测日期共返回 9 个同区 RAW。9 段有明确 UTC 的场景同时具备同日候选，**0 段在 RAW 采集时窗内**。最接近的是 2020-09-24 场次，MIT 场景在 15:39:01–15:40:01 UTC，早上的 `DA05` RAW 停止于 10:49:03.649 UTC，间隔 **17,397.351 秒**。17 段只具日期及相对时长或场景说明，未把网页发布日期、文件名和角色描述当作真实帧时钟。 [NASA ASF RAW 目录](https://cmr.earthdata.nasa.gov/search/) · [Copernicus 产品目录](https://documentation.dataspace.copernicus.eu/APIs/OData.html) · [逐日回执](receipt.json)

本项目此前确认可匿名访问的 145 个 RFInject IW 母景中，0 个名义足迹与上述查询范围相交。宽矩形只用于保守的空间排除。它覆盖从 Charles River 实验段到外港的研究区域，并非相机或雷达的可见水域。即使找到共时航过，目标 GPS 只核定装有设备的参考船，整域评分仍需独立审阅该时刻全部可见水面、明确盲区并清点无 AIS 的船。 [ESA RFInject 档案入口](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [MIT 传感器与场景覆盖说明](https://seagrant.mit.edu/auvlab-datasets-marine-perception-1/)

25 个匿名公开元数据响应合计 392,230 字节。本次实读 Sentinel‑1 测量包与 ROSBag 科学包均为 0 字节，正式评分船舶与海域新增均为 0。可运行 `python -B probe.py <已核公开目录缓存> <新回执路径>` 复算，依赖 Python、requests、Beautiful Soup 和 Shapely。 [复算程序](probe.py)
