# 岸机历史影像与原生 IW 回波接入复核

本轮使用新的独立参照源。波兰民用旅游海岸 Jarosławiec 的公开岸机地理参考点进入 **44A7 母景**及同轨 **IW2 第 18 组**的名义足迹。公开档案未提供这次过境的同步影像。据此准入完整正例窗口 **0**、核实净空窗口 **0**。该过境已用于项目其他分析，本次新增的是独立岸机来源与精确时空核对。另核查一套具备 UTC 时间的岸机研究数据，7 个不同站点与 145 景既有匿名 Level‑0 候选母景在 5 km 条件下无交集。[回执](admission.json) · [接入程序](probe.py) · [离线核验](verify.py)

## 波兰 Jarosławiec 岸机

- [WorldCam 页面](https://www.worldcam.pl/kamery/polska/jaroslawiec/8783-plaza)给出岸机 DMS 参考点。该点进入 44A7 母景及 ASF 名义突发 `G3275917452-ASF`。检索时间为 2024-10-26 05:08:25–05:09:25 UTC，地理范围覆盖岸机周围 5 km，查得 3 条目录记录。在官方链接校验绝对轨道 056269 和采集标识 06E3F0，并筛选站点 5 km 内的几何后仅余 1 条，突发时间 **05:08:54.117–05:08:57.240 UTC**。[ASF 突发目录](https://cmr.earthdata.nasa.gov/search/concepts/G3275917452-ASF.html)
- 匿名读取对应 `burst_18/echo/zarr.json` 得到 HTTP 200，数组规格 **1548 × 24072 complex64**。复用同一个记录的公开首包核对，首脉冲 **05:08:54.117775 UTC**，与 ASF 目录起点相差 **0.775 ms**。站点及镜头海面视野与有效回波格的交集待验证。[公开波形结构](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vv-20241026t050838-20241026t050910-056269-06e3f0.zarr/burst_18/echo) · [首包核对](../denmark_october_iw2_refcheck/receipt.json)
- 核查市政岸机入口、直播运营方、相册及公开海岸播放器。对公开来源可发现的页面链接查询当日 Wayback CDX，11/11 条查询返回 HTTP 200，目标当日存档索引 **0**。时间最近的可取页面记录距离查询时间基准 **约 16.8 天**，只是网页抓取时间。首次成功读取 WorldCam 的已显示历史日期为 2026-11-22 至 2026-12-05，运营方开放相册没有显示目标日期。另一站点网页的日期表单用于住宿预订，播放器链接到直播。该范围内取得同步曝光 **0**，历史影像是否保存在其他档案仍未知。另有独立研究实际提取了该地的岸机截图，但其记录期为 2022-10-20 至 2023-07-31，距本次过境超过一年。[市政入口](https://postomino.pl/cms/708/kamery-online) · [相册](https://jaroslawiec-plaza.webcamera.pl/zdjecia-z-kamery) · [另一运营方](https://www.vision-environnement.com/en/webcam/poland/pomeranie-occidentale/737-jaroslawiec/) · [岸机历史研究](https://repository.pm.szczecin.pl/handle/123456789/2911?show=full)

## VWBT_9000 UTC 波浪岸机数据

数据说明列有六个站区、15 台相机及 7 个不同的公开坐标。9000 个 30 秒片段名称包含 UTC，论文给出的镜头到碎波区估计距离为 50–390 m。本轮使用每个坐标周围 **5 km** 的保守筛查，和已有 145 景官方母足迹做空间配对。通过 Figshare 的匿名 API 验证发布记录与 16 个条目，站点对为 **0/1015**。空间筛查已排除该批数据，不需要下载片段或逐一对时。其标签针对碎波类型。[原文及 Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC12575733/#Tab2) · [官方 Figshare 数据](https://figshare.com/articles/dataset/28814993)

## 下一次准入所需证据

Jarosławiec 只有找到可核实 UTC 的独立源帧、可地理配准的水域视野及已定义的最低可见船型后，才进入第 18 组的实测回波搜索空间核对。影像、波形样本和检测输出读取量均为 0。回执不新增船舶分母、已核实净空面积或检测指标。

复跑命令为 `python -B probe.py <continuation_public> <公开母景目录缓存> <新的输出 JSON>`，依赖 requests、Beautiful Soup、PyProj 和 Shapely。`python -B verify.py`离线核验已发布回执。当前页面捕获及响应摘要可能随时间变化。
