# 美国墨西哥湾公开伴随资料准入

从公开、固定版本的 SAR Ship Gulf 读取聚焦 GRD 产品目录，避免 12.9 GB 影像数据。在母景名字排序的五等距索引按时钟、轨道、datatake 定位真实同次 ASF 双极化 Level‑0 记录。只做 256 B 匿名 Range，核对状态、目标域与文件魔数。对五景相同 NOAA 当日 GeoParquet 各试读 16 B 文件前缀，检查官方独立船位入口是否可达。另对全发布目录做 RFInject 公开原始回波库的同母产品匹配。输入不依赖已训练报警或晚日标签。本轮不使用三景正式留出数据。只做原始回波与官方船位入口准入，不把目录、船类型或匿名下载失败当作真值或搜面积。

[SAR Ship Gulf 数据发布](https://zenodo.org/records/21000650) · [公开逐景目录](https://huggingface.co/datasets/mshaya/sar-ship-gulf/tree/820ae84a00677d535c4db315adffb129b0d4a835/chips) · [NOAA 2024 资料](https://www.fisheries.noaa.gov/inport/item/73064) · [RFInject](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)
