# RFInject 与 SARFish/xView3 的同次采集覆盖

**145 个公开 RFInject 基础回波条目中，没有一个与 SARFish 全部 553 个训练景或 50 个验证景来自同一次 Sentinel‑1 采集。** 对官方表中的 GRD 和 SLC 两种产品分别比对，结果一致。5 个回波条目与 11 个训练景同日，其中 4 个条目与 7 个训练景同日同星。加入相对轨道后，同日匹配已降为零。早先的审计集中在特定留出模型和 OpenSAR 划分，本次覆盖完整的 SARFish 训练、验证和公开榜单目录。[作者的产品对应表](https://github.com/DIUx-xView/SARFish/blob/bfef9694946d192ce7f66c5c5f97d5be364de02c/reference/labels/xView3_SLC_GRD_correspondences.csv) · [ESA Φ-lab 基础回波目录](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0) · [此前的划分核查](../teacher_split_audit/RESULT_ZH.md)

下表以一个回波条目与一个参考场景为一对。各列独立计数。相对轨道号每 175 轨重复，比较相同相对轨道时可以相隔多年。严格条件要求同一颗卫星、同一绝对轨道、同一采集批号，且产品名记录的 UTC 时段有正长度交集，另核对模式及极化。仅有标签的 603 个场景就产生 87,435 个需检查的目录组合。[Sentinel‑1 产品名和轨道字段](https://sentiwiki.copernicus.eu/web/s1-products) · [分阶段的数组、产品和配对计数](counts.json)

| 公开目录 | 场景数 | 同日 | 同日同星 | 同星同相对轨道，任意日期 | 同日同星同相对轨道 | 同星同绝对轨道 | 同星同绝对轨道、同批号且时段相交 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SARFish 训练 | 553 | 11 | 7 | 225 | 0 | 0 | 0 |
| SARFish 验证 | 50 | 0 | 0 | 49 | 0 | 0 | 0 |
| SARFish 公开榜单 | 150 | 4 | 2 | 99 | 0 | 0 | 0 |

145 个条目对应 145 组独立的卫星、起止时刻、绝对轨道和采集批号，其中 S1A、S1B、S1C 各有 104、29、12 个。9 个条目来自 2020 年；此次参考目录中的所有场景均来自该年。作为正控制，2024 年丹麦先前已读取的聚焦 VH 产品与 RFInject 中恰好 1 个基线按严格条件匹配，名义重叠 25 秒。这项验证检验的是跨产品识别采集的规则。[同期聚焦产品核验](../denmark_focused_control/RESULT_ZH.md)

**目录覆盖的边界。** SARFish 原文表 3 及作者发布的归档均为 553 个训练产品对、50 个验证产品对。xView3 原挑战公布 554 个训练景和 50 个验证景；按参赛团队发布的 604 个匿名场景 ID 交叉核对，恰有 1 个训练 ID 在 SARFish 对应表中缺少原卫星产品名，本次无法判其同次采集关系。150 个公开榜单产品名已比对，SARFish 发布说明中该分区没有公开真值。原挑战另有 237 个最终保留景，本次对其产品身份和标注均未核查。[SARFish 分区和标注发布条件，表 3](https://openaccess.thecvf.com/content/WACV2024W/CDL/papers/Luckett_The_SARFish_Dataset_and_Challenge_WACVW_2024_paper.pdf) · [xView3 原挑战分区](https://proceedings.neurips.cc/paper_files/paper/2022/file/f4d4a021f9051a6c18183b059117e8b5-Paper-Datasets_and_Benchmarks.pdf) · [独立团队的原比赛场景 ID 表](https://github.com/BloodAxe/xView3-The-First-Place-Solution/blob/9a9600e7dfbaa24ff5a72c81061fbbbfed865847/xview3/scene_sizes.csv)

复核使用作者固定版本的 GRD/SLC 归档文件目录，与对应表逐产品一致。训练和验证标签 CSV 只提取产品标识列，核对是否有相应产品行；验证 SLC 使用上游 OpenSAR 保存的公共副本，其余文件使用公开固定版本的副本。未筛选或读取单船坐标、身份、类别或预测。即便将来取得同批号、同时段数据，还需核实海面足迹及完整照射范围、实际可用极化、参考时间、已标与未标覆盖、明确非船和可搜索海域面积，才能评价检出率与每单位面积虚警。xView3 训练参考更多依赖自动匹配，不能据没有标签断定一处海面没有船。[SARFish 作者实物目录](https://huggingface.co/datasets/ConnorLuckettDSTG/SARFish/tree/aa7bb6c451baa2da5d282e224d9ee4f5e95631f5) · [上游普通验证标签](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/DVD_dataset_generation/SLCvalidation.csv) · [公开标签副本](https://github.com/John-J-Tanner/Extract-SARFish-Data/tree/9a06750051ab61ff0f8f86cf4317788295c8a909/Labels) · [xView3 标注说明](https://iuu.xview.us/xview3_dataset_whitepaper.pdf)
