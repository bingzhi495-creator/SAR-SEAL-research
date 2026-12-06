# SARFish 全分区与 OSSDD 原生 RD 准入核查

从 SARFish 作者固定发布版本实际读取 1,053,482 字节的完整产品对照表。逐条与已实测匿名可读的 145 个 RFInject 母产品连接，要求平台、绝对轨道、datatake 相同，再检验实际时段相交。训练、验证和公开榜单三分区的 GRD 及 SLC 都没有同次母景，且没有满足前三个身份字段的候选。公开榜单的 150 条结论与此前单独核验一致，本次真正新增了训练 553 条及验证 50 条的完整核对。 [固定对照表](https://github.com/DIUx-xView/SARFish/blob/bfef9694946d192ce7f66c5c5f97d5be364de02c/reference/labels/xView3_SLC_GRD_correspondences.csv) · [此前只查公开榜单](../sarfish_holdout_honduras_reference/RESULT_ZH.md)

| SARFish 作者分区 | 实查场景对 | 同次匿名 L0 母景，GRD／SLC |
| --- | ---: | ---: |
| 训练 | 553 | 0／0 |
| 验证 | 50 | 0／0 |
| 公开榜单 | 150 | 0／0 |
| 总数 | 753 | 0／0 |

xView3 论文说明训练标签为自动生成，其余三个挑战分区使用人工判读与自动信息结合。作者报告 437 幅受专业人工审阅，正式留出的 237 幅未公开。比赛早期白皮书说明公开榜单影像与隐藏评分标签的区别。原标签下载页此时实际返回 HTTP 404。本次零匹配限定在能由 SARFish 作者表识别的 753 项以及现行 145 个普通匿名原始母景。 [xView3 论文](https://arxiv.org/html/2206.00897) · [比赛白皮书](https://iuu.xview.us/xview3_dataset_whitepaper.pdf)

新发布的 OSSDD ZIP 大约 14.41 GB，只以 HTTP 206 实读 ZIP64 尾部、目录、唯一元数据 CSV，共 **7,312,077 字节**。75,807 个成员名没有 Sentinel‑1 完整产品 ID 或精确 UTC 字符串。元数据共 15,161 行、39 种不透明编号前缀，没有源产品或 UTC 字段。该表记录文件名、分区、地面比例和图块描述，无法凭公开 CSV 直接确认同次 RFInject 原始产品。论文描述先由阈值提取连通成分，人工检查并剔除一部分混杂或模糊目标，发布范围为裁片。这些裁片可用于聚焦检测对照，不能作为整景完整船舶分母。 [OSSDD 作者说明](https://arxiv.org/html/2608.01963v1) · [公开档案](https://huggingface.co/datasets/sylviaHoch/OpenSARShip-Ship-Detection-Dataset)

现有公开整景专家框中，已核准配准的 LS‑SSDD 直布罗陀第 15 景仍是较明确的同链候选。作者箱数 248，其中 234 个框中心及四角位于已知同次 RAW 目录足迹。匿名 RAW 仍受认证门槛限制，目录足迹只是名义覆盖。当前未新增正式评分船舶、实测评分水面或工程指标。 [已有直布罗陀配准实测](../ls_ssdd_gibraltar_registration/RESULT_ZH.md) · [官方 RAW 匿名限制](../ls_ssdd_whole_scene_l0_admission/RESULT_ZH.md)

[固定方案](PROTOCOL_ZH.md) · [本轮匿名实读回执](admission.json) · [复算入口](probe.py)
