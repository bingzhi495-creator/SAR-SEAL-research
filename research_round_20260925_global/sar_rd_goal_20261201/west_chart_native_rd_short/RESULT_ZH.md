# 固定海图位置的 32 脉冲覆盖与原始档案核验

8 月 24 日的完整 32 脉冲 × 17 斜距列 VH 窗覆盖海图搜索圆 **29/29** 格、背景环 **298/308** 格（96.75%），原 64 脉冲相应覆盖为 **0/29**、**94/308**。八个固定对照中有四个达到同一标准，少于预先要求的五个。第五个对照的搜索圆全覆盖，但背景环只有 **247/308** 格（80.19%）。因此本轮记录覆盖改善，32 脉冲回波对比仍留空。9 月 10 日同一搜索圆的完整孔径上限仍为 10 脉冲。 [固定协议](PROTOCOL_ZH.md) · [32 脉冲回执](rd32_receipt.json) · [64 脉冲回执](../west_chart_native_rd_tiepoint/native_receipt.json) · [两期孔径上限](../west_chart_native_rd_tiepoint/pulse_ceiling.json)

NASA/ASF 和 Copernicus 都能匿名查询到与两次 SLC 采集同轨道及数据段的四份 Level‑0 产品。时间最接近的产品如下。两方名义边界均涵盖 9 月位置，均未涵盖 8 月位置，8 月海图中心距目录边界约 5 km。8 月旧裁片已记录到短窗，目录边界与实际脉冲涵盖的差异仍需逐包核验。 [NASA 原始产品目录](https://cmr.earthdata.nasa.gov/search/concepts/C1214470561-ASF.html) · [Copernicus 数据说明](https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-1)

| 日期 | 时间最接近的 Level‑0 产品 | UTC 范围 | Copernicus 记录大小 |
|---|---|---|---:|
| 2020-08-24 | …034044_03F3B6_F3F2 | 05:21:55–05:22:27 | 1,676,730,292 B |
| 2020-09-10 | …034292_03FC65_EEF5 | 05:30:05–05:30:37 | 1,619,124,936 B |

两期均实际尝试匿名请求原产品前八字节。ASF 转至 Earthdata 登录后返回 HTTP 401，Copernicus 产品下载端点返回 401，ASF S3 返回 403。ESA RFInject 的完整一级目录共 148 个对象，另核对版本原始索引 145 条，两次目标轨道及数据段均无匹配。此轮收到零个波形字节。现有证据足以定位正式档案与其访问条件，实际原始脉冲覆盖尚待取得同次采集数据后验证。 [访问回执](raw_access_receipt.json) · [ASF 访问政策](https://asf.alaska.edu/services/) · [RFInject 官方公开桶](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)
