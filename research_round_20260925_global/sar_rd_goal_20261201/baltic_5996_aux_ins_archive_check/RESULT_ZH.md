# 波罗的海 5996 的生产仪器参数版本核验

两份同轨公开 GRD 的完整清单均绑定 **S1A_AUX_INS_V20231201T000000_G20250116T092837**。按产品名、发布日期和 Copernicus 精确前缀查询均返回 0 条公开记录。在 MPC 实际取得两个 2025 年 10 月公开重发版，其中一个与生产件采用同一生效起点，另一个是旧波束实验所用的 2025 年 6 月生效版。[6B29 清单](https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2025/7/24/IW/DV/S1A_IW_GRDH_1SDV_20250724T045959_20250724T050024_060221_077BCD_6B29/manifest.safe) · [2A91 清单](https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2025/7/24/IW/DV/S1A_IW_GRDH_1SDV_20250724T050024_20250724T050049_060221_077BCD_2A91/manifest.safe) · [MPC 查询说明](https://sar-mpc.eu/doc/api/)

| 两个可读重发版的对照 | 实测 |
| --- | --- |
| 完整匿名下载 | 615,071 B 与 614,995 B，均返回完整范围并符合 MPC 的公布 MD5 |
| IW3 标称方位扫速 | 均为 **1.397440818°／s** |
| 所有 23 个子波束节点与 4 项公共收发参数 | 逐字段相同，IW3 比较 35 个字段 |
| 完整仪器 XML | 同样的 13,704 条路径，60 条值不同 |

同一标称扫速下，原两种方位时钟在三档轴偏下的共同有效海面仍是 0。原基于包头地址的 **3,153.75 km²** 实扫依然属于条件范围。公开重发版的比较将问题收窄到生产记录和真实绝对指向，当前仍缺这两类证据及整域船舶参考。本轮实际分析未使用雷达回波、候选报警或船位，新增正式工程面积 0 km²。[旧实扫与条件](../baltic_5996_two_group_blind/RESULT_ZH.md) · [早生效重发档](https://sar-mpc.eu/download/0e6e8951-ef55-4450-ab6f-22ebd5dd9b32/) · [晚生效重发档](https://sar-mpc.eu/download/8f7fe447-d66d-4095-88a7-7185083258d2/)

两次匿名取数和 XML 比较得到逐字节相同的汇总。两项测试核验清单角色解析及重复 XML 字段比较。执行 `python -B -m unittest test_probe`，再运行 `python -B probe.py`，加 `--verify` 做独立复读。 [方案](PROTOCOL_ZH.md) · [聚合记录](result.json) · [复验](verification.json) · [实现](probe.py)
