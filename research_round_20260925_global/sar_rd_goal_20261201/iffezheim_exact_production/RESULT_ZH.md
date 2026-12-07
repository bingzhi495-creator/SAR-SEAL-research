# Iffezheim 两个原生母景的生产时延核查

两份官方 `manifest.safe` 均已匿名实读。`40DA` 的实际生产 GRD 是 `3D7D`，`79BF` 是 `EF86`，其生产中间 SLC 分别为 `A35D` 和 `76FD`。已有的 `7602` 来自前一个 `3E49` Level‑0。覆盖闸区的 ASF 档案突发 `030359` 由前一张聚焦 SLC `3724` 提供，因此没有把该突发输出当作 `79BF` 的生产注记。 [3D7D 清单](https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2023/11/9/IW/DV/S1A_IW_GRDH_1SDV_20231109T054321_20231109T054346_051136_062ACA_3D7D/manifest.safe) · [EF86 清单](https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2024/6/3/IW/DV/S1A_IW_GRDH_1SDV_20240603T171634_20240603T171659_054162_06962D_EF86/manifest.safe) · [ASF 030359](https://cmr.earthdata.nasa.gov/search/concepts/G3059784166-ASF.umm_json)

| 严格配对 | VV 名义参考副本时延 | AUX_INS 电子方位转向率 | 距离原点改正 |
| --- | ---: | ---: | ---: |
| `40DA→3D7D`，IW1 | 0.4366464 µs | 1.590368784°/s | +95.52275 m |
| `79BF→EF86`，IW2 | 0.4366604 µs | 0.979863325°/s | +95.52065 m |

距离原点按 `c/2 × (抑制时延 − 副本时延 − SWST 偏置)` 改正。共用的正式仪器压缩包实读 222,773 B，包含 1.06567992548971 µs 抑制时延及 −0.0082256909 µs VV 收窗偏置。两份生产 CAL 分别实读 625,768 和 626,089 B，均与 MPC 发布的 MD5 一致。沿原先估计的采样间隔，这一改正使固定物点的名义列号分别减少约 41.00 和 34.79 列。 [官方仪器](https://sar-mpc.eu/download/2828035c-792f-4ded-be74-a4caecb63169/) · [原斜距估计](../iffezheim_lock_geolocation/geometry.json) · [生产回执](receipt.json)

`3D7D` VV 注记的 Downlink GM2000 姿态时段纳入原 `40DA` 的组 7，仍需对姿态和方位波束做实测映射。`EF86` VV 的发表姿态最早为 17:16:34.750003 UTC，比 `79BF` 组 0 已读的 17:16:30.52 UTC 晚约 4.23 秒。该配对确立了同母生产的距离时延，早窗的有效波束没有由这份注记确认。本次未读新回波，新增可评分面积为 0。
