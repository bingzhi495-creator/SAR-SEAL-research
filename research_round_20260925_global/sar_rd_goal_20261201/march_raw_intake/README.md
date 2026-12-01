# 2020 年 3 月 21 日的 Level-0 父产品

这景的两份聚焦产品都在自己的处理清单中明确指出同一个 Level-0 原始父产品，末四位为 **F35D**。本次核验的官方匿名入口均未返回该父产品的测量字节。因此，原始数据的身份已经确认；这一天仍只具备聚焦域的公开开发条件。

## 两份处理清单给出了相同的父产品

从 SARFish 作者提供的 3.46 GB SLC 档案中按字节范围读取 ZIP 中央目录和 `manifest.safe`，解压并校验该成员的 CRC，实际读到 36,513 字节清单。再从公开 GRD 产品独立读取其 21,723 字节清单。两份清单的处理资源 `role="Level-0 Product"` 都记录了完整名称 `S1A_IW_RAW__0SDV_20200321T174427_20200321T174500_031777_03AA65_F35D.SAFE`，没有同时列出相邻两包。它们为同一 Sentinel-1A 观测，绝对轨道 031777、数据条带 03AA65、IW 双极化。[SLC 官方档案目录](https://huggingface.co/datasets/ConnorLuckettDSTG/SARFish/tree/aa7bb6c451baa2da5d282e224d9ee4f5e95631f5/SLC/validation) · [GRD 的原始处理清单](https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com/GRD/2020/3/21/IW/DV/S1A_IW_GRDH_1SDV_20200321T174431_20200321T174456_031777_03AA65_8AB1/manifest.safe)

## 时空交集与实际可读性

以 SLC 的起止时刻 17:44:30.796–17:44:57.728 UTC 查 Copernicus 和 NASA ASF。两个机构给出同样的三个相交 RAW 产品，三个原始目录多边形逐一相符。面积以同一等积坐标系重算，分母为整幅 SLC 目录足迹 46,307.54 km²。目录边界和脉冲实际照射范围含义不同。

| RAW 后缀 | 档案时段 UTC | 与 SLC 时间重合（秒） | SLC 名义面积交集 | 聚焦产品指认的父源 |
| --- | --- | ---: | ---: | --- |
| DCA2 | 17:44:02.770–17:44:35.169 | 4.373 | 0.56% | — |
| **F35D** | **17:44:27.769–17:45:00.169** | **26.932** | **84.54%** | **SLC、GRD** |
| F4FB | 17:44:52.770–17:45:25.170 | 4.958 | 32.80% | — |

三个 RAW 目录足迹并集覆盖 SLC 名义面积的 92.06%。这说明仅凭“同轨且相交”会把相邻切片也列为候选。实际处理输入以产品清单为据。当前缺少可读脉冲与原生距离窗，不能给出有实测支持的海面面积或船舶参考数。[F35D 的 Copernicus 目录记录](https://catalogue.dataspace.copernicus.eu/odata/v1/Products(2c9fde7f-b883-5b04-a466-e69dee886a8a)) · [同一产品的 NASA CMR 记录](https://cmr.earthdata.nasa.gov/search/granules/G1710035079-ASF.json)

三个 RAW 在 Copernicus 均标为在线，且公开 ZIP 节点均能列出长度；F35D 节点标为 1,596,165,069 字节。对各产品的四个正式数据入口分别请求头 16 字节，共 12 次。Copernicus 产品及 ZIP 节点均返回 HTTP 401。ASF 下载端转往 NASA Earthdata 的登录服务，核验在跳转处结束。NASA 目录所列云端对象对匿名请求返回 HTTP 403。已核验的 RAW 产品字节合计为 0，尚不能检验测量文件、脉冲、距离向采样或生成同次实测 RD。[Copernicus 下载条件](https://documentation.dataspace.copernicus.eu/APIs/OData.html#product-download) · [三个产品的状态及匿名请求记录](results.json)

此前的公开目录盘点列过这次采集，但其逐产品读取只覆盖 2 月 21 日和 26 日。本次补齐 3 月 21 日的处理清单、两机构的空间和时间交集及实际访问核验。所有读取只涉及 2020 年 3 月 21 日公开产品和目录资料。[前次 RAW 核验](../acquisition_extension/README_ZH.md) · [该景可用聚焦标签](../reference_provenance_audit/README.md)

```text
python check.py --cache CACHE --output OUTPUT
```
