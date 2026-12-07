# 直布罗陀第 15 景的原始回波访问复核

LS-SSDD 第 15 景的同次 Sentinel‑1A IW Level‑0 产品 **8D3A**，在 CREODIAS 当前 OData 和 EODC 当前 STAC 中均可匿名查到。按各自目录返回的准确资产地址请求 VV 和 VH 前 256 字节，两端四次均返回 HTTP 401，获得 **0 字节原始回波**。本次新增有效评分面积 **0 km²**。

## 公开目录和资产实读

| 查询 | 实际响应 | 结果 |
| --- | --- | --- |
| CREODIAS 精确 8D3A，含 Locations | HTTP 200，1,600 B | 一条原始产品。已声明 1,666,998,569 B，列出 Extracted 入口 |
| CREODIAS 同轨同次 9027 GRD | HTTP 200，1,294 B | 一条聚焦像产品。与 8D3A 同为轨道 033046、datatake 03D3F4 |
| CDSE 精确 8D3A 对照 | HTTP 200，1,275 B | 产品 UUID、名称、目录路径、大小、Online 属性均与 CREODIAS 一致 |
| CREODIAS SAFE 两层目录 | HTTP 200，400 + 3,921 B | 9 个直接子项。实际 VV、VH 文件声明 814,063,504 B、850,151,764 B |
| EODC 当前 S1_RAW 及历史 8D3A 条目 | HTTP 200，3,677 + 6,802 B | 历史条目确实存在。列出 9 个资产，包含 VV、VH 和 manifest |
| CREODIAS VV、VH、Extracted | 每项 HTTP 401，96 B | 单文件直接由目录指向 zipper.creodias.eu。整产品入口也重定向至该主机。均为鉴权错误正文 |
| EODC VV、VH、manifest | 每项 HTTP 401，53 B | 目录指向 data.eodc.eu 下的 cop_dataspace_s3。三个响应都没有有效 Content-Range |

限读脚本共消费 **18,969 B 目录响应**和 **447 B 鉴权错误正文**，保存的聚合没有科学数组。CREODIAS 当前下载说明要求普通身份认证。EODC 当前说明的欧洲七天是即时保留窗口，旧条目可以继续发现，本次确实在其历史目录看到了 2020 年 6 月的产品。其后续资产服务实际返回 401。两套现代目录都没有给本次匿名读取增加波形证据。普通有权账户通过官方渠道取得文件的能力待另行核查。 [CREODIAS OData 说明](https://creodias.docs.cloudferro.com/en/latest/eodata/EOData-Catalogue-API-Manual-on-Creodias.html) · [CREODIAS 下载说明](https://creodias.docs.cloudferro.com/en/latest/eodata/Using-curl-and-wget-to-download-EODATA-products-from-Creodias.html) · [EODC 访问说明](https://stage.docs.eodc.eu/how-to/sentinel-data-access.html) · [EODC 8D3A 原始条目](https://catalogue.services.eodc.eu/collections/S1_RAW/items/S1A_IW_RAW__0SDV_20200616T181808_20200616T181841_033046_03D3F4_8D3A.SAFE)

## 作者标注能支持的范围

既有配准实读了作者第 15 景，共 248 个船框。234 个船框的中心与四角都落在共同目录几何内，其中 218 个框中心落在 GSHHG 海侧。该批框由同次聚焦 SAR 解读，可用于本景后续原生 RD 的参考构建。还缺实际原生脉冲、波束及有效距离支持，也缺覆盖相同有效海面的同期独立查全记录。目录投影所得 26,567.76 km² 仅描述名义共同海面，不能作为虚警密度分母。岸线夹逼中的 6 个分歧点在 WorldCover 中为 4 个水体、2 个建成区，因此也不宜据 GSHHG 自行删改作者船框。 [作者图与配准](../ls_ssdd_gibraltar_registration/RESULT_ZH.md) · [名义海面和外部覆盖](../ls_ssdd_gibraltar_coast_reference/RESULT_ZH.md) · [既有机构路径](../ls_ssdd_gibraltar_institutional_routes/RESULT_ZH.md)

本目录仅复核 Gibraltar 8D3A。S1CD_Uncompressed 2025 年后的 SM/EW 校准资料已另有核验，其 65 景中 IW 为 0，并未给本景提供回波。运行 `python -B probe.py` 可复查这次公开目录、重定向和有界请求。 [S1CD 既有独立记录](../s1cd_uncompressed_seattle_admission/RESULT_ZH.md)
