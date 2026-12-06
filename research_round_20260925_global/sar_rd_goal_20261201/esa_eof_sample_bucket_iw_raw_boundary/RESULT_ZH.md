# ESA EOF 公布样本服务的 Sentinel‑1 IW 原始回波可读性

ESA EOF 官方样本页面实读 **312,372 字节**。样本对象的 55 个去重链接中有 22 个 Sentinel‑1，0 个原始 Level‑0。对同一服务匿名执行 S3 `ListObjectsV2`，`eoproducts/S01` 返回 **143 个对象，未分页**，其中原始对象为 0。新版 `S01SIWRAW` 和旧版 `S1A_IW_RAW` 前缀各返回 0 个对象，也均未分页。这个结果限定于实测的 ESA EOF 样本服务及前缀。 [ESA 样本页](https://eof.esa.int/samples-of-eopf-products-and-adfs/) · [Level‑0 规范](https://l0.pages.eopf.copernicus.eu/l0/2.0.0-rc1/icd.html) · [HTTP 回执](receipt.json)

用样本页公布的 IW SLC Zarr 压缩档验证匿名文件读取。服务器对 **1,024 字节**实际区间返回 HTTP 206，并给出 3,578,612,534 字节的对象长度。返回字节的 ZIP 文件头正确。官方 Level‑0 手册链接的两个 Sentinel‑1 工作流样例均返回 HTTP 302 到登录页。该目录的匿名 GitLab API 返回 HTTP 404。 [公开 SLC 档](https://dpr-common.s3.sbg.perf.cloud.ovh.net/eoproducts/S01SIWSLC_20240926T060410_0022_A110_T265.zarr.zip) · [处理手册](https://l0.pages.eopf.copernicus.eu/l0/2.0.0-rc1/sum/sum.html)

本轮新增实读 Level‑0 回波、独立船舶真值、合格搜索面积均为零。Zarr 压缩档首段仅用于确认服务能匿名返回对象字节。所有响应体在内存中限长读入，产物仅保留来源、HTTP 状态、字节数、摘要和对象数。使用 Python 和 Requests 运行 `python -B probe.py NEW_RECEIPT.json` 可复算。 [复现程序](probe.py)
