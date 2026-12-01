# 已拆除海上固定平台的双极化 SAR 外观

墨西哥湾 6 座后来拆除的平台在 2018 年两次 Sentinel-1A 航过中均有可辨认的亮散射，VV、VH 两个通道均可见。共取得 **12 份在役时的双极化聚焦裁片**。这批对象可作为判别船舶时的已知非船外观对照。每座平台对应两个观测时相，按设施分组时共有 6 个单位。[入场记录](admission.json) · [图像复核](appearance_review.json)

## 如何确认是平台

美国安全与环境执法局 BSEE 的平台地理位置表提供逐设施点位、安装及拆除日期。用设施组号和结构号关联结构登记表，要求两处装拆日期完全一致、结构类型为固定式、有至少一层甲板、2017 年前已安装且于 2019 年拆除。在三个产品共同覆盖范围内，保留 2018 年离其他同期登记结构至少 850 米的点位，得到符合条件的全部 6 座。选择只用了机构记录和成像几何。两份 BSEE 文件同属一个登记体系。该机构标明政府数据不得附加专有权，并列出误差责任、法律文书和导航使用限制。此次仅在本地保存裁片及逐点资料。[BSEE 矢量产品及数据条件](https://www.data.boem.gov/Mapping/Files/platform_meta.html) · [联邦目录中的原始矢量](https://catalog.data.gov/dataset/outer-continental-shelf-oil-and-natural-gas-platforms-gulf-of-america-region-nad-27) · [结构登记字段](https://www.data.bsee.gov/Main/HtmlPage.aspx?page=platformStructures)

另核查了丹麦 Vindeby 历史风场。丹麦能源署记录其 11 台风机在 1991–2017 年间运行，公开历史逐机登记表可匿名读取。该工作簿中坐标字段的具体开放再利用条款仍待核实；本轮种子仅使用上述 BSEE 平台。[丹麦能源署风场记录](https://ens.dk/energikilder/etablerede-havvindmoelleparker) · [历史登记表及字段定义](https://ens.dk/analyser-og-statistik/data-oversigt-over-energisektoren)

取 2018 年 6 月 3 日、15 日两次同轨在役观测，以 2020 年 2 月 29 日同轨观测观察拆除后同一位置散射的变化。三个产品完整足迹与项目六次开发航过及两个早期训练航过的完整足迹均不交叠。三次最终确认航过继续保留。射电观测来自同一区域、同一卫星和同一观测方向；跨传感器、跨区域效用尚待检验。官方原始影像适用 Copernicus Sentinel 开放数据条件。影像出处为 Contains modified Copernicus Sentinel data 2018 and 2020，访问于 2026 年 12 月 1 日。[Sentinel-1 GRD 公开存档与条款](https://registry.opendata.aws/sentinel-1/) · [GRD 成像与辐射定标](https://sentiwiki.copernicus.eu/web/s1-processing)

## 核验与使用范围

依据图层投影文件从 NAD27 变换到 WGS84，使用墨西哥湾区域转换 NAD27 to WGS 84 (81)，用各极化自带的地理网格回推行列。每图读取以登记位置为中心的 97×97 像元，间距 10 米。两个极化在对应位置的行列差均小于 0.1 像元。对三个产品的六个 TIFF 实际取得 206 字节分段响应，像元及 TIFF 头共读 32,764,671 字节。保存产品振幅 DN 和按产品定标表计算的线性 σ⁰ 功率。当前保留热噪声底，和单视复数或同链 RD 的幅度标度存在差异。[读取与定标复算](collect.py)

固定色标逐图查看 18 份双极化裁片。两次在役观察中，每个登记位置附近均可见亮点；同位置拆后影像中的局部反差均减弱。以登记中心 10 个像元半径内最大功率与 18–32 个像元环带的第 90 百分位数作比，再转为 dB。六个设施的中位数如下。成像日期影响海况，数值的时相差异不能单独作为拆除的因果效应。[合计与按极化核验](admission.json)

| 通道 | 2018-06-03 在役 | 2018-06-15 在役 | 2020-02-29 拆后 |
| --- | ---: | ---: | ---: |
| VV | 22.87 dB | 29.71 dB | 2.12 dB |
| VH | 18.13 dB | 17.80 dB | 1.77 dB |

BSEE 提供点级设施身份。目标附近最强 VV 像元距登记中心的中位数为 3.08 像元，最大为 9.43 像元。第一个设施两次在役观测的形状、方位向拖尾有明显变化。裁片边界、最亮像元和固定框均不足以充当审定的实例边界。邻近船舶是否出现仍属未知。6 份拆后影像仅用作时相对照；把整片标为空海面会造成错误的训练标签。当前没有下游模型改善或整景误报指标。[显示方法与位置差异](review.py) · [核对记录](appearance_review.json)

## 本地资料与复算

本地 `private/seed_manifest.json` 记录设施、UTC 采集时刻、来源、行列和标签支持范围，18 份同目录 NPZ 含 `vv_dn`、`vh_dn`、`vv_sigma0_power`、`vh_sigma0_power`。按 `label_support=point_only` 可取得 12 份有登记目标的在役观测。记录的像素行列对应整景，裁片的登记中心为零起算的第 48 行、第 48 列。核读可查看本地 `private/review_contact.png`。公开材料仅含获取方法、来源产品名和聚合核验。

先运行 `collect.py`，再运行 `review.py`。复算使用 requests、NumPy、SciPy、Shapely、tifffile、pyproj、pyshp 和 Pillow，以及前述八次航过已取得的公开 SAFE 地理注记。BSEE 是更新中的数据库。本次取回的位置压缩包 SHA-256 为 `91c748d981818e07ab109fbabc08c62e733fbb9634f6e986f2f34b8b1438ad97`，原始结构登记压缩包 SHA-256 为 `9957906ecc9e67d41c3cc1b9d7da167b8655a4829d5c856f803e944cf4f73720`。[位置文件](https://www.data.bsee.gov/Mapping/Files/platform.zip) · [登记文件](https://www.data.bsee.gov/Platform/Files/platstrufixed.zip)
