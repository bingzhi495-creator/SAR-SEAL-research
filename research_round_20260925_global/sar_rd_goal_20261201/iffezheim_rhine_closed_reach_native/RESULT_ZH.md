# 莱茵 Iffezheim 民用船闸同期通航约束和原生回波

在 145 个公开 RFInject 母产品的已有普通目录中，Iffezheim 闸区参考点落入两个原始回波母景。用 NASA ASF 同轨突发几何复核，闸区参考点也在 2023‑11‑09 `40DA` 的两个相邻 IW1 突发及 2024‑06‑03 `79BF` 的一个 IW2 突发标称足迹内。两个日期各新增实读一组公开 VV 原生复数样窗。 [2023 年 ASF 突发 297197](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2801483977-ASF) · [2023 年 ASF 突发 297198](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2801484068-ASF) · [2024 年 ASF 突发 030359](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3059784166-ASF)

| 母景 | 官方名义突发 UTC | 实读连续 32 包 UTC | 非零复数样本 | 压缩回波 |
| --- | --- | --- | ---: | ---: |
| `40DA` 组 7，IW1 | 05:43:23.645923–26.745702 | 05:43:23.645927–23.663979 | 122,227 | 701,448 B |
| `79BF` 组 0，IW2 | 17:16:30.209973–33.317974 | 17:16:30.519966–30.541328 | 124,672 | 662,973 B |

两组均生成 `32×512` RD，含头和读入元数据共 1,785,755 B。直接距压内积与直接 DFT 共同复核的最大相对误差为 `5.32×10⁻¹⁶`。`79BF` 首包比 ASF 标称开始晚 0.309993 秒。局部波形读取的是每组的中心距离窗，闸室斜距、实际波束增益、几何裁片与可评分面积未确定。 [原生读数](native_echo.json) · [公开科学入口](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0)

德国莱茵航行办法第 10.01 条规定 Iffezheim–Germersheim（河公里 334–384）段，Maxau 达到 7.50 m 时禁止通航，横渡例外。德国公共水务部门流通的汇总报告记载 2024 年 6 月 1 日晚前后此段达到阈值并停航，预期 6 月 5 日恢复。6 月 4 日的同期报道另引 WSV 确认仍关闭。两个目标时段的 PEGELONLINE 近时接口实际均返回 `200 []`，缺秒级水位。官方地方年报和航道主管资料另证实 `79BF` 时右闸室仍处于长期停运阶段。`40DA` 早于 11 月 11 日的闸门事故，只作为此前采集日期参考。 [德国法条](https://www.elwis.de/DE/Schifffahrtsrecht/Binnenschifffahrtsrecht/RheinSchPV/Zweiter-Teil/Kapitel-10/10-01/10-01-node.html) · [洪水报告第 19 PDF 页](https://www.wwa-in.bayern.de/themen/hochwasser/hochwasserereignisse/doc/fda_hochwasser2024_sd_final.pdf#page=19) · [6 月 4 日 WSV 引述](https://www.icis.com/explore/resources/news/2024/06/04/11005389/heavy-rainfall-flooding-in-germany-hits-supply-routes/) · [Iffezheim 年报](https://www.iffezheim.de/site/Iffezheim-2019/get/documents_E1154850860/iffezheim/Dateien/Jahresr%C3%BCckblick%202025.pdf#page=12)

同期停航资料只约束普通通行，缺逐闸室船舶盘点，等待、横渡、留泊及作业船的瞬时状态未观测。两个窗口支持把这一闸区作为有独立通航条件的验证候选，未增加检测评分中的船舶或海面积。`python -B verify.py` 离线复核回执。`python -B repro.py new_echo.json` 通过同级公共复现代码取得原生窗口。 [复算](repro.py)
