# 115F 同日格但斯克港民船摄影与过境时钟

本次找到独立摄影作者 Waldemar Danielewicz 在 2023 年 6 月 15 日拍摄的两艘实际民船，分别为海上作业拖轮 RADUGA ORION 和港内消防船 STRAŻAK-6。匿名分段实读 10 个公开 JPEG，每个读取 65,536 B，共 655,360 B。原始拍摄时刻字段覆盖 14:18:55 至 14:54:11。10 张均无原拍摄时区偏移字段，也无 GPS EXIF。页面图注给出格但斯克和日期，每条相册记录一次船体观察，两条共享作者和拍摄日。 [拖轮相册](https://wobiektywieshipspottera.blogspot.com/2023/03/z-cyklu-holowniki-cz-103-raduga-orion.html) · [消防船相册](https://wobiektywieshipspottera.blogspot.com/2019/10/z-cyklu-jednostki-pozarnicze-cz-8.html?m=0)

以港务局公布的格但斯克港一般位置作为地理锚点，NASA ASF 目录的精确 RAW 多边形覆盖锚点。此前实读 Gdynia 的 C67E/IW1 局部突发并不覆盖这里。反查锚点得到同次轨道 48999、同条带 05E471 的 E297/IW1 突发，VV 与 VH 目录支持均为 **16:28:39.437–16:28:42.525 UTC**。两项查询检验港区锚点及目录时钟。作者照片未给出摄影机定位、船心位置和全港视域，锚点无法补上这些量。 [港务局](https://www.portgdansk.pl/en/business/general-information/) · [115F 官方目录](https://cmr.earthdata.nasa.gov/search/concepts/G2711966176-ASF.json) · [格但斯克 VV](https://cmr.earthdata.nasa.gov/search/concepts/G2712001621-ASF.json) · [格但斯克 VH](https://cmr.earthdata.nasa.gov/search/concepts/G2712001627-ASF.json)

按摄影机采用当日当地夏时 CEST 或直接采用 UTC 两个时钟解释，距离上述格但斯克局部突发起点最近的照片仍分别早 **12,868.437 秒**和 **5,668.437 秒**。本轮新增同日民船观察 **2**、秒级可评分船 **0**、可评分水域 **0 km²**。未重新读取 RAW 科学像元。此前 Gdynia 的既有实读回波仍只服务原固定窗，不能与本轮格但斯克照片配对。 [既有回波](../gdynia_115f_cruise_call_native/RESULT_ZH.md)

使用现有 Python 环境执行 `python -B probe.py --output another_receipt.json` 可重读。收据记录公开照片前缀与官档响应的字节数、哈希、时差和覆盖判断。未保存照片、船心位置或摄影者轨迹。 [可复算程序](probe.py) · [实际读取回执](receipt.json)
