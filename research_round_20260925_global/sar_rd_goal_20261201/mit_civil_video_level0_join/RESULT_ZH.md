# 波士顿民用实拍公开时钟与 Sentinel‑1 原始目录联结

实际读出 MIT Sea Grant 公开页面中带始末 Unix 秒的 **20 段**民用船载视频窗口，分布在 **9 个 UTC 日**。对全部日期，在公开 Copernicus 官方目录中查询波士顿海港、外港和查尔斯河的保守范围。9 个日查询均成功且完整，返回 **9 个不同 Sentinel‑1 IW Level‑0 产品**，分布在四个日期。没有一个在任一视频时窗前后各 180 秒内。跨两套公开源的同 UTC 日正对照中，最近时差 **17,397.351 秒**（约 4 小时 50 分钟），来自 2020 年 9 月 24 日。现有 145 景公开可核 RFInject 原始目录中也无该保守范围的母景。 [预先登记](PROTOCOL_ZH.md) · [实际目录回执](receipt.json) · [MIT UTC 记录](https://seagrant.mit.edu/auvlab-datasets-marine-perception-2-3/) · [Copernicus 官方接口](https://documentation.dataspace.copernicus.eu/APIs/OData.html)

以官方元数据字段为正式雷达时间，逐产品验证起止时间与名称秒数的差异小于一秒。每天公布的记录数等于实收，没有未处理分页。源网页只提取同时具有明确起止的时钟区间并去重，公开 UTC 对照属于地理范围上界。实读发布页 339,164 B 和九份雷达目录 3,353 B。没有读取视频帧或波形，也没有用发布页的事件描述给报警分配身份。这个资料入口没有增加同期独立验收样本。 [可复现代码](study.py) · [时间门测试](test_join.py)

第二个进程重新查询后，所有产品名称、公开台历、相交结果和最小时间差一致。保存每次原始目录响应的字节数和散列。 [独立复查](verification.json)
