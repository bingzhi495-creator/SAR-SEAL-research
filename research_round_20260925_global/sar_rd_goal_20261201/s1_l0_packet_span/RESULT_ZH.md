# Sentinel-1 Level-0 配套文件的 UTC 窗口和字节定位

已用 ESA 公开 A50C 的真实 VV 索引和注记验证离线定位。只读取这两个配套对象，内部 ZIP 成员压缩字节共 471,023，两者 CRC32 均通过。由 51,943 个注记重建完整 VV 测量对象长度 951,769,796 字节，53 个索引锚点均核对。两个独立 CLI 运行逐字节相同。样例没有读取测量包或成像产品，适用范围为读取工具核对。 [实际字节请求与清理复核](../a50c_ancillary_transport/transport.json) · [ESA 样例入口](https://sar-mpc.eu/test-data-sets/) · [样例取得记录](https://sar-mpc.eu/files/S1A_RAW_Decoding_sample_20200608.zip) · [实测文件验证](a50c_verification.json)

选用 2020-06-08 10:13:25.000000 至 10:13:25.100000 UTC 的测试窗口。注记定位出 168 个连续编号的数据包，第一、末包时间为 10:13:25.000389、10:13:25.099449 UTC，注记无缺帧。相对于**未压缩 VV 测量对象**的零基、闭区间是 466,029,212–468,702,587，共 **2,673,376 字节**。A50C 内层测量文件采用 DEFLATE，因此不能把未压缩对象偏移直接套用到外层 ZIP 的 HTTP 范围。注记无缺帧也未证明实际脉冲波形完整性。[验证结果](a50c_verification.json)

原首末包索引按规范表述实现为零基，真实样例显示包序号是 1 至 51,943，而字节偏移仍从零开始。程序现根据首末包核实零基或一基，再逐条检查包时钟、包长及字节锚点。根据空间包主头的长度口径，实际包字节数是注记字段加 7，并再次用整个对象字节数约束。索引和注记大端格式分别按 36 与 26 字节记录解析。合成测试覆盖两种编号、可变包长、空窗、缺帧、锚点冲突和对象长度不符。[ESA Level-0 格式表 3-8、3-9](https://sentiwiki.copernicus.eu/__attachments/1673968/S1PD.SP.00110.ATSR%20-%20Sentinel-1%20Level-0%20Product%20Format%20Specifications%202023%20-%203.1.pdf#page=79) · [SAR 空间包协议 §3.3.1](https://sentinels.copernicus.eu/documents/247904/2142675/Sentinel-1-SAR-Space-Packet-Protocol-Data-Unit.pdf#page=56)

给工具传入同一个正式产品的本地配套文件、未压缩测量对象大小及目标 UTC 窗口，例如：

```text
python -B packet_span.py --index INPUT-index.dat --annotation INPUT-annot.dat --measurement-bytes 810394300 --start-utc 2024-12-31T06:01:50Z --stop-utc 2024-12-31T06:01:53Z
```

此命令只计算包字节区间。示例大小和 UTC 来自 Barcelona 的官方 VV 对象与首选目录孔径，为其专门列出；该景真实索引、注记尚未取得，未计算 Barcelona 的实际范围。实测 RD 仍需在正式获取后核验包的极化、子波束、连续有效脉冲及搜索水域。正式确认仍留出。[Barcelona 交付审计](../barcelona_raw_access_audit/RESULT_ZH.md)
