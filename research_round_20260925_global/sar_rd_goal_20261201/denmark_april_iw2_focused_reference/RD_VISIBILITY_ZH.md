# 第 33 组同期船位的原生 RD 可见性核验状态

从独立 AIS 确认位于同次实测波束支持的 1 艘船后，固定了读数中心、三组多普勒假设、八组等大小斜距对照及 8 dB 可见性门槛。几何加载、频格折叠及对照峰比值通过合成检查。实测复读在 HF 基础回波的 Zarr 元数据请求阶段中断，程序未收到这个窗的回波，因此没有产生该船的原生 RD 判读。现有第 33 组几何及回波维度仍来自已复查的上轮官方实读。 [检测前的方案](RD_VISIBILITY_PROTOCOL_ZH.md) · [实际 AIS 参照](official_reference.json) · [上轮实测回波与几何](../denmark_april_iw2_geometry/RESULT_ZH.md)

官方 `huggingface.co` 的原路径和附下载参数的地址均未完成连接。`hf.co` 别名返回 307 后，后续连接超时。当前失败是实际读取未完成，缺少原生功率峰与八个背景控制的数值。这批证据还无法给出该船的检测判断。 [官方回波入口](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/tree/s1a-iw-raw-s-vh-20240403t052434-20240403t052507-053265-0674b9.zarr/burst_33/echo) · [受限字节复算程序](rd_visibility.py)
