# 丹麦第 33 组条件支持区的原生 RD 盲搜索

在共同通过三种轴偏假设和 −6 dB 条件的 **4.5 km²** 内，只用原生 VH RD、包头、精轨及公开标定参数出警。**1,800 个** 50 m 格心均有目标窗及对照窗的有效斜距支持。固定的 8 dB 对照门留下 71 个格心，按 240 m 去重后为 **5 条报警**。候选汇总、分数序列指纹与阈值先写入锁定回执，再读取 AIS。以 200 m 容差，已核验的唯一 AIS 船与最近的报警相距 **23.32 m**。120 和 240 m 两个既定容差也匹配同一艘船。 [事前登记](BLIND_DIAGNOSTIC_PROTOCOL_ZH.md) · [出警锁](blind_support_result_lock.json) · [关联结果](blind_support_result.json)

另四条报警的身份尚未核实。对此区域，独立公开资料仍未证实船舶清单的完整性，四条不能直接计作虚警，也不能用于计算正式查准率或单位面积误警。第 33 组为开发观测，先前已有船位存在性和已知位置可见性结果。此次在实际运行顺序上让全域 RD 出警先于 AIS 地点，保留这一限制。 [同期船位](official_reference.json) · [同次成像及原生可见性](RD_VISIBILITY_ZH.md) · [独立真值覆盖核查](../denmark_iw2_independent_visibility/RESULT_ZH.md)

两次独立运行的报警锁和 AIS 聚合均逐字节一致。每次按旧公开几何核对 26 个源对象的字节摘要，波形读取 3,405,751 字节。保留锁与聚合，逐点谱功率、候选和船位不落盘。可用 `python -B blind_support_search.py PROJECT grid500_common_minus6.json OFFICIAL_AIS_ZIP result-new.json` 复算。 [复核结果](blind_support_verification.json) · [源码](blind_support_search.py)
