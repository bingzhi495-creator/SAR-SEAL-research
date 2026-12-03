# Jahnke 论文三幅 Umbra 场景的公开目录核验

Jahnke（KTH，2026）的表 3.1 给出了五幅 Spotlight CPHD 的地名，附录表 A.1 给出了不同脉冲比例下的二维 FFT 网格。采用作者公开代码的 CPHD `ImageGrid` 范围和采样波数跨度，从 Umbra 命名目录的 8 个实际 CPHD 对象只读头、XML 和稀疏 PVP 行。用最接近比例对应的脉冲数，对每个候选独立计算 100%、80%、50%、20% 四套网格。A、B、C 各有一个候选的八个网格单元全部匹配，其他同港候选无完整匹配。[KTH 论文表 3.1 和附录 A.1](https://kth.diva-portal.org/smash/get/diva2%3A2065875/FULLTEXT01.pdf#page=61) · [作者固定版本的几何计算](https://github.com/TovaJahnke/focusing_SAR/blob/94bb792bfab5d2bf6ef7508c22395762da08f8e0/focusing/main_focus.py#L227) · [Umbra 官方数据说明](https://umbra.space/open-data/)

| 论文场景 | 命名公开 CPHD 对象 | 全孔径网格 | 港口目录中的对照对象数 |
| --- | --- | ---: | ---: |
| A，Long Beach | `2025-01-09-18-05-21_UMBRA-07` | 15,843 × 34,131 | 2 |
| B，Singapore | `2025-01-29-03-39-59_UMBRA-08` | 21,076 × 37,946 | 2 |
| C，Rotterdam | `2025-01-29-10-39-09_UMBRA-10` | 17,363 × 33,707 | 1 |

三处官方目录实际传输 274,386 字节，CPHD 头、XML、稀疏 PVP 及旧版本头实际传输 314,071 字节，信号样本为 0 字节。截断小数脉冲数时，B／C 的 20% 分支方位维各相差 1 格；四舍五入与三幅图所有网格精确相等。作者没有在论文或公开代码中提供三景对象名，此处为有明确候选范围的数值指纹匹配。D／E 未纳入本轮筛选。[官方目录与范围读收据](match.json)

A 与本项目已入场的一份 Long Beach 数据共用任务 UUID `19be299e-45be-4afb-ba08-56b44d39f210`。命名目录版本以 18:05:21 标记，XML 内的采集起时为 18:05:22 UTC。已入场版本的对象名为 18:05:27。两个对象大小分别为 27,951,037,056 和 27,955,341,632 字节，ETag 和实读头的 SHA‑256 均不同。同 UUID 提供任务关联，本文的精确 FFT 指纹对应命名目录版本。项目原版本的参考结果按原对象保留。[原入场记录](../independent_harbor_cphd_intake/RESULT_ZH.md) · [对象对照](match.json)

论文第 3.3 节说明使用人工框作为评估参照，第 4.1 节图上的蓝框带有 YOLOv8 预测置信度。该图可以帮助辨认港区形状。论文和作者所固定的公开树中均未找到可复用逐框坐标或机器可读标签。本轮没有给这些场景增加新的独立船舶真值或检测评分。[论文 §3.3–4.1](https://kth.diva-portal.org/smash/get/diva2%3A2065875/FULLTEXT01.pdf#page=38) · [作者所固定的公开树](https://github.com/TovaJahnke/focusing_SAR/tree/94bb792bfab5d2bf6ef7508c22395762da08f8e0)
