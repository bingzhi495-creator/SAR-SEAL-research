# 丹麦同次观测的距离定标时延

2024 年 4 月 3 日，Sentinel‑1A 在当地一次航过中记录了 VH 回波。覆盖本次完整 IW3 回波的官方聚焦产品给出 **436.4516 纳秒**的实测内部时延。它可用于有明确定义的官方时延实验。OpenSAR 作者的 Python 路径另用指定的原始定标脉冲求互相关峰；此次公开回波档中欠缺这些脉冲。两种时延的实际差值及误差上界目前均未知。

## 作者实际需要哪一组脉冲

作者的批处理对同一原始产品、同一极化的裁片共用一个选择规则。优先读取 IW1 第一组 CAL1，缺失时依次查第一组 CAL2、CAL3；三个子波束上的图块均沿用这个选择。解码器用头信息中的波束编号 60、43、93 分别命名这三组，按照连续相同波束编号分段。定标通路的物理类型另由逐包的 SignalType 字段记录。文件名 CAL1 自身不能确定组内各脉冲对应哪条定标通路。[固定版本的配对规则](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/l0_to_range_compressed/l0_to_range_compressed/utilities/match.py#L98) · [波束编号与拆包](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/L0_preparation/main/L0Reader-main/L0Reader/read_sentinel_raw_burstmode.py#L86)

Python 对所选定标脉冲作复数均值，以定标头的采样率与发射参数构造名义定标波形。两者做全长互相关，幅度最大点给出整数滞后 `k`。时间延迟为 `k/f_cal` 秒，分母为**定标波形的采样率**。应用时从生成成像匹配滤波器的快时间坐标中减去这段时间。该操作位于距离压缩前的参考波形构建环节。采用 436.4516 纳秒在 IW3 成像采样轴对应 20.478 点，不能据此将作者的定标滞后设为 20 或 21 个定标点。同一仓库还保留了使用名义参考、没有引入该实测延迟的 MATLAB 版本。训练发布件采用哪一分支需由构建记录或源波形对照确认。[Python 距压](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/l0_to_range_compressed/l0_to_range_compressed/scripts/range_compressed.py#L108) · [MATLAB 距压](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/L0_preparation/scripts/range_compression.m#L25)

## 三个切片实际记录了什么

官方参考时延的来源字段均为 `pgSource=Extracted`，参考波形字段均为 `chirpSource=Nominal`。前者表示汇总有效的 100 MHz 定标序列所重建的 PG 副本，后者表示成像端使用名义发射波形。每个序列的 `internalTimeDelay` 表示重建副本相对名义脉冲的偏差，`referenceReplica/timeDelay` 是官方按序列综合后的参考值。官方算法包括多种定标通路的重建和验证；已发布的综合值缺少复现作者“某一组原始脉冲直接求平均”的信息。[官方产品字段说明，表 4.19–4.20](https://s1.pages.eopf.copernicus.eu/s1-l12-rp/main/pfs/level_1_product_specification.html) · [一级处理算法，第 4.2.1 节](https://sentiwiki.copernicus.eu/__attachments/1673968/DI-MPC-IPFDPM%20-%20Sentinel-1%20Level%201%20Detailed%20Algorithm%20Definition%202022%20-%202.5.pdf#page=37)

| GRD 切片起始时间，UTC | 每子波束的序列数 | 官方参考时延，纳秒 | 分序列报告值范围，纳秒 |
|---|---:|---:|---:|
| 05:24:13 | 5 | 436.4516 | 436.4495–436.4544 |
| 05:24:38 | 4 | 436.4530 | 436.4512–436.4543 |
| 05:25:03 | 5 | 436.4538 | 436.4524–436.4551 |

三个子波束重复记录同组时延。表中 5、4、5 是每个子波束的记录数，同波束的重复字段不能增加独立样本数。共检查 42 条记录，其重建有效标志及 PG 相对与绝对有效标志全部为真。官方参考值在三幅切片间相差最多 0.0022 纳秒。这些范围描述官方记录自身的变化。GRD 清单实际指定的仪器参数版本为 `S1A_AUX_INS_V20190228T092500_G20211103T111906`，其中三行 IW/VH 的模型时延均为 433.02627 纳秒。[公开 GRD 数据](https://registry.opendata.aws/sentinel-1/) · [官方仪器辅助产品](https://sar-mpc.eu/api/v1/?product_name=S1A_AUX_INS_V20190228T092500_G20211103T111906&format=json)

## 给同一真实回波施加两种延迟会怎样

完整 IW3 回波位于 05:24:35–36，采用第一幅切片的官方值。预先按回波组行号取首、中、末三行（0、705、1409），固定输入、波形与计算顺序，仅改变参考滤波器的延迟。每行得到 17,183 个按作者裁尾规则保留的距离值。用所有三行的固定列计算幅度相关。

| 参照值 | 与官方实测时延相差 | 理论斜距位移（光速 × 时延差 ÷ 2） | 原始成像采样差 | 两组同列幅度相关 |
|---|---:|---:|---:|---:|
| 0 纳秒 | 436.4516 ns | 65.4224 米 | 20.4776 | 0.4241 |
| AUX_INS 模型 433.02627 纳秒 | 3.42533 ns | 0.5134 米 | 0.1607 | 0.9565 |

表中位移根据时间差换算，不能以此评定船舶定位误差。两次对照使用档案写明的值，全程没有读取船位、标签或模型预测。作者原始 CAL 的实测值与对官方参考的误差界在汇总中保留为空。

## 缺失材料的匿名访问核验

RFInject 的 36 个组逐一查看目录。每个组均只含实测回波、单独的人工干扰数组及组元数据；本实验仅用实测回波。逐包记录的独立核验涵盖这 36 组，均为成像 Echo 类型。官方原始产品的 VH 观测文件可在 Copernicus 目录中确认，体积 802,056,920 字节。考虑到标准 Level‑0 允许包含定标包，该文件是寻找原始 CAL 的直接来源。其匿名文件读取返回 401，NASA ASF 源产品下载经两次跳转进入 Earthdata 登录。对同一天 CDSE 的独立 `RAW__0C` 定标类别检索返回零项。该结果限定于所查目录和访问方式。[RFInject 数据说明](https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/README.md) · [NASA 原始产品记录](https://cmr.earthdata.nasa.gov/search/concepts/G2918375228-ASF.html) · [Sentinel‑1 Level‑0 产品格式](https://sentiwiki.copernicus.eu/__attachments/1673968/S1PD.SP.00110.ATSR%20-%20Sentinel-1%20Level-0%20Product%20Format%20Specifications%202023%20-%203.1.pdf#page=29)

汇总可由 `python audit.py` 复核，所需普通本地输入由同级 range_grid_validation 和 new_public_intake 的公开数据流程生成。复核程序同时核对作者源码的固定 Git 对象。只发布本页、汇总代码及数值结果。
