# 桑托斯港 1684 采集的公开复数样例与独立系泊记录

## 官方采集与作者样例

ASF 科学目录将 1684 标为 Sentinel‑1B IW Level‑0，采集区间为 **2021‑02‑16 08:30:28–08:31:00 UTC**，绝对轨道 025629，datatake 030DEF。公开软件作者在桑托斯示例中列出该 RAW 和对应的 SLC 68C4。其 `saopaolo/result7.dat.gz` 的有界 HTTP 206 实读 **2,097,152 字节**，解出 **48 条完整复数行**，每行 23,990 个采样。源文件声明总阵列 1547×23990。作者目录的距离压缩脚本把该文件的 `x7` 作为匹配滤波输入，示例代码块默认停用。该目录另一绘图脚本首幅还保留了别的样例标题。源复数导出不附逐包标识或 UTC，未独立证明这 48 行与 1684 的具体突发、波束或时钟绑定。 [ASF 科学 RAW 1684](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G2011221315-ASF) · [作者桑托斯示例](https://github.com/jmfriedt/sentinel1_level0#point-like-target-the-sao-paulo-dataset) · [作者脉冲压缩代码](https://github.com/jmfriedt/sentinel1_level0/blob/main/saopaolo/pulse_compression.m)

用作者示例的脉冲参数重算距离匹配滤波和加窗方位 FFT，得到 **48×512** 个有限非零复数值。未从文件独立取得 PRF、脉冲计数或原始包。该实测结果说明公开复数样例实际可处理，尚未确认精确传感器时空门或可评分的单船响应。

## 独立港口系泊范围

匿名读取 ANTAQ 2021 作业记录的公开 Parquet 转版，共 **79,238** 条，其中桑托斯港区 5,438 条有可解析的系泊和离泊时间。用表中的实际系泊区间覆盖完整的卫星母景时间窗。该转版的字段未附时区，分别比较 UTC 和当地 UTC−3 两种解释。当作当地时间有 32 条、31 个不同的 IMO 号，按 UTC 有 31 条、31 个不同的 IMO 号。两种解释的共同记录有 **29 条**，对应 **29 个不同的 IMO 号及 29 个泊位编号**。这里读取的是公开转版，未做同年官方逐条原档比对。 [ANTAQ 官方数据范围](https://www.gov.br/antaq/pt-br/acesso-a-informacao/prestacao_de_contas/relatorio-de-gestao-2021_v2.pdf#page=32) · [公开 Parquet 转版](https://huggingface.co/datasets/vinicius-souza/antaq) · [巴西停止夏令时的正式法令](https://planalto.gov.br/ccivil_03/_ato2019-2022/2019/decreto/d9772.htm)

共有 **4 处不同的设施位置**。位置字段没有单独的轴名。按字段原样第一值为西经约 46°、第二值为南纬约 23°，与港方 2021 年报告给出的桑托斯港经纬度一致。以此轴序核对 ASF 科学 RAW 名义足迹，4 处都在足迹内。多条不同泊位共享同一个设施坐标，尚无同期船体姿态、逐船泊位位置、泊位外船舶或完整水域参照。 **新增 0 个可独立评分的原生 RD 区域。** [桑托斯港官方 2021 年位置说明](https://www.portodesantos.com.br/wp-content/uploads/spa-relatorio-anual-2021.pdf#page=12)

执行 `python -B probe.py <输出 JSON>` 可复核。需要 Python 3.10+、requests、NumPy、SciPy、pandas、PyArrow 和 Shapely。正式数据读取约 5.11 MB。产物只保留响应摘要、读入形状、聚合计数及母景时钟。复数阵列、船只标识、泊位行和坐标均未留存。
