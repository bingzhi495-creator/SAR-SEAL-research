# 两个开发航过有多少对象得到过人工外观判断

八月和九月的双极化有效海域共有 165 个中高置信船舶和 226 个中高置信非船参考。其中 **164 艘船和 225 个非船的上游发现来源含人工**。OpenSAR 后续的人工框质量筛选覆盖较小，入选文件的原 XML 列有其中 **43 艘船和 6 个非船**。同一套标注沿处理链传递，公开资料能证明的人工参与层次分别是发现来源、文件质量筛选。逐对象由至少两位独立判读员取得一致的计数无法确定。[xView3 原论文](https://proceedings.neurips.cc/paper_files/paper/2022/file/f4d4a021f9051a6c18183b059117e8b5-Paper-Datasets_and_Benchmarks.pdf) · [OpenSAR 官方数据卡](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/blob/e90a0c0465cfb8484b4f356ef968d976054f453a/README.md)

## 作者具体筛了什么

OpenSAR 数据卡举出中心偏移、框过小等问题。公开代码把在距压图上可见且对齐、可见但只部分对齐两类标记合并为裁片与极化的文件前缀，复制匹配的图像和已有标签。没有极化后缀的标记可扩为两极化。正式发布的筛选 CSV 只有文件名和划分两列。已核对的两个航过共 52 个入选文件，其中 50 个对应作者“对齐”列表，2 个对应“部分对齐”；另有 8 个文件出现于对齐列表而未进入发行 CSV，原因未公布。覆盖统计使用发行 CSV。[筛选清单](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/blob/e90a0c0465cfb8484b4f356ef968d976054f453a/yolo_dataset_filtered.csv) · [可见性清单](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/large_model/utilities/rc_labels.py) · [文件筛选实现](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/large_model/scripts/filter_dataset.py)

原 XML 内的 `Ship` 条目也容纳 `Is_Vessel=False`。26 份入选 XML 含 54 条原始记录，其中 7 条是继承的 HIGH 非船；6 个在这次有效海域中。发布的 YOLO 标签生成配置含 `is_vessel_filter: True`，其代码按该标志只保留船舶阳性。入选文件所带 XML 的非船条目不能据此升级为 OpenSAR 判读员逐物确认的负例。公开字段也没有逐人投票、各个框的质量结果、未关联位置的身份或针对漏船的完整复查清单。[原 XML 字段](https://opensarinsightweb.web.uah.es/dark_vessel.html) · [标签生成配置](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/large_model/config.yaml) · [标签生成器](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/large_model/scripts/generate_yolo_labels.py)

xView3 作者报告专业人员曾在 437 个影像上目视识别对象、给框和分类，并与自动来源合并。上游 `manual` 与 `ais/manual` 指对象的发现来源；后者不提供两位人工读者的票。附录对中置信非船给出更具体的规则，专业人员高度确信其为非船且自动侧未作同样判定。HIGH 非船的规定允许自动识别参与最终归类，单看 HIGH 不能反推两名人工对非船身份达成一致。项目既有双人盲审包覆盖七月，发布时尚无正式判读，本次也没有把其结果计入八九月。[上游赋级和判读指引](https://proceedings.neurips.cc/paper_files/paper/2022/file/f4d4a021f9051a6c18183b059117e8b5-Supplemental-Datasets_and_Benchmarks.pdf) · [之前的来源核验](../reference_provenance_audit/README.md) · [盲审材料状态](../blind_adjudication/README_ZH.md)

## 有效海面和历史报警

| 开发航过 | 入选裁片 / 全部 | 入选裁片足迹内有效面积 / 全有效面积 km² | 有人工发现来源的船 / 全部船 | 入选 XML 列有的船 | 有人工发现来源的非船 / 全部非船 | 入选 XML 列有的非船 |
|---|---:|---:|---:|---:|---:|---:|
| 2020-08-24 | 8 / 187 | 79.1116 / 768.3884 | 42 / 42 | 11 | 101 / 101 | 6 |
| 2020-09-10 | 18 / 301 | 185.6236 / 2,439.5072 | 122 / 123 | 32 | 124 / 125 | 0 |
| 合计 | 26 / 488 | 264.7352 / 3,207.8956 | 164 / 165 | 43 | 225 / 226 | 6 |

合计面积覆盖 8.25%，按 20 米有效海格中心是否在至少一张入选裁片四角形成的多边形中计算。八月 6 个入选非船都为 HIGH、发现来源均为 `ais/manual`。九月有效海域中另有 6 个 MEDIUM 非船，其中 5 个仅人工发现，1 个联合发现，均在入选文件之外。接受上游融合参考用于本次历史基准有来源依据；对未标点能否判成空海，仍缺少相应观测证据。文件未入选也没有逐文件拒绝原因。

在既有双极化模型合并排序首次达到 80% 召回时，命中 132/165 艘船。370 次额外报警中有 204 次靠近明确非船、165 次未关联、1 次重复。204 次明确非船报警中，203 次在 200 米内有人工参与发现的非船，5 次邻近 MEDIUM 非船，6 次邻近入选 XML 已列的非船。165 次未关联中只有 5 次的报警中心落在入选裁片足迹内，其身份仍未知。归于明确非船的报警依据原匹配优先级，可同时邻近多个参考，这里计报警次数。两个单日各自在首次达到 80% 召回时，八月 90 次明确非船中有 6 次靠近入选 XML 非船，九月 116 次中为 0。这是已看过的开发航过的事后分数截点。[原冻结候选基准](../dual_source_control/RESULT_ZH.md) · [按日期与截点保留的实测合计](coverage.json)

## 核对方法与边界情况

仅拆读两天注册清单内的训练归档 XML，比较作者原 SLC 全表的同一产品行和项目历史副本，两份表的对象集合、位置、类别、置信度、发现来源完全相同。原 XML 的 `Name` 是本地名称，605 条均不能直接当作上游检测 ID。按母产品及十二位小数经纬度的唯一键联结，605 条均得到唯一对象，其中 387 条的浮点坐标逐位相同，其余最大相差 1.78×10⁻¹⁵ 度。另在原产品内寻找每个 XML 中心最近和次近的上游参考，以独立算法复核全部 605 个对象键的唯一性。九月有 1 条未入选 XML 写作 LOW、非船，而原表为 LOW、身份空；工程评分中继续作为未定。八月有 1 条 XML 中心落在其自身四角多边形之外，因此在统计中将文件内容和足迹分别计算。

原有效海域含 47 个类别未定参考。全部参考在任一原 XML 中均可寻回；入选文件中还有 2 个九月 LOW 未定参考，已在船与非船分母以外单列。有效面积经格网栅格化和独立的逐中心点谓词复算一致。高召回报警分项精确重现原结果，明确非船邻域又用逐对象距离枚举核对。本次没有新增独立的人审身份票或完整空海真值，三个正式确认航过仍未评分。[本次登记](PROTOCOL_ZH.md) · [复算程序](audit.py)
