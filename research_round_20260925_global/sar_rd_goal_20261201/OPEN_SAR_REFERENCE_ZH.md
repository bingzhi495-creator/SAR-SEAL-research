# OpenSAR 的测试参考与可评分覆盖

2026-12-01。对已锁定的两个验证和三个测试采集，仅执行标签来源与覆盖核对，核对程序不读取模型预测。

## 五景的独立参考

通过固定版 SARFish 产品清单的完整 SLC 产品编号一对一连接，五景全部对应 xView3 原始验证划分。xView3 原论文记载该划分接受过专业人员在聚焦图上的逐景目标标记，并融合自动检测与 AIS 对应。ESA-PhiLab 随数据生成程序公开了上游 SLC 验证表 `SLCvalidation.csv`。实际读取 5,637,279 字节、19,186 个分波束目标行。该表记录唯一检测 ID、经纬度、SLC 波束及场景行列、标注来源、船舶类别和置信度。公开表是 OpenSAR 所用参考的上游副本，其中部分原始证据包含 AIS，两表一致说明标签被传递到裁片。 [ESA 项目上游表](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/DVD_dataset_generation/SLCvalidation.csv) · [SARFish 映射表](https://github.com/DIUx-xView/SARFish/blob/bfef9694946d192ce7f66c5c5f97d5be364de02c/reference/labels/xView3_SLC_GRD_correspondences.csv) · [xView3 论文 §3 步骤 7–9](https://papers.nips.cc/paper/2022/file/f4d4a021f9051a6c18183b059117e8b5-Paper-Datasets_and_Benchmarks.pdf)

| OpenSAR 划分 | xView3 scene ID | 裁片数 | XML 目标行 | 唯一匹配 ID | 同波束地理覆盖内上游唯一目标 | 原始来源（AIS/人工联合、仅人工、仅 AIS） |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 验证 | 3ceef682fbe4930av | 109 | 91 | 91 | 91 | 58、33、0 |
| 验证 | 65d6f6baee882077v | 202 | 249 | 249 | 249 | 189、58、2 |
| 测试 | b1844cde847a3942v | 343 | 544 | 543 | 542 | 284、254、5 |
| 测试 | a1a21a222e244555v | 317 | 281 | 276 | 275 | 221、53、2 |
| 测试 | fc2f57371370c521v | 405 | 801 | 799 | 798 | 646、151、2 |

共 1,966 行 XML 目标全部在上游表通过产品、波束和取 7 位小数的经纬度找到唯一对应。按每张裁片的发布四角单独建立经纬度多边形，筛选同产品同波束的上游中心，1,376 张裁片内均无应在该图但从 XML 中遗漏的上游目标。测试中 4 张裁片各有一个 XML 目标中心在其发布四角以外；按每次采集地理并集去重，仍在并集外的有 3 个，涉及 1 艘 HIGH 船舶、1 个 HIGH 非船和 1 个 MEDIUM 非船。此检验使用发布的四角精度，在边界计分时须依据地理配准误差事先锁定边缘规则。 [发布 XML 与四角定义](https://opensarinsightweb.web.uah.es/dark_vessel.html)

对所有可匹配目标，原始置信标签和 XML 标签逐行相同。上游表中船舶类别缺失的 5 行均被 XML 转成 False（验证 1 行、测试 4 行）；应恢复为未知并报告。其余 XML 类别与上游一致。标签数量计算的是海上对象，包含非船和低置信对象，不能直接充当船舶召回分母。对重叠裁片和波束，用上游检测 ID 去重并保留采集身份。对于只带 AIS 匹配、没有人工标签的对象分层列出。对象位置附近的歧义、未识别海上设施及输出未决候选按预设规则处理。

## 训练和验证的类别修正

OpenSAR 的十景训练和两景验证也分别通过完整产品编号对应到原始 xView3 验证划分。两者共 3,320 行 XML 目标均在相同波束找到上游中心。按产品和经纬度去重后，未出现检测 ID、船舶类别或置信等级冲突。两份研究团队分别提供的 SARFish 全验证表逐字节相同，共 5,637,279 字节。第二份来自 Tanner 等人公开的独立研究代码库。两份表记录同一上游标注，新增核验说明数据副本一致。 [Tanner 等的 SARFish 参考表](https://github.com/John-J-Tanner/Extract-SARFish-Data/blob/9a06750051ab61ff0f8f86cf4317788295c8a909/Labels/SLC_validation.csv) · [ESA-PhiLab 上游表](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/DVD_dataset_generation/SLCvalidation.csv)

| OpenSAR 划分 | 所有裁片 | XML 行 | 唯一对象 | 船舶（其中中或高置信） | 明确非船（其中中或高置信） | 船舶身份未知 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 训练 | 2,671 | 2,980 | 2,960 | 1,872（1,377） | 1,072（1,072） | 16 |
| 验证 | 311 | 340 | 340 | 182（127） | 157（157） | 1 |

本地映射只含上述训练和验证的已标对象。源表中类别缺失的 17 个对象应从船舶与明确非船的二分类损失中排除。未在映射中找到的地理位置也不能单凭缺失视为确认非船。上游的 xView3 岸距以零米水深等深线为基准，数值 9999.99 表示大于 10 km，可以归入距岸超过 2 km 这一组。计算平均距离时需按右删失数据处理。SARFish 的另一列全球岸线矢量距离应按其自身定义解释。 [xView3 数据白皮书附录 A，第 5 页](https://iuu.xview.us/xview3_dataset_whitepaper.pdf#page=5) · [映射生成程序](build_source_event_map.py) · [类别汇总与来源](source_event_map_summary.json)

```text
python build_source_event_map.py --cache-local engineering_local --summary source_event_map_summary.json
```

## 坐标与验收边界

原始 SLC 场景行列与 XML 的 SARData 行列在五景各波束均存在多个偏移。两套坐标需要处理链的明确变换，单一全景平移不成立。裁片地理中心传递可为测量到的 RD 输入提供独立的聚焦域船舶参考。配准后可评价最终告警的地表位置，并在完全搜索的同一地理范围计数误报和漏报。原生散射回波的具体多普勒格和 RD 回波分割仍缺少独立标注。仅处理部分 RC 裁片、只围绕真船进行推理或尚未完成有效区与海陆裁剪时，须按实际可评分子域与覆盖量报告。

上游验证标签有已知判读局限，尤其是小船、遮挡、近岸及非合作船。现已核查相对于原 xView3 人工与自动融合基准的目标完整转入。若要估计相对于海上实际所有船舶的绝对误报，应另加独立参考、分层人工复核或估计遗漏。工程验收需明确使用的参考标准。

复现程序会下载校验过的来源文件到指定的本地缓存并写出汇总，公开产物仅含脚本、汇总、来源摘要和外部入口。 [复现代码](audit_source_coverage.py) · [实际计数及源文件校验值](source_coverage_summary.json) · [工程验收指标](ENGINEERING_ZH.md)

```text
python audit_source_coverage.py --cache-local engineering_local --summary source_coverage_summary.json
```
