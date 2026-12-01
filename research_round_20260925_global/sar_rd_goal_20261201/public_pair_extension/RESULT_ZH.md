# OpenSAR Insight 发布过多少次可实读的船舶观测

**在作者船舶数据集及配套模型库的全部公开版本中，本次核验没有发现已知 15 景以外的实测海事距压裁片。** 作者代码为 50 景列出 RAW 与 SLC 对应关系，多出的 35 景是寻找原始产品的线索。作者发布目录中的 12 个信号、裁片或标注压缩包，覆盖训练、验证和测试三个划分。逐一比较数据集的 12 次提交与配套模型库的 11 次提交，这 12 个归档在两处的内容标识全部相同。旧模型库另外三个名字均指向同一 22 字节对象，实读其中的训练归档后确认其成员数为零。项目组织的另两个数据集分别研究洪水和射频干扰。[船舶数据集目录](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/tree/e90a0c0465cfb8484b4f356ef968d976054f453a) · [配套模型库历史发布](https://huggingface.co/opensar-insight/vessel-detection-model/tree/7efee49204d435779bdacea4b92d3b0b218211b6)

| 发布内容 | 物理含义及可使用的对应关系 |
|---|---|
| raw | 仪器脉冲 × 快时间的解码复数回波。作者从 Level‑0 按聚焦裁片对应的原始采样位置提取。实读一个公开训练成员头部，形状为 674 × 2,847，文件声明的字节数与复数尺寸吻合。其 XML 有四个角点，源星、绝对轨道、数据条带、子波束均吻合，时间有交集。 |
| range_compressed_rescaled | 作者对实测回波作距离匹配滤波，再逐脉冲对快时间方向作窗化 sinc 重采样，输出 512 个距离采样。保留复数慢时间，可从中算方位频谱。512 列的间隔采用聚焦网格的距离尺度；发布目录没有另外划出未经该重采样的距压归档。 |
| patches 与 labels | 聚焦 SAR 裁片和 XML 几何、对象参考。公开角点可用于检验空间支持；将一个聚焦图船框投到某个 RD 像素还需要独立的处理和几何检验。 |

处理链和 512 列差异由作者源码与此前数值核验支持。[作者生成原始裁片的代码](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/L0_preparation/main/L0Patcher-main/L0Patcher/generate_l0_patch.py) · [作者距压代码](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/l0_to_range_compressed/l0_to_range_compressed/compress.py) · [距压数值对照](../external_processor_parity/RESULT_ZH.md)

质量筛选清单有 630 个极化文件名。按划分和原始裁片编号与作者元数据联结后，训练、验证、测试分别为 405、26、199 个文件名，对应 203、13、100 个原始裁片、10、1、3 个既有场景。同一裁片可以同时贡献 VV 和 VH。筛选表覆盖的 14 景均在已知 15 景之内。[质量筛选表](https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/blob/e90a0c0465cfb8484b4f356ef968d976054f453a/yolo_dataset_filtered.csv) · [作者裁片元数据](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/pipeline/dvd_use_case/large_model/patch_vessel_metadata.csv)

额外 35 个场景的 RAW、SLC 和 GRD 产品名均指向同星、同绝对轨道和数据条带。RAW 与 SLC 的名义时间至少交叠 26 秒，33 个 RAW 的名义时间包含完整 SLC 段。35 个场景分属 33 个星轨条带和 31 个日期，其中 34 个与已发布的 15 景在日期和绝对轨道上同时分离。辅助 OCN 栏有两个条目的条带与相应 SLC 不符。本项目采用的 xView3 R34 聚焦教师以 77 折留出，额外 35 个产品中 32 个已进该教师拟合，另 3 个属于其留出折。这里计数的是目录身份；公开原始裁片、对应标注和可独立评分的海域仍需实际取得、核验。[作者产品对应表](https://github.com/ESA-PhiLab/OpenSARInsight/blob/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/DVD_dataset_generation/scene_mapping.csv) · [教师划分](https://github.com/selimsef/xview3_solution/blob/558c15a979f889851b86a797518268944866e820/folds.csv)

运行 `python check.py --study <复现工作根>` 可生成 [汇总](audit.json)。其普通本地输入包括镜像的公开产品表、已有航过划分及作者公开训练 XML 归档。核验仅从训练回波读取头和 16 个复数，正式留出信号未参与本次核验。
