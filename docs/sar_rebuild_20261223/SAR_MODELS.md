# SAR 舰船实例分割公开实现与同图证据

2026-12-23。核对的是舰船实例掩膜。纯检测框、船海二值图和全景分割的 PQ 各自有用途，不能直接放进 Mask AP 排名。沿用 [HRSID JPG](https://github.com/chaozhong2010/HRSID) 官方测试集 1,962 图和 test2017.json 的 5,922 条标注。按模型来源区分公开作者存档、公开算法本地重算、公开权重本地复评和仅有论文结果。

## 可核验的同图比较

| 来源 | 复评方式 | Mask AP | AP50 | AP75 | APs | APm | APl |
|---|---|---:|---:|---:|---:|---:|---:|
| [GCBANet](https://github.com/TianwenZhang0825/GCBANet) | [作者发布的逐图预测](results/gcba.json) | 57.334 | 88.566 | 68.849 | 56.970 | 64.343 | 25.926 |
| [DFSS 的 A0 多尺度 OS-CFAR](https://github.com/sezginercelik/DFSS/tree/9faf4726f751b16ac85de7497e9d1703a7a7fde0) | [公开算法本地运行](results/dfss_a0.json) | 10.438 | 29.859 | 2.830 | 10.900 | 11.623 | 0.000 |
| [CAT Mask R-CNN 普通版](https://github.com/yeliudev/CATNet) | [公开 HRSID 权重本地复评](../sar_compare_20261223/results/cat.json) | 55.928 | 86.646 | 67.139 | 54.873 | 65.690 | 39.122 |
| CAT Mask R-CNN 增强版 | 同上 | 59.326 | 89.430 | 71.690 | 58.459 | 67.967 | 42.043 |

CAT Mask R-CNN 提供遥感通用框架在 SAR 专项权重下的参照。GCBANet 和 DFSS 面向 SAR 舰船。A0 是 DFSS 同一工作中的消融基线，不能当作另一篇独立方法。A0 的分数来自连通域内 CFAR 证据均值，校准与神经网络不同。所有 AP 由原始置信度排序、每图前 100 条、IoU 0.50 至 0.95 计算。未把固定阈值用于 AP 预筛。没有将论文速度与本机速度混算。

### GCBANet 的证据链

[论文第 3 节及表 2](https://www.mdpi.com/2072-4292/14/9/2165)给出 ImageNet 初始化的 ResNet-101 与 FPN，采用全局上下文和边界信息，3,642 张训练图，SGD 训练 12 轮，batch 1。论文报告的 HRSID Mask AP 为 57.3，FPS 为 4.06，表 3 以 GMACs 计量计算复杂度。[作者项目](https://github.com/TianwenZhang0825/GCBANet)链接的[软件包](https://drive.google.com/file/d/1mUoKiRqPooKu6eozS7ZEJMzLH3Zyeo9z/view)含 results_HRSID.pkl，可用于同图比对。包内示例配置指向 SSDD，不用于推定 HRSID 运行参数。

[解析脚本](gcba_archive.py)只接受指定 SHA-256 的原始包和归档，用受限数据解析读取浮点数组与 RLE，未执行归档内代码。9,371 条掩膜按项目中的 COCO 列表顺序映射为图像 ID 0 至 1,961，保留原始分数。归档没有显式文件名和权重标识。按序映射由下列证据支持，仍有别于逐文件身份认证。

- [独立核验](results/gcba_identity.json)的原始框 AP、AP50、AP75、APs、APm、APl 六项与论文到一位小数一致。掩膜六项有五项一致，AP75 实算 68.849，论文为 68.9，差约 0.051 点，保留差异。
- [错位负对照](gcba_identity.py)仅用于核验。按官方顺序，1,954 图至少有一条预测与本图某个标注的掩膜 IoU ≥ 0.50。将真值序列循环错位一图后仅 2 图满足。未搜索最优排列，也未更改正式评分。
- 论文图 17 以颜色区分虚警和漏警，其中的例图序号不是 HRSID 图像 ID。实际同图分析来自作者归档。

### 传统与学习式方法的解释边界

[DFSS](https://github.com/sezginercelik/DFSS)包含谱域抑制、海陆划分、海岸方向抑制、CFAR、局部图割和实例核验。无需神经网络权重，作者说明部分参数使用有标签的训练开发子集选定。[A0 单独重算](dfss_repeat_a0.py)采用官方 cfar_baseline，只改运行模式，使用原始 JPEG 压缩包灰度解码，最小连通域 60 像素。其目标是量化仅凭局部背景统计与连通域提取可取得的水平。JPEG 灰度未经物理定标，配置中的名义虚警概率不能作为实测场景虚警概率。全量 DFSS 与 A0 的联合结果应以独立结束记录为准。

[统一评分脚本](dfss_score.py)以 pycocotools 2.0.7 复评，保留空场景和原始 ID，掩膜使用 RLE 面积。分数 ≥ 0.30、掩膜 IoU ≥ 0.50 时，GCBANet 的 TP、FP、FN 分别为 5,200、1,177、722，A0 为 3,904、12,772、2,018。计数经 COCOeval 的 gtMatches 验证。每图虚警是 FP 除以图数，和错误发现比例 FP/(TP+FP) 分开报告。整船漏警须与已检出船体的局部轮廓缺失区分。

## 公开代码可见但未取得同图预测的专用方法

| 方法 | 已核对资料 | 适用边界 |
|---|---|---|
| [LFG-Net](https://github.com/Evarray/LFG-Net#performance-on-hrsid) | 低层特征引导。普通版、星号版报告 59.7、63.9 AP。提供[作者定性图](https://github.com/Evarray/LFG-Net/blob/master/demo/HRSID_results.png) | 公开实现与演示图可见，未找到能核实星号版的完整权重或逐图存档。演示图未附一一对应的文件名清单 |
| [DACF-Net](https://github.com/yang199809/DACF-Net) | [论文与图 8](https://www.tandfonline.com/doi/full/10.1080/17538947.2026.2696657#F0008)，几何约束多尺度细化。EdgeNeXt-B 加 Soft-NMS 版报告 63.3 AP | 仓库声明无二进制权重。其训练中验证与测试设置需要单独核对。无可核对的 HRSID 逐图预测 |
| [DiffSARShipInst](https://github.com/XiaowoXuSAR/DiffSARShipInst) | [扩散过程建模舰船实例](https://www.sciencedirect.com/science/article/pii/S0924271625000887)，公开 README 运行示例指向 SSDD | 示例使用模型路径占位符，未核验可直接使用的 HRSID 权重 |
| [SRNet](https://github.com/XIDIAN212Lab/SRNet) | [旋转框内采样和掩膜细化](https://www.mdpi.com/2072-4292/15/5/1324)，提供权重网盘入口 | 作者命令示例使用 SSDD，另一数据集为 Instance-RSDD，尚无同训练口径的 HRSID 结果 |

核对 GitHub 文件树、Releases、作者 README 及指向的公开资源。未发现权重这一状态只适用于本次核查。没有把未公开实现的模型列为主要参照，未对外部论文图进行反算、拼接或替换。上述外部方法和本项目训练预算、测试增强、初始化及历史测试集使用记录不同，不能由这里的数字判定公平同条件排名。

## 可复核操作

1. 从作者软件包仅提取 results_HRSID.pkl。对完成归档运行 gcba_archive.py，依次指定 --folder、--gt、--archive、--pkl 和 --output。gcba_identity.py 使用 --gt、--pkl、--pred 和 --output 核验。其中 --gt 是原始 test2017.json，--pred 是静态解析后的私有 gcba.json。
2. 获取精确提交的 DFSS 代码，在独立 Python 3.10 环境安装其 requirements.txt。将 dfss 子目录限制为脚本 FILES 列出的 15 个原始文件，使用 Python 的 -B 禁止写入字节码。将 --repo 指向该文件夹上级，--root 指向含两个官方 JPEG ZIP 和 annotations 子目录的位置，--out 指向新私有文件夹。--priority 只影响处理顺序。
3. 在独立评分环境执行 dfss_score.py，指定已完整结束的 --folder、原版 --gt 与新 --output。诊断程序从已封存输出生成带有证据说明的聚合表，原始包、权重和逐图预测仅本地保留。
