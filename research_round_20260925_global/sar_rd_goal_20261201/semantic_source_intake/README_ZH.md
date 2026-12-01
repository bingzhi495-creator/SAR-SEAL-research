# 聚焦 SAR 能否提供船与非船的身份监督

xView3 已公开的聚焦模型确有独立船类输出。相同像素上的实测结果支持保留这个输出作为候选弱监督，但两个开发航过未表现出一致优于中心分数的排序。冠军集成包含参加过目标日期拟合的模型。另一项独立开放来源提供 115 个历史单次 Sentinel-1 母产品的冰山训练掩膜，可检验自然散射物，尚无证据将它用于海上固定设施识别。

## 同一输入的身份检验

冻结 ResNet-34 U-Net 的作者第 77 折权重，读取早先按竞赛流水线处理的 VV/VH 聚焦图输出。7 月 19 日、24 日均由该单模型留出。本项目曾查看这两个日期的中心响应和检测结果。本次首次在同一参考圆的同一像素比较船类头与中心头。每个 200 米圆的最高中心像元只由中心分数、距参考点距离和固定次序决定。580 个已标船或明确非船参考圆全部具有完整双极化物理支持。[作者模型](https://github.com/selimsef/xview3_solution/tree/558c15a979f889851b86a797518268944866e820) · [实验登记](PROTOCOL.md) · [完整分组结果](identity.json)

| 日期和分组 | 已标船 / 明确非船 | 中心 AUC | 船类 AUC | 中心 AP | 船类 AP |
|---|---:|---:|---:|---:|---:|
| 07-19 全部 | 146 / 152 | 0.578 | 0.578 | 0.636 | 0.564 |
| 07-24 全部 | 154 / 128 | 0.813 | 0.737 | 0.813 | 0.750 |
| 07-19 中心字节 >100 | 35 / 17 | 0.833 | 0.734 | 0.921 | 0.789 |
| 07-24 中心字节 >100 | 82 / 15 | 0.652 | 0.700 | 0.901 | 0.903 |

“中心字节 >100”选择可定位对象，两个日期分别只覆盖 35/146、82/154 艘参考船。7 月 24 日船类头在这个条件下的 AUC 高于中心头，7 月 19 日方向相反。每个 AUC 都与独立的正负成对比较核对，两日全量与空间隔离组的中心 AUC、AP 和分母均复现旧值。量化输出中船类头每景仅有 18、15 个不同分值，AP 对并列和分组阳性比例敏感。该检验使用参考位置和继承的 xView3 类别，无法测出独立普查查准率、RD 整域性能或跨日期部署性能。[同像素读取程序](identity.py)

## 冠军模型的输入与划分

作者 1.0 版列出 12 个单模型与一个 1,304,877,218 字节集成；实读一个 79,101,113 字节单模型的头 32 字节，HTTP 206 与 ZIP 文件头均核对。B4 的配置和解耦头将单独的船类通道与中心、渔船和尺寸输出一起提供，配置输入顺序为 VH、VV。此处证实权重发布与模型机制，没有对冠军权重执行新推理。[官方权重](https://github.com/BloodAxe/xView3-The-First-Place-Solution/releases/tag/1.0) · [分类头](https://github.com/BloodAxe/xView3-The-First-Place-Solution/blob/9a9600e7dfbaa24ff5a72c81061fbbbfed865847/xview3/centernet/models/heads/decoupled_head.py) · [实际配置](https://github.com/BloodAxe/xView3-The-First-Place-Solution/blob/9a9600e7dfbaa24ff5a72c81061fbbbfed865847/configs/dataset/leaky_valid_4fold.yaml)

7 月两日、08-24、09-10 和三次原确认日期均在冠军所用官方 50 个 validation 场景中。V2S 的训练脚本遍历四折，分折器用距岸类别分层、按场景分组，每个场景进入三折拟合名单和一折内部验证。因此只凭 V2S 四个成员即可判断，全体集成对上述日期存在训练场景重叠。B4 实际公布四个权重，但此提交的脚本仅列出三折。两份示意折表在这七日给出的折号逐一不同，不能用它们认定某个特定单模型对某日期独立。R34 第 77 折亦把 8、9 月两日和原确认三日列入拟合。一个具备分类头的模型可以评测实验室留出场景，使用其蒸馏前仍要按实际训练名单排除目标航过。三次原确认日期仅核清单。[冠军拟合命令](https://github.com/BloodAxe/xView3-The-First-Place-Solution/blob/9a9600e7dfbaa24ff5a72c81061fbbbfed865847/scripts/v2s_unet_s2_full.sh) · [按场景分组的分折实现](https://github.com/BloodAxe/xView3-The-First-Place-Solution/blob/9a9600e7dfbaa24ff5a72c81061fbbbfed865847/xview3/dataset/splitters/validation.py) · [实查汇总](sources.json)

## 独立的自然非船来源

Fisser 发布的格陵兰冰山档案采用 CC BY 4.0，作者给出用于训练、验证与测试的影像和分割掩膜。只查 Sentinel-1 EW、GRDM、双水平极化分支。按完整文件名和掩膜后缀匹配，387 个影像记录、411 个掩膜记录得到 383 对精确配对，来自 2016–2024 年 115 个不同母产品。另有 4 个影像名及 28 个掩膜名未按此规则互配。文件名可追溯单次采集。每个像素的判读者数、处置争议的程序和未检保障尚未核实。[Fisser 原始数据及许可](https://doi.org/10.17632/2k7m8fwp3p.3) · [作者研究](https://doi.org/10.2139/ssrn.5946341) · [数据核验](iceberg.json)

按采集日期取最早四次不同的 2020 年前采集，每次取文件名排序后的首对，实际共读 3,414,216 字节。影像和掩膜通过发布端 SHA-256，四对 TIFF 均为同投影、同仿射网格，256×256、40 米像元。影像是三个衍生浮点通道，作者训练流程使用 HV、HH 和两者计算的特征。四幅共 146,527 个像素三通道全有效，掩膜中的 3,443 个冰山像素均有完整支持。其余位置可能包括冰、水和裁片无效区域。作者掩膜内的 HH 存储值中位数在四幅均高于其余有效像素，HV 仅一幅较高。四幅不足以估计类间可分性。冰山与北海研究中的固定设施类别、海况、极化和分辨率有实质差异，也没有相配的原生 RD 和船类标签。[作者波段处理](https://github.com/hfisser/IcebergSegmentation/blob/049a614dd000e65a1ea929389e474181bef00f66/UNet_models/S1UNet/s1-melange-unet.ipynb) · [匿名核对程序](iceberg.py)

复旦 FUSAR-Ship 的作者网站描述了高分三号 SAR 和 AIS 配对的船芯片，以及其他海面目标/杂波。核对作者页直接链接的 507,383,750 字节归档后，实际 5,360 个成员中 5,243 张 TIFF 都使用船样本前缀，分在 99 个含 TIFF 的末级目录。本次未找到据文件名可确认的强散射体、浮标或风电等负例目录。匿名范围读还核对两个有货船类别的真实 TIFF，各为 512×512、uint8。该链接足以验证成像船样本，文献的资源描述不足以认定这份实际归档还包含可用负例。[复旦官方发布](https://emwlab.fudan.edu.cn/resources/list.htm) · [归档核验](sources.json)

## 复算

在有普通两日历史聚焦输出的环境运行下列程序。各参数指定项目既有的普通材料或新建缓存。

```text
python identity.py --study <研究根> --output identity.json
python source_files.py --study <研究根> --archive-module <external_nonship_sources> --output sources.json
python iceberg.py --geodeps <已有地理依赖目录> --cache <本地缓存> --output iceberg.json
```

公开清单包括本页、PROTOCOL.md、三个程序和三个匿名 JSON 汇总。
