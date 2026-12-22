# RSI4EO HRSID-full 权重、划分与推理适配

[作者发布目录](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-full) · [训练说明](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/train/hrsid-full/README.md) · [任务定义](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/tasks/hrsid-full/README.md)

[作者模型卡](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO)把 HRSID 全标注方案的论文原系统记为 **68.68 mask AP**，重新训练后发布的检查点记为 **68.51 mask AP**。下面记录的是公开检查点的来源、适配方式和核验范围。两项数字都来自作者。用其中一部分模型、不同视角或不同合并规则跑出的成绩，应按实际配方另列。

## 工作目录

脚本中的 `--work` 指向本机私有工作目录。使用 [Hugging Face 的 hrsid-full 子目录](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-full)与 [GitHub 的任务划分](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/tree/main/tasks/hrsid-full/splits)。下载时保留原始字节，勿将 Git LFS 的指针文本当作模型。作者的 `SHA256SUMS` 用于原始目录布局。下面列出的本机文件只改了路径与文件名。

| 来源 | 本机位置 | 用途 |
|---|---|---|
| `hrsid-full/weights/<name>/ema.pth` | `work/<name>.pth` | 除下一行外的十个模型 |
| `hrsid-full/weights/sat_micro_full/ema_004000.pth` | `work/sat_micro_full.pth` | SAT 分块检测器使用此特定迭代 |
| `hrsid-full/weights/<name>/config.yaml` | `work/<name>.yaml` | 七份检测器配置，各自匹配同名权重 |
| [仓库树的 JSON 元数据](https://huggingface.co/api/models/UTokyo-Yokoya-Lab/RSI4EO/tree/main/hrsid-full?recursive=true) | `work/hf.json` | 完整条目数组，保留路径、普通 Git 对象摘要及 LFS 字节摘要 |
| [train.txt](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/tasks/hrsid-full/splits/train.txt) | `work/rs_train.txt` | 3,090 图，9,135 个实例，117 个场景 |
| [val.txt](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/tasks/hrsid-full/splits/val.txt) | `work/rs_val.txt` | 552 图，20 个完整留出场景 |
| [test.txt](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/tasks/hrsid-full/splits/test.txt) | `work/rs_test.txt` | 官方测试 1,962 图 |

训练列表每行只有原名，验证和测试列表另有匿名名。[data.py](data.py) 只取非空行的第一列，以原始 JPEG 文件名排序，再用换行符连接，不加尾部换行，按 UTF-8 求 SHA256。三个预期值分别固定在 `NAMES` 中。训练和验证名合并后须等于原训练标注的 3,642 个图像名。不要用上一轮的 FIT2937 或 DEV705 替代这些清单。

`--root` 指向 [HRSID 作者提供的 JPG 数据](https://github.com/chaozhong2010/HRSID)在本机的目录，供读取 `JPEGImages1.zip`、`JPEGImages2.zip` 和 `annotations/train2017.json`。此处图像总数固定为 5,604。测试入口还需要 `--manifest` 指向项目已核验的只含图像信息的清单，摘要固定在 `data.py` 的 `IMAGES` 中。该清单只用于由文件名主干对应原图 ID，必须与测试列表完全吻合。像素仍来自两个 JPG 包。此项额外的本机依赖不在权重目录中。

## 公开文件清单与核验范围

根据保存的公开仓库树元数据，11 份权重共 8,711,463,766 字节。下表的 SHA256 取自 `lfs.oid`。仓库树的 `oid` 与 `xetHash` 不能代替该值。表内名称就是本机文件名去掉扩展名后的部分。

| 名称 | 用途 | 上游文件名 | 预期权重 SHA256 |
|---|---|---|---|
| `grown_r101_full` | ResNet-101，整图 | `ema.pth` | `b469063de7871734076742b209d253abaafbbfa196e3030437b9e11f5fd39ccd` |
| `r101_full` | ResNet-101，整图，GN 卷积头 | `ema.pth` | `ba43dc293db97501d27a9a3b74dd3ec0eebbbb28b03e6274ba1432d2a4d3757a` |
| `sat_detector_fixed` | DINOv3 SAT，整图 | `ema.pth` | `9ae777e1018e45e99d620ca9f7593dcd78cf091b132b252d2faebea58b8b3c55` |
| `dinov2_detector_full` | DINOv2，整图 | `ema.pth` | `9c3c950bd95b7dc8f3e22f96b1f81342119ca45c8d12d8022fa647b00ed28e7a` |
| `r50_micro_full` | ResNet-50，384 分块 | `ema.pth` | `a6d95db912bf2e010c49684cb66710b8aaef17dd5f8d0c79ee5121d75a9577c9` |
| `dinov2_tiled_full` | DINOv2，512 分块 | `ema.pth` | `aba30e040ff18046111d8f6404e1432a434f60970892e883df72e69f0e10d4b9` |
| `sat_micro_full` | DINOv3 SAT，384 分块 | `ema_004000.pth` | `ba91c1c99d0c74ba588cc1eafb13c52273f213a5f69e479a31e371ee90a27c7c` |
| `refiner_r50_context_full` | 框提示 0，ResNet-50 | `ema.pth` | `e8fa87d3d712327af6519919b26f7c04da4094d18902d64237a7546dc90dfb83` |
| `refiner_r101_context_full` | 框提示 1，ResNet-101 | `ema.pth` | `14f64561450aac13cb62d236f504529ac6cc166c584c384ba43c537a20e423e7` |
| `refiner_dinov2_context_full` | 框提示 2，DINOv2 + ResNet-34 | `ema.pth` | `848c449903f9fbb8c87d3a5a011bb46235b1e732bb32d41cdc8d0a6254755475` |
| `pixel_raw_context_full` | 原图像素校正 | `ema.pth` | `6a0b5f3cb626107652a4a2cf6b61ed84b10647749580e889e3e2ca59ff4d8d68` |

七份检测器配置为普通 Git 文件。下表列出公开元数据中的 Git blob ID。需要复核时可以在本地对对应 YAML 执行 `git hash-object --no-filters <文件>`，保留原始换行。这里只列公开预期值。

| 本机配置 | 预期 Git blob ID |
|---|---|
| `grown_r101_full.yaml` | `5e80fe05aa582b0e7f4b12b3c4f40dbd5ca5ddc8` |
| `r101_full.yaml` | `bd8fff8a08224e5e81fac26b96395655f7866f04` |
| `sat_detector_fixed.yaml` | `9ff8ffbdce49903d4123e0933c15a61d0a6fc365` |
| `dinov2_detector_full.yaml` | `d3742057c2f2f886e3470a23a606ea6c0dacc63f` |
| `r50_micro_full.yaml` | `932d9715e744f4ea5c9a47af425d00bbc31afdf5` |
| `dinov2_tiled_full.yaml` | `e3a804aef59695f612c6b994c9d0bf3a7ff789e2` |
| `sat_micro_full.yaml` | `bd790c65a0a9c79cd4e2bace9026ce2e6a23072d` |

- 本机适配验收使用三个 ResNet 检测器、两个 DINOv2 检测器、两个 DINOv3 SAT 检测器及其对应 YAML，均已加载，分别在非方形合成输入上执行过前向。另做了矩形逆旋转、切片和无候选输出检查。合成例只用于核对形状、坐标范围、有限值、排序及运行路径。未将合成例计入真实数据评估。
- [boxes.py](boxes.py) 在建立检测器后校验权重 SHA256 是否等于 `hf.json` 中对应目录的 LFS 摘要。复用框缓存时校验权重摘要、图像数和清单摘要。该缓存检查没有覆盖 YAML、图像包字节和适配器源文件。若配置或代码有变，应另建输出目录并重算，避免复用旧框。
- 四份掩膜相关权重的公开摘要与 [models.py](models.py) 内的常量逐一吻合。该加载器在读取模型前核对本地 SHA256，匹配所有参数名和维度。框和掩膜加载器均使用 `weights_only=True`。哪些模型实际参加某次评估，以该次候选来源、推理记录和评测汇总为准。
- 作者目录另有 `inference.json`、`infer.py`、`d2_model.py`、`dino_backbone.py`、`refiner.py`、`pixel_refiner.py` 等文件提供原配方。当前适配直接读取上述扁平布局的权重和配置，未自动执行作者的 `run.sh`。

## 与作者实现的对应和差异

1. **环境与检测头。** [作者训练环境](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/train/hrsid-full/README.md)列有 Detectron2 0.6、PyTorch 2.14.1、torchvision 0.29.1、Transformers 5.19.0 等。本机检测自测使用 Python 3.10、PyTorch 2.10.0、torchvision 0.25.0、Transformers 5.1.0 和 OpenCV 4.11。用 [detector.py](detector.py) 在 torchvision 的 ResNet 上装载原残差块及推理统计，另行实现 FPN、RPN 和三级框回归。各级前景概率取平均，框取最终级，保留分数大于 0.01 的候选，NMS 阈值 0.5，每次检测上限 150。与作者的 `skip_detector_masks` 对应，检测器自带的掩膜头不参与推理。ROIAlignV2 按 FP32 坐标采样，主干使用 BF16 自动混合精度。
2. **混合骨干。** [det_dino.py](det_dino.py) 从发布的 EMA 内部读取 CNN、ViT 与投影权重。按本机 Transformers 的模块名映射注意力投影，严格装载 ViT。取第 6、12、18、24 个块输出的图像 token，与 ResNet 四层按配置中的固定系数 0.25 融合。DINOv2 去掉一个前缀 token，SAT 去掉五个。原作者脚本另从指定目录构造基础模型。本机按配置构造网络，无须另行联网取基础权重。配置参照 [DINOv2-L/14](https://huggingface.co/facebook/dinov2-large/blob/main/config.json) 和 [SAT 配置记录](https://huggingface.co/onnx-community/dinov3-vitl16-pretrain-sat493m-ONNX/blob/main/config.json)，未用 ONNX 替换检测权重。
3. **像素与旋转。** 原实现读彩色 JPEG 并按 RGB 处理。本机直接解码灰度，广播成三通道后分别标准化。检测时按短边缩放，右侧与下侧补至 32 的倍数。每次处理一幅图或一个切片。视角编号为逆时针旋转 90° 的次数，框逆映射至原图的连续像素边界坐标。作者允许多图同批，输入解码、批内填充、算子和数值精度都可能引起差异。没有在原 Detectron2 环境对同图逐框验证数值等价性。
4. **检测预算。** 作者 [HRSID-full 配方](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO/blob/main/hrsid-full/inference.json)对四个整图检测器采用三种短边 800、1,024、1,280 与四个旋转的全部组合。另有三个分块检测器以 1,024 短边跑四个方向。分块宽度 384 或 512，重叠 128，在人工边界保留 12 像素保护带。对 800 方图，整图需 48 次前向，分块另需 88 次，共 136 次检测器前向。本地 [proposals.py](proposals.py) 的 `fast`、`r`、`mix`、`hybrid`、`rr`、`plus` 是按预算挑选的子集。例如 `r` 是两份 ResNet 各四个尺度与旋转的配对，共 8 次。`hybrid` 另加两个混合骨干各两次，共 12 次。`plus` 还加一份 R50 分块视角，九片合计后为 21 次。不能将这些配置称为复现完整七模型的分数。聚类按框 IoU 大于 0.55 合并，每个来源只累计最高分支持，最多 180 簇，之后再按实际 `--floor` 截断。作者的默认候选分数下限为 0.001，本地脚本默认 0.015。
5. **掩膜。** [refine.py](refine.py) 将灰度与框高斯提示组合，默认取 256 方形裁剪并按四方向平均。三种提示模型按 ResNet-50、ResNet-101、DINOv2 的顺序排列，传给像素校正器前按 1∶1∶2 融合，写回时两轴均偏移 −0.5 像素。原图校正窗口 128×128。本地中间概率以 FP16 保存，裁剪插值、分批与中间舍入均可能影响结果。`local` 为项目另训的分支，不在作者权重清单内。

## 许可与发布边界

[RSI4EO 作者的许可说明](https://huggingface.co/UTokyo-Yokoya-Lab/RSI4EO#license)与[代码许可原文](https://github.com/Yokoya-Lab-UTokyo/RSI4EO/blob/main/LICENSE)分别适用于权重和软件。本文记录了本项目对推理实现、输入方式与计算预算的修改。

- 上游代码采用 MIT，版权为 Copyright (c) 2026 The RSI4EO Authors。若分发上游代码的副本或实质部分，须保留版权与完整许可声明。
- HRSID-full 发布权重采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，限非商业用途。分享或改编时按许可署名、提供许可链接、说明更改，并遵守其他适用条款。
- 作者将 HRSID-full 列为使用 DINOv3 的方案，另受 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) 约束。研究发表时须注明 DINO 材料的使用。再分发相关材料或衍生物时须附协议并遵守用途限制。若直接取得 [Meta SAT-493M 基础模型](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)，按该仓库的访问与许可流程办理。
- 其余基础模型和数据集保留各自许可。本项目发布代码、来源说明与聚合核验信息，权重、图像、标注、逐图预测和运行缓存留在本机。
