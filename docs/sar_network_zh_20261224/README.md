# TG-ShipNet 舰船实例分割网络

本目录包含 HRSID 论文主配置的完整推理流程、可训练模块、损失、检测采样器和单步训练自检。每个组件都是普通 PyTorch 代码，无需旧工程、RF-DETR、DINO、模型下载服务或预先保存的候选框。默认使用第一组大船权重。本文名称对应当前实现，未改动历史权重中的键名。

## 直接使用

推荐 Python 3.10。原测试环境为 PyTorch 2.10.0+cu130、torchvision 0.25.0+cu130、NumPy 1.26.4、OpenCV 4.11、pycocotools 2.0.11、RTX 3090 Ti。先按设备选择匹配的 PyTorch 构建版本。带权重的本地交付包解压后，进入含 infer.py 的目录，使用自己的 800×800 灰度切片。输出目录需为新目录。

```powershell
python -m pip install -r requirements.txt
python infer.py "切片.png" --device cuda --out result_gpu
python infer.py "切片目录" --device cuda --graphs --out result_many
python infer.py "切片.png" --device cpu --main-only --out result_cpu
python train_step.py --device cpu
```

也可以通过 Python 直接调用。加载一次，按顺序逐图传入。CUDA 推理使用 BF16 自动混合精度。CPU 用 FP32 卷积，部分中间掩膜仍按原设计存为 FP16，数值可以不同。图缓存仅用于 CUDA，同一模型应在同一流串行调用。改变参数或设备后应重建缓存。

```python
from pathlib import Path
from infer import read_gray
from sarship import TGShipNet

net = TGShipNet.from_pretrained("weights", device="cuda", graphs=True)
rows = net(read_gray(Path("切片.png")), image_id=100, variant="half_trim")
print(net.counts(), len(rows))
```

每张图生成一份 COCO 实例列表和一张预测叠加图，images.json 记录编号与文件名。列表每项有 image_id、category_id、score、segmentation，类别固定为 1。用 pycocotools.mask.decode(row["segmentation"]) 解码掩膜。默认 0.30 只控制显示与终端计数，JSON 保留完整输出。编号由 --image-id 起递增，正式评分应按标注映射真实编号。原图若非 800×800，需自行完成适配与坐标还原，入口不会静默拉伸。

## 对照论文阅读

|简写|代码入口与职责|参数量|
|---|---|---:|
|TGD|[detector.py](sarship/detector.py) 的 ScaleNet，纹理引导的尺度融合、中心预测、视图投票|24,831,154|
|NCR|[query.py](sarship/query.py) 的 CandidateQuery，环带统计和邻域交互，三个模型取概率均值|3 × 40,817|
|DGS、ILS|[segmentation.py](sarship/segmentation.py) 的 DualGrid 与 Support，双栅格和各向同性线支撑|25,812,231|
|NBR|同文件 Boundary，原图局部法向位移与残差|64,900|
|LSB|[model.py](sarship/model.py) 的 large_ships 和 [large.py](sarship/large.py)，独立 TGD 与 DGS，两组尺度复用|50,643,385|

建议先读 [TGShipNet.forward](sarship/model.py)。通用路径先在全部框上执行 NCR，再筛框，由 [masks.py](sarship/masks.py) 构造提示与回投坐标，[decode.py](sarship/decode.py) 完成轮廓、去重与分数校准。LSB 独立执行，通用候选为空也会检查大船。合并后每张图最多 100 个实例。单主路 TG-ShipNet-G 共 50,830,736 个参数，完整 TG-ShipNet 共 101,474,121 个。171.11 M 扩展对照使用另一套模型组合，未混入本包。

[配置](sarship/config.py) 中 half_trim 是论文主配置，通用检测四尺度各两视图，分割两视图，筛选阈值 0.07。graph 保留四个分割视图且不筛选。half、trim 分别只减少视图、只筛选，single 仅保留一个通用分割视图。quick 采用原尺度四旋转检测。adaptive 根据灰度纹理切换。--graphs 独立控制 [CUDA 图缓存](sarship/graph.py)，--main-only 关闭 LSB，均不修改权重。

## 训练与权重

[train_step.py](train_step.py) 给出输入形状、各阶段前向、损失、分组学习率、梯度裁剪和单步 AdamW 更新。运行自检仅生成合成输入，不覆盖权重。真实训练时按阶段准备数据，复用优化器，按训练步调整学习率并进行移动平均。[检测监督和采样](sarship/det_loss.py)、[分割及边界监督](sarship/mask_loss.py)、[评分器软目标](sarship/query.py) 都可独立调用。完整历史训练还需要原始数据划分、离线样本和训练调度，本包不执行一键重训。

|阶段|种子|步数|批量|初始化和训练输入|
|---|---|---:|---:|---|
|通用 TGD|8201|10500|8|ImageNet ResNet-50，384×384 裁窗|
|通用 DGS|8113|9600|20|独立 ImageNet ResNet-50，五通道 160×160 裁窗|
|NCR|9101、9102、9103|各 1200|128|冻结检测器生成 28103 个候选，每次独立初始化|
|NBR|8302|4000|24|8901 个窗口，训练先验来自基础双栅格模型，部署先验来自含 ILS 的 DGS|
|LSB 检测|9201|1600|8|通用 TGD 权重，增加大船、长框和整图采样|
|LSB 分割|9513|1000|16|通用 DGS 权重，增加长框采样及完整性监督|

公开版本不含数据和权重。本机完整版的 weights 子目录含八份独立 state_dict，文件名、参数量和 SHA-256 见[清单](sarship/weights.json)。单主路仅需 detector、mask、edge 和三份 query 权重。自训可用相同文件名和 --custom-weights，仍会核对键名及形状。仅加载可信文件。

## 输出核验

[核验记录](parity.json) 对应第一组大船权重。72 张 HRSID 验证图上，half_trim、quick、graph 各自与原在线实现逐图一致。另对 1962 张历史测试图重新在线推理，以原有通用预测、两组大船预测和原始融合规则还原参考结果。half_trim 的 49401 项输出（含低分项）顺序、掩膜和分数完全一致。未读取测试标签来调整模型。这是实现一致性检查，不能替代独立测试和精度评价。CPU 单图推理与六类模块的单步梯度检查另行通过。

若有按上述格式保留的参考目录，可运行 `python verify.py --images 切片目录 --reference 参考目录 --device cuda --graphs`。参考图序号、输入字节、权重和推理配置均应相同。测试机器或软件版本变化有可能引起浮点差异。
