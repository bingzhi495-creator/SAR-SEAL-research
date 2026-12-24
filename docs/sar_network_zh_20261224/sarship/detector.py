"""通用检测器与大船检测器的共同结构、候选框解码和多视角投票。

ScaleNet.forward 接收归一化的单通道批量张量，可直接用于训练。
boxes_for 接收一幅原生灰度图，返回供查询打分与实例裁剪使用的候选框。
两个检测器分别构建、分别加载。大船的两个尺度组共用同一个 wide 实例。
"""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50
from torchvision.ops import nms


# 检测网格步长与对数宽高编码基准，训练和解码必须共用这两个常数。
STRIDE = 4
MEAN = 28.0
SCALES = (800, 1024, 1280, 640)
MIN_SCORE = 0.005
RESNET_SHA256 = "0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a"


def conv(a, b, k=3, s=1, groups=1):
    """保持奇数卷积核的中心对齐，卷积后的平移由批归一化承担。"""
    return nn.Sequential(
        nn.Conv2d(a, b, k, s, k // 2, bias=False, groups=groups),
        nn.BatchNorm2d(b),
        nn.SiLU(inplace=True),
    )


class Mix(nn.Module):
    """瓶颈残差块。将中间通道减半，在恢复通道后交错两组特征。"""

    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            conv(c, c // 2, 1),
            conv(c // 2, c // 2),
            nn.Conv2d(c // 2, c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.ChannelShuffle(2),
        )

    def forward(self, x):
        return F.silu(x + self.net(x))


class ScaleNet(nn.Module):
    """以 SAR 纹理调制四级语义特征，耦合前景、中心、定位质量和边界框预测。

    init 留空时只构建网络，推理时再加载完整检测器的 state_dict。
    复现通用检测器训练时可传入实验使用的 ImageNet ResNet-50 权重路径。
    wide 分支从已训练的通用检测器完整参数开始微调。
    """

    def __init__(self, init=None):
        super().__init__()
        enc = resnet50(weights=None)
        if init is not None:
            if sha256(Path(init).read_bytes()).hexdigest() != RESNET_SHA256:
                raise ValueError("ResNet-50 初始化权重与实验版本不符")
            enc.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
        del enc.fc, enc.avgpool
        self.enc = enc

        # 浅层纹理分支保留 1/4 分辨率。语义分支在各自原分辨率投影到 96 通道。
        self.texture = nn.Sequential(conv(6, 32, 3, 2), conv(32, 32), conv(32, 48, 3, 2), Mix(48))
        self.lat = nn.ModuleList(
            nn.Sequential(conv(d, 96, 1), conv(96, 96)) for d in (256, 512, 1024, 2048)
        )
        # 四个尺度各提供一张空间响应图，纹理分支对四张图分别提供局部偏置。
        self.offer = nn.ModuleList(nn.Conv2d(96, 1, 1) for _ in range(4))
        self.local = nn.Conv2d(48, 4, 1)
        self.merge = nn.Sequential(conv(144, 112), Mix(112), conv(112, 96))

        # 一个检测网格位置对应前景图的 2×2 子块，因此 fill 输出四个通道。
        self.fill = nn.Sequential(conv(96, 64), nn.Conv2d(64, 4, 1))
        self.align = nn.Sequential(conv(100, 96), conv(96, 80))
        self.centers = nn.Sequential(conv(80, 64), nn.Conv2d(64, 2, 1))
        self.bounds = nn.Sequential(conv(80, 64), nn.Conv2d(64, 4, 1))
        with torch.no_grad():
            # 初始中心先验偏向背景，仅作用于第一个输出通道。
            self.centers[-1].bias[0] = -4

    def forward(self, x):
        """输入 [B,1,H,W]，值域 [0,1]。实际训练与推理边长均为 32 的倍数。

        输出依次为步长 4 的两通道中心和质量 logits、步长 4 的四通道
        (Δx, Δy, log(w/28), log(h/28)) 以及步长 2 的单通道前景 logits。
        """
        # 先压缩强散射的动态范围，再计算水平、垂直均值和局部亮区响应。
        # 两个轴向均值排除边界补零，3×3 亮区均值则沿用默认的计数规则。
        log_x = torch.log1p(8 * x)
        h = F.avg_pool2d(log_x, (1, 9), 1, (0, 4), count_include_pad=False)
        v = F.avg_pool2d(log_x, (9, 1), 1, (4, 0), count_include_pad=False)
        bright = F.avg_pool2d(torch.sigmoid(2 * (log_x - 1)), 3, 1, 1)
        planes = torch.cat([x, log_x, log_x - h, log_x - v, bright, (h - v).abs()], 1)
        tex = self.texture(planes.contiguous(memory_format=torch.channels_last))

        # 灰度复制后采用预训练主干对应的三组均值、标准差。channels_last
        # 仅指定物理存储布局，张量维度顺序依然为 [B,C,H,W]。
        grey = torch.cat(((x - .485) / .229, (x - .456) / .224, (x - .406) / .225), 1)
        enc = self.enc
        y = enc.conv1(grey.contiguous(memory_format=torch.channels_last))
        y = enc.maxpool(enc.relu(enc.bn1(y)))

        # C2 至 C5 的步长依次为 4、8、16、32。投影后直接在同一个网格上
        # 沿尺度维做 softmax，权重随空间位置变化，并在每个位置跨通道共享。
        features, gates = [], []
        for block, lat, gate in zip(
            (enc.layer1, enc.layer2, enc.layer3, enc.layer4), self.lat, self.offer
        ):
            y = block(y)
            z = lat(y)
            if z.shape[-2:] != tex.shape[-2:]:
                z = F.interpolate(z, size=tex.shape[-2:], mode="bilinear", align_corners=False)
            features.append(z)
            gates.append(gate(z))
        coeff = (torch.cat(gates, 1) + self.local(tex)).softmax(1)
        # 四路各保留 0.05 的权重下限，归一化总和为 0.8 + 4×0.05 = 1。
        mix = sum(t * (.8 * coeff[:, j:j + 1] + .05) for j, t in enumerate(features))
        y = self.merge(torch.cat([tex, mix], 1))

        # 四路前景概率参与检测头计算，未做 detach，检测梯度可回流到 fill。
        # 另将原始四路 logits 按子像素重排，提供独立的前景监督。
        fg = self.fill(y)
        y = self.align(torch.cat((y, fg.sigmoid()), 1))
        return self.centers(y), self.bounds(y), F.pixel_shuffle(fg, 2)


@lru_cache(maxsize=8)
def _offsets(device):
    """中心排在第 0 位，后续计算用它作为邻域 IoU 的参照框。

    按设备缓存两个偏移张量，预热后捕获 CUDA 图时无需再从主机复制。
    """
    return torch.tensor(
        [[0, -1, 0, 1, -1, 1, -1, 0, 1], [0, -1, -1, -1, 0, 0, 1, 1, 1]],
        device=device,
    ).unbind()


def _lattice(cls, reg):
    """每个旋转视角提取 192 个局部峰值，再用周围 3×3 预测修正坐标。"""
    n, _, h, w = cls.shape
    raw = cls.float()
    obj = raw[:, 0]
    q = raw[:, 1].sigmoid()
    conf = (2 * obj).sigmoid() * q
    # 先在中心响应上找峰值，再按联合置信度选取，二者用途不同。
    peaks = obj == F.max_pool2d(obj[:, None], 3, 1, 1)[:, 0]
    score, ix = conf.masked_fill(~peaks, 0).flatten(1).topk(192, dim=1)
    ax, ay = _offsets(ix.device)
    sx = (ix % w)[:, :, None] + ax
    sy = (ix // w)[:, :, None] + ay
    valid = (sx >= 0) & (sy >= 0) & (sx < w) & (sy < h)

    # 越界索引先截断以便安全读取，计算投票权重时再乘 valid 排除。
    b = torch.arange(n, device=ix.device)[:, None, None]
    flat = b * h * w + sy.clamp(0, h - 1) * w + sx.clamp(0, w - 1)
    deltas = reg.float().permute(0, 2, 3, 1).reshape(-1, 4)[flat]
    centers = (torch.stack([sx, sy], dim=-1) + .5 + deltas[..., :2]) * STRIDE
    extent = MEAN * deltas[..., 2:].clamp(-3., 3.5).exp()
    low, high = centers - .5 * extent, centers + .5 * extent

    # 邻居与中心框重叠过低时不投票，避免相邻舰船的几何位置互相拉动。
    overlap = (
        torch.minimum(high, high[:, :, :1]) - torch.maximum(low, low[:, :, :1])
    ).clamp_min(0).prod(-1)
    area = extent.prod(-1)
    iou = overlap / (area + area[:, :, :1] - overlap).clamp_min(1e-5)
    weights = valid * obj.flatten()[flat].sigmoid().pow(3) * q.flatten()[flat].square() * iou.square()
    weights = weights.masked_fill(iou < .45, 0)
    weights = weights / weights.sum(2, keepdim=True).clamp_min(1e-12)
    xy = (torch.cat([low, high], -1) * weights.unsqueeze(-1)).sum(dim=2)
    return torch.cat([xy, score.unsqueeze(-1)], -1)


def lattice(net, x, sizes, turns):
    """仅含张量运算，可由调用者按网络、尺度组合和旋转次数缓存 CUDA 图。"""
    base = x.float()[None, None] / 255.
    blocks = []
    for side in sizes:
        image = base if side == 800 else F.interpolate(
            base, size=(side, side), mode="bilinear", align_corners=False
        )
        batch = torch.cat([image.rot90(k, (-2, -1)) for k in range(turns)], dim=0)
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=x.is_cuda, cache_enabled=False
        ):
            cls, reg, _ = net(batch)
        blocks.append(_lattice(cls, reg))
    return torch.stack(blocks)


def _invert(boxes, k, side):
    """缩放到 800 网格并逆转 k 次 90° 旋转。框坐标表示边界，反射常数为 800。"""
    out = boxes[boxes[:, 4] >= MIN_SCORE].copy()
    if not len(out):
        return out
    out[:, :4] *= 800. / side
    out[:, :4] = out[:, :4].clip(0., 800.)
    for _ in range(k):
        out[:, :4] = np.column_stack([800 - out[:, 3], out[:, 0], 800 - out[:, 1], out[:, 2]])
    out = out[(out[:, 2] > out[:, 0]) & (out[:, 3] > out[:, 1])]
    t = torch.from_numpy(out)
    pick = nms(t[:, :4].contiguous(), t[:, 4].contiguous(), .52).numpy()
    return out[pick[:100]]


def fuse(rows):
    """跨视角融合。每个保留中心在每个视角最多接收一个支持框。"""
    if len(rows) == 1:
        return rows[0].tolist()
    boxes = np.concatenate(rows)
    if not len(boxes):
        return []
    ids = np.repeat(np.arange(len(rows)), [len(d) for d in rows])
    a = torch.from_numpy(boxes)
    selected = nms(a[:, :4].contiguous(), a[:, 4].contiguous(), .48).numpy()

    # 用所有框与保留框的 IoU 矩阵建立归属，跨视角抑制掉的框仍可参与投票。
    xy = boxes[:, :4]
    peak = xy[selected]
    area = (xy[:, 2:] - xy[:, :2]).prod(1)
    common = np.minimum(xy[:, None, 2:], peak[None, :, 2:]) - np.maximum(xy[:, None, :2], peak[None, :, :2])
    inter = common.clip(min=0).prod(-1)
    iou = inter / (area[:, None] + area[None, selected] - inter).clip(min=1.e-7)
    target = iou.argmax(1)
    match = iou[np.arange(len(iou)), target]

    # 同一归属与视角下，只选 IoU × 置信度最大的框。稳定排序保留相同分数的顺序。
    slots = target * len(rows) + ids
    rank = np.argsort(-match * boxes[:, 4], kind="stable")
    keep = rank[np.unique(slots[rank], return_index=True)[1]]
    keep = keep[match[keep] >= .48]
    scores = boxes[keep, 4]
    idx = target[keep]
    wt = scores ** 1.5

    def add(values):
        return np.bincount(idx, weights=values, minlength=len(selected))

    # 位置按有效票归一化，平均分的分母却是全部视角数，漏检的视角贡献零分。
    denom = add(wt)
    coords = np.column_stack([add(wt * xy[keep, j]) / denom for j in range(4)])
    mean = add(scores) / len(rows)
    agree = add(wt * match[keep]) / denom
    conf = (.8 * mean + .2 * boxes[selected, 4]) * (.7 + .3 * agree)
    order = np.argsort(-conf, kind="stable")[:100]
    output = np.column_stack((coords, conf))[order]
    output[:, :4] = output[:, :4].clip(0, 800)
    if not np.isfinite(output).all() or not np.all(output[:, 2:4] > output[:, :2]):
        raise FloatingPointError("多视角融合产生非有限值或空框")
    return output[output[:, 4] >= MIN_SCORE].tolist()


@torch.inference_mode()
def boxes_for(net, gray, sizes=SCALES, turns=2, run=None):
    """从单个检测器得到按分数降序排列的 [x1,y1,x2,y2,score] 列表。

    sizes 保留调用方指定的顺序。turns=2 包括原图和逆时针 90° 两个视角。
    可选 run(key, x, op) 在相同设备上执行 op(x)，供外部管理 CUDA 图缓存。
    """
    if gray.dtype != np.uint8 or gray.shape != (800, 800):
        raise ValueError("检测器要求输入 800×800 的 uint8 灰度图")
    if net.training:
        raise ValueError("推理前请调用检测器的 eval()")
    sizes = tuple(sizes)
    if (turns not in range(1, 5) or not sizes or len(set(sizes)) != len(sizes)
            or any(side < 64 or side % 32 for side in sizes)):
        raise ValueError("旋转次数需为 1~4，边长需互异且为不小于 64 的 32 的倍数")
    device = next(net.parameters()).device
    x = torch.from_numpy(np.ascontiguousarray(gray)).to(device)

    def op(t):
        return lattice(net, t, sizes, turns)

    result = op(x) if run is None else run((id(net), sizes, turns), x, op)
    raw = result.cpu().numpy()
    if not np.isfinite(raw).all():
        raise FloatingPointError("检测器输出中存在非有限值")
    rows = fuse([_invert(raw[i, k], k, side) for i, side in enumerate(sizes) for k in range(turns)])

    # 从检测框网格换到实例裁剪使用的坐标约定。仅右、下界加一，并限制在图内。
    # 每个尺度组在这里独立筛选，后续大船分支和通用分支才会按掩膜合并。
    for row in rows:
        row[2] = min(800., row[2] + 1.)
        row[3] = min(800., row[3] + 1.)
    return sorted((row for row in rows if row[4] >= .02), key=lambda row: -row[4])[:100]
