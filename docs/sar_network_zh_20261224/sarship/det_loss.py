"""检测器的样本裁剪、中心分配及联合损失。通用检测器和 wide 使用相同的损失。"""

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .detector import MEAN, STRIDE


SIDE = 384


def encode_targets(boxes_by_image, side=SIDE, device="cpu"):
    """将各图的 [x1,y1,x2,y2] 像素框编码到步长 4 的中心预测网格。

    返回一维 int64 索引 ix 和 [K,5] 的浮点目标，每行是相对网格中心的
    两个偏移、像素宽高及软标签权重。ix 按 [批次,行,列] 的次序展平。
    输入需先完成裁剪、缩放和翻转，与送入网络的方形图块对齐。
    """
    if side <= 0 or side % STRIDE:
        raise ValueError("图块边长应为检测步长的正整数倍")
    pieces = []
    for i, rows in enumerate(boxes_by_image):
        if not len(rows):
            continue
        boxes = np.asarray(rows, dtype=np.float32).reshape(-1, 4)
        # 宽窗口缩放到 384 时，float32 舍入可能把右界推到 384.00003。
        # 翻转也会把同样的误差带到左界，允许一个末位单位且不改变原始值。
        tol = np.spacing(np.float32(side))
        if (not np.isfinite(boxes).all() or np.any(boxes < -tol) or np.any(boxes > side + tol)
                or np.any(boxes[:, 2:] <= boxes[:, :2])):
            raise ValueError("监督框必须位于图块内且宽高为正")
        pieces.append(np.column_stack((np.full(len(boxes), i), boxes)))
    if not pieces:
        raise ValueError("该批次没有有效框，需要重新采样")
    rows = np.concatenate(pieces)
    grid = side // STRIDE
    center = (rows[:, 1:3] + rows[:, 3:5]) / (2 * STRIDE)
    size = rows[:, 3:5] - rows[:, 1:3]

    # 对每个真实框考察中心附近的 5×5 个网格，按宽高分别调整影响半径。
    yy, xx = np.mgrid[-2:3, -2:3]
    offsets = np.stack((xx.ravel(), yy.ravel()), 1)
    cell = center.astype("i")[:, None, :] + offsets
    dx = center[:, None, :] - (cell + .5)
    radius = np.clip(size[:, None, :] / (STRIDE * 5), .64, 1.6)
    dist = ((dx / radius) ** 2).sum(2)
    rr, cc = np.where((dist <= 2.45) & (cell >= 0).all(2) & (cell < grid).all(2))
    col, line = cell[rr, cc].T
    ix = (rows[rr, 0].astype("i") * grid + line) * grid + col
    weight = np.exp(-.5 * dist[rr, cc])

    # 多艘船同时命中同一格时，只监督归一化距离最小的那一艘。
    best = np.argsort(-weight)
    uniq, first = np.unique(ix[best], return_index=True)
    keep = best[first]
    targets = np.column_stack((dx[rr, cc], size[rr], weight))[keep].astype("f")
    return torch.from_numpy(uniq.astype("int64")).to(device), torch.from_numpy(targets).to(device)


def objective(pred, fg, ix, targets):
    """pred 为 ScaleNet 的三个输出。fg 为 [B,1,H/2,W/2] 的 0~255 前景覆盖图。

    网络可在 BF16 自动混合精度下运行。退出自动混合精度上下文后调用本函数，
    使损失和 IoU 的计算使用 FP32。ix 和 targets 由 encode_targets 给出。
    """
    cls, reg, seg = [z.float() for z in pred]
    weight = targets[:, 4]
    den = weight.sum().clamp_min(1)

    # 中心热图同时监督正负网格，中心附近软标签越高，负样本惩罚越弱。
    heat = cls[:, 0].flatten()
    t = torch.zeros_like(heat)
    t[ix] = weight
    p = heat.sigmoid()
    center = (F.softplus(-heat) * (1 - p).square() * t
              + F.softplus(heat) * p.square() * (1 - t).pow(4)).sum() / den

    # 在以真值框中心为原点的坐标系中求交。中心差以像素表示，
    # 宽高解码的截断范围和推理保持一致，以限制指数函数的输出。
    box = reg.permute(0, 2, 3, 1).reshape(-1, 4)[ix]
    shift = (box[:, :2] - targets[:, :2]) * STRIDE
    logsize = box[:, 2:].clamp(-3., 3.5)
    sizes = MEAN * logsize.exp()
    truth = targets[:, 2:4]
    lo = torch.maximum(shift - .5 * sizes, -.5 * truth)
    hi = torch.minimum(shift + .5 * sizes, .5 * truth)
    common = (hi - lo).clamp_min(0).prod(1)
    union = sizes.prod(1) + truth.prod(1) - common
    iou = common / union.clamp_min(.001)

    # 无交集时 IoU 不能提供有效位置梯度，中心偏移和对数宽高另有平滑 L1 监督。
    err = F.smooth_l1_loss(shift / STRIDE, torch.zeros_like(shift), beta=.25, reduction="none").sum(1)
    wherr = F.smooth_l1_loss(logsize, (truth / MEAN).log(), beta=.12, reduction="none").sum(1)
    location = ((2 * (1 - iou) + .7 * err + .8 * wherr) * weight).sum() / den

    # 质量头拟合当前预测框的 IoU。停止目标端梯度，避免质量项反向改变回归目标。
    q = F.binary_cross_entropy_with_logits(cls[:, 1].flatten()[ix], iou.detach(), reduction="none")
    quality = (q * weight).sum() / den

    # 整批像素一起计算 Dice，保留边界的分数覆盖率。此处监督所有船体的并集。
    t = fg.float() / 255
    bce = F.binary_cross_entropy_with_logits(seg, t)
    prob = seg.sigmoid()
    dice = 1 - (2 * (prob * t).sum() + 1) / (prob.sum() + t.sum() + 1)
    return center + location + .5 * quality + .5 * (dice + 5 * bce)


class DetectorSampler:
    """从训练图像中抽取含上下文的图块。传入 areas 时启用 wide 大船采样。

    images 是 N×800×800 的 uint8 原图，foreground 是 N×400×400 的 uint8
    前景图，由掩膜并集乘 255 后用 INTER_AREA 缩小一半得到。boxes 按图存储
    有效掩膜外接框 [x1,y1,x2,y2]，areas 是同顺序的原始标注面积（像素数）。
    通用训练用 seed=8201。首组 wide 微调用 seed=9201 并提供 areas。
    """

    def __init__(self, images, foreground, boxes, seed=8201, areas=None):
        count = len(boxes)
        if (images.shape != (count, 800, 800) or foreground.shape != (count, 400, 400)
                or images.dtype != np.uint8 or foreground.dtype != np.uint8):
            raise ValueError("训练图像、前景图与外接框的维度或类型不匹配")
        self.rng = np.random.default_rng(seed)
        self.x, self.y = images, foreground
        self.box = [np.asarray(row, "f").reshape(-1, 4) for row in boxes]
        self.objects = [(i, (x + u) / 2, (y + v) / 2)
                        for i, row in enumerate(self.box) for x, y, u, v in row]
        if not self.objects:
            raise ValueError("训练集未包含有效实例")
        self.wide = areas is not None
        if self.wide:
            if len(areas) != count or any(len(row) != len(a) for row, a in zip(self.box, areas)):
                raise ValueError("请先同步过滤空掩膜及其标注面积")
            self.big, self.long = [], []
            for i, row in enumerate(self.box):
                for b, area in zip(row, areas[i]):
                    if area >= 9216:
                        self.big.append((i, b))
                    x, y, u, v = map(int, b)
                    if max(u - x, v - y) >= 110:
                        self.long.append((i, b))
            if not self.big or not self.long:
                raise ValueError("wide 采样需同时具有大面积和长边目标")

    def _window(self):
        r = self.rng
        if self.wide:
            # 23% 大面积船、17% 长边船、20% 整景、40% 常规采样。
            u = r.random()
            if u < .4:
                pool = self.big if u < .23 else self.long
                i, (x, y, x1, y1) = pool[r.integers(len(pool))]
                side = int(r.choice([544, 640, 704, 768, 800]))
                side = min(800, max(side, int(max(x1 - x, y1 - y) * 1.25 + 1)))
                side += side % 2

                def origin(lo, hi):
                    start, stop = max(0, hi - side), min(800 - side, lo)
                    if start > stop:
                        return int(np.clip((lo + hi - side) * .5, 0, 800 - side)) // 2 * 2
                    return int(r.uniform(start, stop)) // 2 * 2

                return i, origin(x, x1), origin(y, y1), side
            if u < .6:
                return int(r.integers(len(self.box))), 0, 0, 800

        # 常规模式下 78% 以已有目标为参考，剩余随机取窗。起点取偶数，
        # 保证原图与步长 2 的前景图能使用相同的裁剪边界。
        side = int(r.choice((224, 256, 288, 320, 320, 320, 352, 384, 448, 512)))
        if r.random() < .78:
            i, cx, cy = self.objects[r.integers(len(self.objects))]
            xy = np.array([cx, cy]) - r.uniform(.14, .86, size=2) * side
            x, y = np.clip(xy, 0, 800 - side).astype(int)
        else:
            i = r.integers(len(self.x))
            x, y = r.integers(0, 801 - side, size=2)
        return i, (x // 2) * 2, (y // 2) * 2, side

    def crop(self):
        i, x, y, side = self._window()
        patch = self.x[i, y:y + side, x:x + side]
        fg = self.y[i, y // 2:(y + side) // 2, x // 2:(x + side) // 2]
        b = (self.box[i] - np.array([x, y, x, y], "f")).clip(0, side) * (SIDE / side)
        b = b[np.min(b[:, 2:] - b[:, :2], axis=1) >= 2]
        if side != SIDE:
            patch = cv2.resize(patch, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)
            fg = cv2.resize(fg, (SIDE // 2, SIDE // 2), interpolation=cv2.INTER_LINEAR)

        # 三位随机码依次控制水平翻转、垂直翻转与转置，框和两张图同步变换。
        flip = self.rng.integers(8)
        if flip & 1:
            patch, fg = patch[:, ::-1], fg[:, ::-1]
            b[:, [0, 2]] = SIDE - b[:, [2, 0]]
        if flip & 2:
            patch, fg = patch[::-1], fg[::-1]
            b[:, [1, 3]] = SIDE - b[:, [3, 1]]
        if flip & 4:
            patch, fg = patch.T, fg.T
            b = b[:, [1, 0, 3, 2]]
        return patch, fg, b

    def batch(self, n, device="cpu"):
        """返回 im, fg, ix, targets。im 仍为 uint8，训练增益和归一化在外部完成。"""
        im = np.empty((n, 1, SIDE, SIDE), "u1")
        fg = np.empty((n, 1, SIDE // 2, SIDE // 2), "u1")
        for _ in range(100):
            boxes = []
            for i in range(n):
                im[i, 0], fg[i, 0], b = self.crop()
                boxes.append(b)
            if any(len(row) for row in boxes):
                ix, targets = encode_targets(boxes, SIDE, device)
                return torch.from_numpy(im).to(device), torch.from_numpy(fg).to(device), ix, targets
        raise ValueError("连续 100 批未采到有效框，请检查标注及图像尺寸")
