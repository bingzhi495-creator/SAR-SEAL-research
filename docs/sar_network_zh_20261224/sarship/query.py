"""候选重评分。三个独立训练的模型读取相同的局部图像、框几何和邻域关系。

本文件的坐标一律为原图半开区间 [x0, y0, x1, y1)，末列为检测置信度。
邻域必须在单张图内构造。先裁剪掉低分候选会改变邻接关系和最终评分。
"""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


K = 6
SIDE = 32
SEEDS = (9101, 9102, 9103)
KEYS = ("image", "geom", "neighbors", "relation", "valid")


def iou(box, other):
    """计算 N×M 个框交并比，可忽略输入的分数列。"""
    lo = np.maximum(box[:, None, :2], other[None, :, :2])
    hi = np.minimum(box[:, None, 2:4], other[None, :, 2:4])
    inter = (hi - lo).clip(0).prod(2)

    def area(t):
        return (t[:, 2:4] - t[:, :2]).prod(1)

    return inter / (area(box)[:, None] + area(other)[None, :] - inter).clip(.001)


def features(gray, boxes):
    """为一张图的非空候选集构造五种输入。boxes 应为 float32 的 N×5 数组。"""
    w = (boxes[:, 2:4] - boxes[:, :2]).clip(2)
    c = (boxes[:, 2:4] + boxes[:, :2]) * .5

    # 分别以 2.8 倍框宽、框高采样。减半个像素对齐 OpenCV 的像素中心。
    # 越界时镜像延拓，避免图像边界补零改变背景统计。
    axis = ((np.arange(SIDE, dtype="f") + .5) / SIDE - .5) * 2.8
    coords = c[:, None, :] - .5 + axis[None, :, None] * w[:, None, :]
    x = np.broadcast_to(coords[:, None, :, 0], (len(w), SIDE, SIDE))
    y = np.broadcast_to(coords[:, :, None, 1], x.shape)
    img = cv2.remap(
        gray, x.reshape(-1, SIDE).copy(), y.reshape(-1, SIDE).copy(),
        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
    ).reshape(x.shape)

    # 每个候选的三维几何向量为相对宽高的对数及缩放后的检测 logit。
    sc = boxes[:, 4].clip(.001, .999)
    geom = np.c_[np.log(w / 28), np.log(sc / (1 - sc)) / 3]

    # 以当前框的宽高归一化中心差，所以 i→j 和 j→i 的距离可以不同。
    # 同距时按原检测顺序。邻居不足六个时用自己补齐，再在注意力中屏蔽。
    delta = (c[None, :, :] - c[:, None, :]) / w[:, None, :]
    dist = np.linalg.norm(delta, axis=2)
    ix = np.argsort(dist + np.eye(len(w)) * 1e6, axis=1, kind="stable")[:, :K]
    src = np.arange(len(w))[:, None]
    j = np.hstack([ix, np.tile(src, (1, K - ix.shape[1]))])
    rel = np.concatenate([
        np.abs(delta[src, j]).clip(max=4),     # 横向及纵向相对距离
        np.log(w[j] / w[:, None]),            # 宽高之比的对数
        iou(boxes, boxes)[src, j, None],      # 框重叠程度
        (sc[j] - sc[:, None])[:, :, None],    # 检测置信度差
    ], axis=-1)
    valid = (j != src) & (dist[src, j] < 4.)
    return img, geom.astype("f"), j, rel.astype("f"), valid


def layer(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, 2, 1, bias=False), nn.GroupNorm(4, b), nn.SiLU())


class CandidateQuery(nn.Module):
    """arm 两位分别控制环带统计与邻域交互，主模型的三个评分器均为 '11'。"""

    def __init__(self, arm="11"):
        super().__init__()
        if arm not in ("00", "01", "10", "11"):
            raise ValueError("arm 必须为两位二进制字符串")
        self.ring = arm[0] == "1"
        self.peer = arm[1] == "1"
        self.turn = 0  # 训练时每一步设为 step % 4，控制两轴翻转
        self.encoder = nn.Sequential(
            layer(3, 16), layer(16, 24), layer(24, 32), layer(32, 40), nn.Flatten(),
        )
        # 32×32 经过四次下采样得到 40×2×2，再拼接三维几何向量。
        self.query = nn.Sequential(nn.Linear(163, 64), nn.LayerNorm(64), nn.SiLU())
        self.memory = nn.Sequential(nn.Linear(9, 32), nn.SiLU(), nn.Linear(32, 48))
        self.key = nn.Linear(64, 16)
        self.score = nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1))

        # 在归一化的框坐标上定义方环。它是固定统计窗口，随权重保存，无梯度。
        axis = (torch.arange(SIDE) + .5) / SIDE - .5
        r = torch.maximum(axis.abs()[None, :], axis.abs()[:, None]) * 2.8
        ring = ((r >= .76) & (r <= 1.30)).float()
        self.register_buffer("guard", (ring / ring.sum())[None, None])

    def forward(self, d, i):
        """d 存整张图或训练库，i 只索引待评分候选。返回每个候选的未归一化分数。"""
        x = d["image"][i, None].float() / 255
        if self.training:
            x = (x * (torch.rand(len(i), 1, 1, 1, device=x.device) * .30 + .85)).clamp(0, 1)
            if self.turn & 1:
                x = x.flip(2)
            if self.turn & 2:
                x = x.flip(3)
        log = torch.log1p(8 * x)
        w = self.guard if self.ring else torch.ones_like(self.guard) / 1024
        mu = (log * w).sum((2, 3), keepdim=True)
        # 平坦海面方差可能接近零，0.04 使分母下界约为 0.2。
        dev = (((log - mu).square() * w).sum((2, 3), keepdim=True) + .04).sqrt()
        z = torch.cat([x, log, (log - mu) / dev], 1)
        g = d["geom"][i]
        visual = self.encoder(z.contiguous(memory_format=torch.channels_last))
        q = self.query(torch.cat((visual, g), 1))

        j, rel, valid = (d[k][i] for k in ("neighbors", "relation", "valid"))
        if not self.peer:
            j = i[:, None].expand_as(j)
            rel = torch.zeros_like(rel)
            valid = torch.zeros_like(valid)

        # 自身占第 0 位并始终有效。孤立舰船也能得到合法的 softmax 分布。
        own = torch.cat((g, torch.zeros_like(rel[:, 0])), 1)[:, None]
        tokens = torch.cat((own, torch.cat((d["geom"][j], rel), 2)), 1)
        key, val = self.memory(tokens).split((16, 32), 2)
        gate = (self.key(q)[:, None] * key).sum(2) * .25  # 1 / sqrt(16)
        gate = gate.masked_fill(~F.pad(valid, (1, 0), value=True), -1e4).softmax(1)
        context = (gate[:, :, None] * val).sum(1)
        return self.score(torch.cat((q, context), 1)).flatten()


def score_boxes(models, gray, boxes):
    """推理时对三个概率取算术均值。这里要保留原始顺序，后面按同一索引筛框。"""
    if not boxes:
        return np.empty(0)
    device = next(models[0].parameters()).device
    values = features(gray, np.array(boxes, "f"))
    data = {k: torch.from_numpy(t).to(device) for k, t in zip(KEYS, values)}
    index = torch.arange(len(boxes), device=device)
    prob = torch.stack([m(data, index).sigmoid() for m in models]).cpu().numpy()
    if not np.isfinite(prob).all():
        raise FloatingPointError("候选评分器输出含非有限值")
    return np.mean(prob, axis=0)


def soft_targets(boxes, gt):
    """仅训练时使用。与最接近真值的 IoU 从 0.40 增到 0.90 时，目标从 0 线性增到 1。"""
    if len(gt) == 0:
        return np.zeros(len(boxes), dtype="f")
    overlap = iou(boxes, np.asarray(gt, dtype="f")).max(1)
    return np.clip((overlap - .40) / .50, 0, 1)
