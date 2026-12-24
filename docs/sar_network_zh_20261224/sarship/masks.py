"""从候选框得到双栅格概率、质量分和原分辨率边界。

坐标约定如下。框是原图中的 (左, 上, 右, 下, 分数, …)，裁剪几何量是
(窗口左上角 x, 窗口左上角 y, 正方形边长)。所有变换都保留半像素偏移。
图块坐标为浮点，只有原分辨率 128×128 窗口左上角取整。
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .segmentation import SIZE


@dataclass
class MaskFields:
    """当前图像的通用分割结果。各数组的首维顺序与传入候选框严格一致。"""

    fields: np.ndarray   # [N,2,160,160] 面积场、顶点填充场概率
    quality: np.ndarray  # [N,11] 存在概率及 10 个阈值的质量概率
    geo: np.ndarray      # [N,3] 160×160 窗口对应的原图坐标和物理边长
    orig: np.ndarray     # [N,2] 原分辨率窗口的起点，越界时可以为负
    native: np.ndarray   # [N,2,128,128] 边界修正后的两张概率图


def rect(box):
    """将 xywh 框扩展为同心正方形，短小目标至少保留 80 像素上下文窗口。"""
    x, y, w, h = box
    side = max(80., 1.75 * max(w, h) + 8.)
    return np.array([x + w * .5 - side * .5, y + h * .5 - side * .5, side], np.float32)


def extract(im, geo, n=192, coco=False):
    """按几何量仿射裁剪。训练缓存为 192×192，推理直接采样到 160×160。

    灰度和整数顶点填充使用同一坐标约定。训练时对 COCO 面积标签用额外
    的半像素偏移，回投时须在对应坐标系中还原该偏移。
    """
    x, y, side = geo
    z = n / side
    offset = 1. if coco else .5
    mat = np.asarray([[z, 0, (offset - x) * z - .5], [0, z, (offset - y) * z - .5]], np.float32)
    return cv2.warpAffine(im, mat, (n, n), flags=cv2.INTER_LINEAR)


def paint(geo, src, dx, dy, lo, shape):
    """将正方形概率图回投到指定窗口。lo 为 (x,y)，OpenCV 的 shape 为 (宽,高)。"""
    x, y, length = geo
    z = length / src.shape[0]
    mat = np.array([
        [z, 0, x - lo[0] + .5 * z - .5 + dx],
        [0, z, y - lo[1] + .5 * z - .5 + dy],
    ], np.float32)
    return cv2.warpAffine(src, mat, shape, flags=cv2.INTER_LINEAR)


def examples(gray, boxes, n=160, zoom=.93):
    """依候选顺序产生灰度图块、原框宽高与窗口几何量。缩放保持中心不变。"""
    for box in boxes:
        x, y, right, bottom = box[:4]
        b = (x, y, right - x, bottom - y)
        geo = rect(b)
        geo[:2] += .5 * geo[2] * (1 - zoom)
        geo[2] *= zoom
        yield extract(gray, geo, n), np.asarray(b[2:], np.float32), geo


def features(g, delta, wh, s, n=160):
    """构建供 Support 使用的五通道输入，训练和推理共享。

    g 为归一化灰度 [B,1,n,n]，delta 为框中心相对窗口中心的偏移 [B,2]，
    wh 为框宽高 [B,2]，s 为窗口边长 [B]，后三项均使用原图像素为单位。
    训练时允许框偏移，推理时窗口与候选框同心，delta 取零。
    """
    axis = (torch.arange(n, device=g.device, dtype=torch.float32) + .5) / n - .5
    # 沿 x 和 y 各计算一条一维距离曲线，再利用广播得到二维先验。
    r = (axis * s[:, None, None] - delta[:, :, None]).abs()
    edge = (wh[:, :, None] * .5 - r) / (.06 * wh[:, :, None] + 1.1)
    gate = edge.sigmoid()
    radius = r / (.53 * wh[:, :, None]).clamp_min(2.)
    p = gate[:, 0, None, None, :] * gate[:, 1, None, :, None]
    cen = (-.5 * (radius[:, 0, None, None, :].square() + radius[:, 1, None, :, None].square())).exp()
    # 框内为正，框外为负。旋转九十度后只需交换横纵两通道。
    dx = (edge[:, 0, None, None, :] * .28).tanh().expand_as(g)
    dy = (edge[:, 1, None, :, None] * .28).tanh().expand_as(g)
    return torch.cat((g, p, dx, dy, cen), 1)


def _rotated_batch(items, rotations, device):
    """按旋转角度分组，各组内部保持原候选顺序。"""
    raw, wh, geometry = map(np.stack, zip(*items))
    gray = torch.from_numpy(raw).to(device).float().unsqueeze(1) / 255.
    wh = torch.from_numpy(wh).to(device)
    side = torch.from_numpy(geometry[:, 2].copy()).to(device)
    z = features(gray, torch.zeros_like(wh), wh, side, 160)
    swapped = torch.cat((z[:, :2], z[:, 3:4], z[:, 2:3], z[:, 4:]), 1)
    batch = torch.cat([(swapped if i & 1 else z).rot90(i, (2, 3)) for i in rotations])
    return batch.contiguous(memory_format=torch.channels_last), geometry


def _infer(heads, batch, rotations):
    """还原每一视角的朝向，先对视角平均，再对分割模型平均。"""
    n = len(rotations)
    fields_out, quality_out = [], []
    for model in heads:
        with torch.autocast(device_type=batch.device.type, dtype=torch.bfloat16, enabled=batch.is_cuda):
            logits, quality = model(batch)
        views = logits.sigmoid().chunk(n)
        aligned = torch.stack([v.rot90(-i % 4, (2, 3)) for i, v in zip(rotations, views)])
        # 中间结果的半精度舍入保留原推理顺序，以免阈值边缘的像素发生变化。
        fields_out.append(aligned.mean(0).half())
        quality_out.append(quality.sigmoid().reshape(n, -1, 11).mean(0))
    prob = torch.stack(fields_out).mean(0, dtype=torch.float32).half().cpu().numpy()
    quality = torch.stack(quality_out).mean(0, dtype=torch.float32).cpu().numpy()
    if not np.isfinite(prob).all() or not np.isfinite(quality).all():
        raise FloatingPointError("双栅格网络输出中存在无穷值或 NaN")
    return prob, quality


def native(im, origin):
    """不缩放地截取原图，原图以外补 0，避免靠边候选的窗口中心漂移。"""
    x, y = origin
    tile = np.zeros((SIZE, SIZE), dtype=im.dtype)
    left, right = max(0, x), min(im.shape[1], x + SIZE)
    top, bottom = max(0, y), min(im.shape[0], y + SIZE)
    if left < right and top < bottom:
        tile[top - y:bottom - y, left - x:right - x] = im[top:bottom, left:right]
    return tile


def sample_fields(prob, geo):
    """回投三张图，依次为校正面积场、零偏移面积场和零偏移顶点填充场。"""
    return np.stack([
        paint(geo, prob[i].astype(np.float32), off, off, (0, 0), (SIZE, SIZE))
        for i, off in ((0, -.5), (0, 0), (1, 0))
    ])


def _predict_boundary(model, rows):
    device = next(model.parameters()).device
    gray, cues = map(np.stack, zip(*rows))
    x = torch.from_numpy(gray).to(device).float()[:, None] / 255
    p = torch.from_numpy(cues).to(device).float()
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
        logits = model(x, p)
    output = logits.sigmoid().half().cpu().numpy()
    if not np.isfinite(output).all():
        raise FloatingPointError("边界修正输出中存在无穷值或 NaN")
    return output


@torch.inference_mode()
def fields_for(heads, edge, gray, boxes, *, rotations=(0, 1, 2, 3)):
    """通用支路。按原顺序返回本图的 MaskFields，不在进程间共享可变缓存。

    rotations 中的整数表示逆时针旋转 90° 的次数。两视角配置用 (0,1)。
    主分割计算可合并视角，原分辨率边界修正只计算一次。
    """
    rotations = tuple(rotations)
    if not rotations or len(set(rotations)) != len(rotations) or any(i not in range(4) for i in rotations):
        raise ValueError("旋转次数应为互不重复的 0、1、2 或 3，至少选一个")
    if not heads or any(net.training for net in (*heads, edge)):
        raise ValueError("推理至少需要一个分割头，所有模块均应处于 eval 模式")
    n = len(boxes)
    h = MaskFields(
        fields=np.empty((n, 2, 160, 160), np.float16),
        quality=np.empty((n, 11), np.float32),
        geo=np.empty((n, 3), np.float32),
        orig=np.empty((n, 2), np.int64),
        native=np.empty((n, 2, SIZE, SIZE), np.float16),
    )
    if not n:
        return h
    device = next(heads[0].parameters()).device
    chips = list(examples(gray, boxes))
    # 每批至多 32 个框，旋转后至多 64 个图块。
    step = min(32, 64 // len(rotations))
    for start in range(0, n, step):
        stop = min(n, start + step)
        batch, h.geo[start:stop] = _rotated_batch(chips[start:stop], rotations, device)
        h.fields[start:stop], h.quality[start:stop] = _infer(heads, batch, rotations)

        tiles = []
        for i in range(start, stop):
            b = boxes[i]
            pos = np.rint((np.asarray(b[:2]) + b[2:4]) * .5 - SIZE / 2).astype(int)
            h.orig[i] = pos
            # 先转换到窗口局部坐标再投影，保留全局 h.geo 供最终掩膜解码。
            local = h.geo[i].copy()
            local[:2] -= pos
            tiles.append((native(gray, pos), sample_fields(h.fields[i], local)))
        h.native[start:stop] = _predict_boundary(edge, tiles)
    return h


@torch.inference_mode()
def large_fields(mask, gray, keep):
    """大船专用支路。上游已筛选长框，固定四视角并保留整船窗口。

    返回窗口几何量 [N,3]、双栅格概率 [N,2,160,160] 和质量概率 [N,11]。
    大船直接按整窗回投，跳过固定 128×128 的边界修正窗口。
    """
    if mask.training:
        raise ValueError("大船分割头应处于 eval 模式")
    if not len(keep):
        return (np.empty((0, 3), np.float32), np.empty((0, 2, 160, 160), np.float16),
                np.empty((0, 11), np.float32))
    rotations = (0, 1, 2, 3)
    items = list(examples(gray, keep))
    batch, geo = _rotated_batch(items, rotations, next(mask.parameters()).device)
    p, q = _infer([mask], batch, rotations)
    return geo, p, q
