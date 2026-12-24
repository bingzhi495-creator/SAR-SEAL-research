"""将通用分支的局部概率图还原成整图实例，再按尺寸和长宽比校准分数。

坐标以输入的 800×800 灰度图为准。原实现分散在 decide、refined、
fast_masks、ranking 和 online 中。这里仅保留当前两个检测配置共用的
plain 路径，显式接收 MaskFields，避免用全局变量在图像间传递结果。
"""

import cv2
import numpy as np
from pycocotools import mask as coco

from .masks import MaskFields, paint


def crop_window(grid):
    """把可能越界的浮点正方形裁成图内窗口，给投影插值留出边缘。"""
    x, y, side = grid
    left = max(0, int(x) - 2)
    top = max(0, int(y) - 2)
    right = min(800, int(x + side) + 3)
    bottom = min(800, int(y + side) + 3)
    # OpenCV 需要 (宽, 高)，与 NumPy 图像的 shape 次序相反。
    return (left, top), (right - left, bottom - top)


def certainty(area):
    """以 0.5 为界计算概率场与其硬掩膜的软交并比，不需要真值。"""
    pos = area > 0.5
    # 交集取预测前景内的概率和。并集为前景像素数加背景内的剩余概率。
    return float(area[pos].sum() / max(1.0, pos.sum() + area[~pos].sum()))


def dense_rle(data, x, y):
    """把裁剪区域放回整图，按 COCO 的列优先顺序生成可写入 JSON 的 RLE。"""
    if not data.any():
        return None
    height, width = data.shape
    canvas = np.zeros((800, 800), np.uint8, order="F")
    canvas[y:y + height, x:x + width] = data
    result = coco.encode(canvas)
    return dict(size=[800, 800], counts=result["counts"].decode("ascii"))


def _local_rle(data, x, y):
    """直接从小图前景的起止位置生成整图游程，避免每次扫描 64 万像素。"""
    height, width = data.shape
    if not (0 <= x <= 800 - width and 0 <= y <= 800 - height):
        raise ValueError("待编码区域超出 800×800 图像")
    if height == 800 or data.size > 128 * 1024:
        # 跨整列的前景可能首尾连通。此时或窗口较大时，直接调用完整编码器。
        return dense_rle(data, x, y)

    # 转置后每行是一列，在列首、列尾各补一个背景像素。
    # 相邻元素不等的位置交替表示前景段的起点和终点（右端点不含）。
    padded = np.empty((width, height + 2), bool)
    padded[:, 0] = padded[:, -1] = False
    padded[:, 1:-1] = data.T
    changes = np.flatnonzero(padded[:, 1:] != padded[:, :-1])
    if not len(changes):
        return None
    cols, rows = np.divmod(changes, height + 1)
    boundaries = (x + cols) * 800 + y + rows

    # 第一段必须是背景，左上角就是前景时第一段长度为零。
    runs = np.empty(len(boundaries) + 1, np.int64)
    runs[0] = boundaries[0]
    runs[1:-1] = np.diff(boundaries)
    runs[-1] = 800 * 800 - boundaries[-1]
    if not runs[-1]:
        runs = runs[:-1]
    raw = dict(size=[800, 800], counts=runs.tolist())
    result = coco.frPyObjects(raw, 800, 800)
    return dict(size=[800, 800], counts=result["counts"].decode("ascii"))


def _contour(binary):
    """提取外轮廓并经 COCO 多边形栅格化，得到顶点通道的区域投票。"""
    contours, _ = cv2.findContours(
        binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polys = [p.reshape(-1).astype(float).tolist() for p in contours if len(p) >= 3]
    # 极小的孤立点或短线无法围成多边形，保留原始二值结果。
    if not polys:
        return binary.astype(np.float32)
    objects = coco.frPyObjects(polys, *binary.shape)
    return coco.decode(coco.merge(objects)).astype(np.float32)


def _place(canvas, tile, origin, lo):
    """用原像素网格的 128×128 预测覆盖相交区域，窗口以外保留原值。"""
    x, y = origin
    ax, ay = lo
    height, width = canvas.shape
    left, top = max(ax, x), max(ay, y)
    right, bottom = min(ax + width, x + 128), min(ay + height, y + 128)
    dst = canvas.copy()
    if right > left and bottom > top:
        dst[top - ay:bottom - ay, left - ax:right - ax] = tile[
            top - y:bottom - y, left - x:right - x
        ]
    return dst


def _restore(index, box, fields: MaskFields):
    """解码一个候选，返回查询重评分之前的分数、主掩膜和备选掩膜。"""
    grid = fields.geo[index]
    lo, size = crop_window(grid)
    if min(size) <= 0:
        return None

    # 面积通道对应像素中心，顶点通道对应格点。两者投影相差半个像素。
    p, v = fields.fields[index].astype(np.float32)
    area = paint(grid, p, -0.5, -0.5, lo, size)
    raw = paint(grid, v, 0, 0, lo, size)
    sure = certainty(area)
    side = max(box[2] - box[0], box[3] - box[1])

    if 4 <= side <= 108:
        # 原像素窗口只修正长边落在该区间的候选。
        # 两个通道使用不同融合比例，再用两个阈值的外轮廓表决。
        ar = _place(area, fields.native[index, 0], fields.orig[index], lo)
        vr = _place(raw, fields.native[index, 1], fields.orig[index], lo)
        blend = (1 - 0.65) * area + 0.65 * ar
        vertex = (1 - 0.7) * raw + 0.7 * vr
        votes = (1 / 3) * _contour(vertex > 0.5) + (2 / 3) * _contour(vertex > 0.42)
        main = 0.55 * blend + (1 - 0.55) * votes
    else:
        # 对原像素窗口难以完整覆盖的大目标和极小框，直接解码双网格。
        main = 0.4 * area + 0.2 * _contour(raw > 0.5) + 0.4 * _contour(raw > 0.42)

    rle = _local_rle(main > 0.5, *lo)
    if rle is None:
        return None

    # 质量头共 11 维。第 0 维表示存在性，其余 10 维给出有序质量估计。
    # 两次打分都沿用原计算顺序，避免临界条件附近因浮点舍入改变排序。
    q = fields.quality[index]
    score = float(min(
        1.0,
        box[4] ** 0.72 * float(q[0]) ** 0.5 * float(q[1:].mean()) ** 0.15 * sure ** 2,
    ))

    extras = []
    if box[4] * sure >= 0.035:
        # 较可靠的框才保留备选。前两项分别放宽和收紧面积阈值，
        # 后四项相对中心网格沿上下左右各移动半像素。
        extras.append((_local_rle(area > 0.2, *lo), 0.05))
        extras.append((_local_rle(area > 0.82, *lo), 0.05))
        for dx, dy in ((0, 0.5), (0, -0.5), (0.5, 0), (-0.5, 0)):
            shifted = paint(grid, p, dx - 0.5, dy - 0.5, lo, size)
            extras.append((_local_rle(shifted > 0.5, *lo), 0.014))
    return score, rle, extras


def assemble(iid, boxes, q, geometry, h: MaskFields):
    """通用分支先做查询重评分和主掩膜 NMS，再加入低分备选，每图最多 100 条。

    boxes 是按候选顺序排列的 [x1, y1, x2, y2, 检测分数]。
    q 是三个查询模型平均后的概率向量，h.quality 才是分割头质量预测。
    """
    if geometry != "plain":
        raise ValueError("当前通用分支只使用 plain 几何解码")
    if len(boxes) != len(q) or len(boxes) != len(h.fields):
        raise ValueError("检测框、查询概率和分割输出必须逐条对应")

    scored = []
    for i, box in enumerate(boxes):
        proposal = _restore(i, box, h)
        if proposal is None:
            continue
        score, rle, extras = proposal
        # 查询置信度替换检测分数指数的 60%，保留两者互补的信息。
        score = min(1.0, score * (max(0.001, float(q[i])) / box[4]) ** (0.72 * 0.60))
        scored.append((score, rle, extras))

    kept = []
    main, rest = [], []
    for score, rle, extras in sorted(scored, key=lambda t: -t[0]):
        # 只用主掩膜做抑制。等分时保持候选的原先次序。
        if kept and coco.iou([rle], kept, [0] * len(kept)).max() > 0.60:
            continue
        kept.append(rle)
        main.append((score, rle))
        seen = {rle["counts"]}
        for alt, ratio in extras:
            if alt and alt["counts"] not in seen:
                rest.append((score * ratio, alt))
                seen.add(alt["counts"])
        if len(kept) == 100:
            break

    order = sorted(main + rest, key=lambda t: -t[0])[:100]
    return [
        dict(image_id=iid, category_id=1, score=score, segmentation=rle)
        for score, rle in order
    ]


def calibrated(rows, cfg):
    """使用当前检测配置的 7 个固定系数校准并重新排序，不原地改写输入。"""
    if not rows:
        return []
    masks = [r["segmentation"] for r in rows]
    boxes = coco.toBbox(masks)  # 从掩膜重算 [x, y, w, h]，不沿用检测框。
    area = coco.area(masks).astype(float)
    if not (area > 0).all():
        raise ValueError("空掩膜无法计算对数面积")

    scores = np.clip([r["score"] for r in rows], 1e-7, 1 - 1e-7)
    x = np.log(scores / (1 - scores))
    a = np.log(np.sqrt(area) / 24)
    z = np.abs(np.log(boxes[:, 2] / boxes[:, 3]))
    # 在等效边长 24 像素处分段，并允许形状、尺度与原始分数交互。
    features = np.stack([np.ones(len(rows)), x, a, np.maximum(0, a), z, a * x, z * x], 1)
    logit = features @ np.asarray(cfg["calibration"])
    probs = 1 / (1 + np.exp(-logit))
    result = [dict(row, score=float(prob)) for prob, row in zip(probs, rows)]
    return sorted(result, key=lambda r: -r["score"])
