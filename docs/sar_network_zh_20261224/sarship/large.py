"""大船分支的双阈值解码与跨分支竞争。

两组整图尺度分别为 (384, 512) 和 (256, 320)。网络先把候选坐标映射回
800×800 原图，再在此处还原掩膜。所有面积和长度阈值都使用原图像素。
实现对应 vessels.decode、route.merge 的 extra 配置和 fusion.combine
的 level=1、boost=0 配置。
"""

import numpy as np
from pycocotools import mask as coco

from .decode import certainty, crop_window, dense_rle
from .masks import paint


def decode(iid, b, grid, raw, q):
    """将一个大船候选解码为两张掩膜和质量信息。无有效区域时返回 None。

    iid 保留原调用接口，最终合并时统一填写图像编号。
    b 含原图框坐标和检测分数，grid 为裁剪正方形的左上角和边长。
    raw 为两通道分割概率，q 是同一候选的 11 维质量输出。
    """
    lo, size = crop_window(grid)
    if min(size) <= 0:
        return None

    # 大船分支只取面积通道，避免将局部 128×128 边界窗口覆盖到长船体。
    field = paint(grid, raw[0].astype(np.float32), -0.5, -0.5, lo, size)
    sure = certainty(field)
    if sure < 0.12:
        return None

    def encode_at(threshold):
        binary = (field > threshold).astype(np.uint8)
        if int(binary.sum()) < 2800:
            return None
        return dense_rle(binary, *lo)

    # 较宽松的 0.28 掩膜是主结果，0.5 掩膜作为较紧的备选。
    # 允许较紧的版本因面积过小而缺失，两个位置的含义始终固定。
    levels = [encode_at(t) for t in (0.5, 0.28)]
    if not any(levels):
        return None
    return dict(
        score=float(b[4]),
        box=list(map(float, b[:4])),
        certainty=sure,
        presence=float(q[0]),
        quality=float(q[1:].mean()),
        levels=levels,
    )


def _principal(iid, candidate):
    """校验大船掩膜大小和框的一致性，再给出与通用分支竞争的分数。"""
    primary = candidate["levels"][1]
    if not primary or float(coco.area(primary)) < 4200:
        return None
    x, y, w, h = coco.toBbox(primary)
    if max(w, h) < 110:
        return None

    # 比较掩膜外接矩形与输入提示框。toBbox 返回宽高，提示框记录右下角。
    u, v, right, bottom = candidate["box"]
    intersection = max(0.0, min(x + w, right) - max(x, u)) * max(
        0.0, min(y + h, bottom) - max(y, v)
    )
    union = w * h + (right - u) * (bottom - v) - intersection
    agree = intersection / max(1.0, union)
    if agree < 0.25:
        return None

    # 独立大船检测器分数、存在性、概率场确定度、平均质量与框一致性。
    # 这里只融合本分支可用的信息，通用分支的查询器不参与。
    score = (
        candidate["score"] ** 0.58
        * candidate["presence"] ** 0.34
        * candidate["certainty"] ** 1.25
        * (0.35 + 0.65 * candidate["quality"])
        * (0.5 + 0.5 * agree)
    )
    return dict(
        image_id=iid,
        category_id=1,
        score=float(min(0.999, score)),
        segmentation=primary,
    )


def merge(iid, base, old, low, mode="extra"):
    """合并通用结果 base、384/512 结果 old 和 256/320 结果 low。

    大船主掩膜与所有已保留结果竞争，通用分支只与已保留的大船主掩膜
    竞争。这样可以保留通用分支内部已经过筛选的低分形状假设。
    """
    if mode != "extra":
        raise ValueError("当前大船分支仅使用 extra 融合")
    if not old and not low:
        return base

    # 并列分数按通用分支、384/512、256/320 的顺序稳定处理。
    items = [(row, None, False) for row in base]
    for candidate in old + low:
        row = _principal(iid, candidate)
        if row is not None:
            items.append((row, candidate["levels"][0], True))
    if len(items) == len(base):
        return sorted(base, key=lambda r: -r["score"])

    kept, selected, alternates = [], [], []
    for row, alt, is_large in sorted(items, key=lambda t: -t[0]["score"]):
        mask = row["segmentation"]
        other = [r["segmentation"] for r in kept] if is_large else selected
        if other and coco.iou([mask], other, [0] * len(other)).max() > 0.60:
            continue
        kept.append(row)
        if is_large:
            selected.append(mask)
            # 仅为获胜的大船主掩膜附加不同形状的备选，不参与前面的抑制。
            if alt and alt["counts"] != mask["counts"]:
                alternates.append(dict(row, segmentation=alt, score=row["score"] * 0.07))

    # 含低分备选，每图合计至多 100 条 COCO 实例预测。
    return sorted(kept + alternates, key=lambda r: -r["score"])[:100]
