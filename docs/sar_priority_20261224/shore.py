"""Inference-only soft suppression of competing masks and ambiguous scatterers.

Applies to either sea or shoreline images. No scene IDs, land masks, annotations
or learned coefficients are required. Returned scores are sorted in stable order.
"""
import cv2
import numpy as np
from pycocotools import mask as mu


MODES = ['global', 'overlap', 'local', 'combined', 'area', 'combined_area', 'strict_area']


def _local(gray, seg):
    """Check for unresolved compact speckle or weak support in textured clutter."""
    x, y, w, h = map(int, mu.toBbox(seg))
    if min(w, h) < 1 or max(w, h) >= 110:
        return 1.
    d = max(6, min(40, (w + h) // 3))
    x0, y0 = max(0, x - d), max(0, y - d)
    crop = np.s_[y0:y+h+d, x0:x+w+d]
    image = gray[crop]
    mask = mu.decode(seg)[crop]
    fg = image[mask != 0]
    bg = image[mask == 0]
    if fg.size < 3 or bg.size < 16:
        return 1.
    spread = float(bg.std())
    contrast = (float(fg.mean()) - float(bg.mean())) / (spread + 8.)
    # Weak local contrast alone is common on genuine dark hulls. Require
    # strong background texture or a poorly resolved, nearly round echo.
    if spread > 60. and contrast < .90:
        return .85
    if fg.size < 256 and fg.std() < 40.:
        _, sides, _ = cv2.minAreaRect(cv2.findNonZero(mask))
        if (max(sides) + 1.) < 2. * (min(sides) + 1.):
            return .80
    return 1.


def adjust(rows, gray, mode):
    """Return new COCO rows retaining every original RLE without editing inputs."""
    if mode not in MODES:
        raise ValueError('Unknown score adjustment: ' + str(mode))
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError('Expected a uint8 grayscale image')
    ranked = sorted(rows, key=lambda r: -r['score'])
    if mode == 'global':
        return [dict(r, score=float(r['score']) * .97) for r in ranked]
    # The quality-only whole-ship score is on a different scale than
    # the calibrated small-instance route. Apply an area-specific operating
    # point, separately from overlap and background competition.
    area_mode = mode in ('area', 'combined_area', 'strict_area')
    weight = .67 if mode == 'strict_area' else .72
    if area_mode:
        ranked = [dict(r, score=float(r['score']) *
                     (weight if mu.area(r['segmentation']) >= 4200 else 1.)) for r in ranked]
        ranked.sort(key=lambda r: -r['score'])
        if mode == 'area':
            return ranked
        mode = 'combined'
    other = []
    result = []
    for row in ranked:
        s = float(row['score'])
        seg = row['segmentation']
        if s >= .20:
            if other and mode in ('overlap', 'combined'):
                # COCO crowd IoU divides the intersection by the current mask
                # area. A hull fragment can have low ordinary IoU with its parent.
                share = float(mu.iou([seg], other, [1] * len(other)).max())
                if share > 1. / 3.:
                    s *= max(.15, 1. - share)
            if .20 <= s < .50 and mode in ('local', 'combined'):
                s *= _local(gray, seg)
            if s >= .30:
                other.append(seg)
        result.append(dict(row, score=s))
    return sorted(result, key=lambda r: -r['score'])
