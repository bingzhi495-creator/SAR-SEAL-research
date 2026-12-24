"""Local completion of scored 800 x 800 masks using only detector outputs.

The final serialized predictions do not carry a parent identifier or threshold.
An overlapping, low-score, broader mask is a proxy for the lower-threshold
alternative. It can also come from a translated mask or another proposal.
"""
import cv2
import numpy as np
from pycocotools import mask as mu


MODES = ['close3', 'broad_rim', 'supported_close', 'large_rim']
_NEIGHBORS = np.ones((3, 3), np.uint8)
_DISK = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def adjust(rows, gray, mode):
    """Return copies in input order. Leave scores and low-score alternatives intact."""
    if mode not in MODES:
        raise ValueError(mode)
    if gray.shape != (800, 800) or gray.dtype != np.uint8:
        raise ValueError('Requires native 800 x 800 uint8 grayscale')
    result = [dict(r, segmentation=dict(r['segmentation'])) for r in rows]
    active = [j for j, r in enumerate(rows) if r['score'] >= .30]
    if not active:
        return result
    masks = [r['segmentation'] for r in rows]
    if any(tuple(m['size']) != gray.shape for m in masks):
        raise ValueError('Mask dimensions do not match image')
    areas = mu.area(masks).astype(np.float64)
    # The whole-image hull route admits masks from 4200 px. A one-pixel
    # gain costs substantially more relative area on a narrow small ship.
    minimum_area = 4200 if mode == 'large_rim' else 80
    active = [j for j in active if areas[j] >= minimum_area]
    if not active:
        return result
    alternatives = [j for j, r in enumerate(rows) if r['score'] < .30]
    supported = mode != 'close3'
    if supported:
        if not alternatives:
            return result
        overlap = mu.iou([masks[j] for j in active], [masks[k] for k in alternatives],
                         [0] * len(alternatives))
    for i, j in enumerate(active):
        area = areas[j]
        if supported:
            siblings = [k for k, iou in zip(alternatives, overlap[i])
                        if iou >= .68 and .76 * area <= areas[k] <= 1.45 * area]
            if not siblings:
                continue
            widest = max(siblings, key=lambda k: areas[k])
            if areas[widest] <= area:
                continue
        x, y, w, h = map(int, mu.toBbox(masks[j]))
        roi = np.s_[max(0, y-4):min(800, y+h+4), max(0, x-4):min(800, x+w+4)]
        canvas = mu.decode(masks[j])
        region = canvas[roi].copy()
        if mode == 'close3':
            fill = cv2.morphologyEx(region, cv2.MORPH_CLOSE, _NEIGHBORS)
        else:
            wide = mu.decode(masks[widest])[roi].copy()
            if mode in ('broad_rim', 'large_rim'):
                fill = wide & cv2.dilate(region, _NEIGHBORS)
            else:
                fill = wide & cv2.morphologyEx(region, cv2.MORPH_CLOSE, _DISK)
        added = fill & (1 - region)
        if not added.any():
            continue
        canvas[roi] |= added
        encoded = mu.encode(np.asfortranarray(canvas))
        encoded['counts'] = encoded['counts'].decode('ascii')
        result[j]['segmentation'] = encoded
    return result
