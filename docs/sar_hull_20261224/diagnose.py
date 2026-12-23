"""Single-category mask diagnostics. Inputs must cover the same image roster.

All rates are percentages, except false_per_image. Missing denominators are null.
Only whole-image groups have FP and foreground-union statistics. For GT strata,
gt_omission measures per-instance pixels missed by the union of retained masks,
including misses. Pixel counts can overlap between instances. tp_omission and
tp_spill only use corresponding matched pairs. Contrast is an evaluation-only
proxy from the annotated box and its clipped outer ring, in uint8 gray levels.
"""
from collections import Counter, defaultdict

import numpy as np
from pycocotools import mask


def _rle(row, shape):
    seg = row['segmentation']
    if isinstance(seg, list):
        return (mask.merge(mask.frPyObjects(seg, *shape)) if seg
                else mask.encode(np.zeros(shape, dtype='uint8', order='F')))
    if tuple(seg['size']) != shape:
        raise ValueError('Mask size disagrees with image')
    return mask.frPyObjects(seg, *shape) if isinstance(seg['counts'], list) else seg


def _contrast(gray, rle):
    x, y, w, h = map(int, mask.toBbox(rle))
    if not w or not h:
        return None
    pad = max(6, min(32, (w + h) // 4))
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    patch = gray[y0:y+h+pad, x0:x+w+pad]
    ring = np.ones(patch.shape, dtype=bool)
    ring[y-y0:y-y0+h, x-x0:x-x0+w] = False
    back = patch[ring]
    if not back.size:
        return None
    return float((np.percentile(gray[y:y+h, x:x+w], 90) - np.median(back)) /
                 (back.std() + 8.0))


def _union(masks):
    if not masks:
        return None, 0
    union = mask.merge(masks)
    return union, int(mask.area(union))


def _overlap(a, b):
    if a is None or b is None:
        return 0
    return int(mask.area(mask.merge([a, b], intersect=True)))


def _image(rows, annotations, gray):
    # Use positions, never a COCO annotation id as a "no match" sentinel.
    gt = [_rle(a, gray.shape) for a in annotations]
    rows = sorted(rows, key=lambda r: -float(r['score']))[:100]
    dt = [_rle(a, gray.shape) for a in rows]
    n = sum(float(r['score']) >= .30 for r in rows)
    iou = (mask.iou(dt, gt, [0] * len(gt)) if dt and gt
           else np.zeros((len(dt), len(gt))))
    if not np.isfinite(iou).all():
        raise ValueError('Non-finite mask overlap')
    hits = {}
    c = Counter(images=1)
    for j, overlaps in enumerate(iou):
        # COCOeval selects the last GT on an exact IoU tie.
        best = max(((float(v), k) for k, v in enumerate(overlaps)
                    if v >= .50 and k not in hits), default=None)
        if best is not None:
            hits[best[1]] = j
        elif j < n:
            v = float(overlaps.max()) if len(gt) else 0.
            c['FP'] += 1
            c['fp_duplicate' if v >= .50 else 'fp_localization' if v > 0
              else 'fp_background' if mask.area(dt[j]) else 'fp_empty'] += 1
    truth, c['fg_gt_px'] = _union(gt)
    pred, c['fg_pred_px'] = _union(dt[:n])
    c['fg_inter_px'] = _overlap(truth, pred)
    cases = []
    for k, g in enumerate(gt):
        area = int(mask.area(g))
        ref = float(annotations[k].get('area', area))
        size = 'large' if ref >= 96**2 else 'medium' if ref >= 32**2 else 'small'
        item = Counter(instances=1, gt_px=area, covered_px=_overlap(g, pred),
                       empty_gt=int(area == 0))
        if k in hits and hits[k] < n:
            p = dt[hits[k]]
            item.update(TP=1, tp_gt_px=area, tp_pred_px=int(mask.area(p)),
                        tp_inter_px=_overlap(g, p))
        else:
            item['FN'] = 1
            item['low_recoverable' if k in hits else 'no_match'] = 1
        c.update(item)
        cases.append((size, _contrast(gray, g), item))
    assert c['instances'] == c['TP'] + c['FN'] and c['TP'] + c['FP'] == n
    return c, cases


def _pct(num, den):
    return 100. * num / den if den else None


def _result(c, full=False):
    gt, dt, common = c['fg_gt_px'], c['fg_pred_px'], c['fg_inter_px']
    tg, td, both = c['tp_gt_px'], c['tp_pred_px'], c['tp_inter_px']
    out = {k: int(c[k]) for k in ('images', 'instances', 'TP', 'FN', 'empty_gt',
                                  'low_recoverable', 'no_match')}
    for k in ('FP', 'fp_background', 'fp_localization', 'fp_duplicate', 'fp_empty'):
        out[k] = int(c[k]) if full else None
    out.update(recall=_pct(c['TP'], c['instances']),
               false_per_image=c['FP']/c['images'] if full and c['images'] else None,
               omission=_pct(gt-common, gt), spill=_pct(dt-common, dt),
               fgIoU=_pct(common, gt+dt-common),
               gt_omission=_pct(c['gt_px']-c['covered_px'], c['gt_px']),
               tp_omission=_pct(tg-both, tg), tp_spill=_pct(td-both, td))
    return out


def analyze(db, preds, load_gray, shore_ids=None):
    """Return JSON-safe aggregates at score 0.30, mask IoU 0.50 and maxDets 100.

    Weak means at or below the split's 25th percentile of valid contrasts, ties
    included. Empty masks or rings have unknown contrast. No intensity threshold
    is fitted to predicted errors. low_recoverable counts additional one-to-one
    matches if all remaining low-score masks in the same top 100 are retained.
    """
    files = {r['id']: r for r in db['images']}
    if len(files) != len(db['images']) or files.keys() != preds.keys():
        raise ValueError('Image roster mismatch or duplicate ID')
    ann = defaultdict(list)
    for a in db['annotations']:
        if (a['image_id'] not in files or a['category_id'] != 1 or
                a.get('iscrowd', 0) or a.get('ignore', 0)):
            raise ValueError('Expected non-crowd ship masks for this roster')
        ann[a['image_id']].append(a)
    by_image = {k: Counter() for k in ('all', 'inshore', 'offshore')}
    by_gt = {k: Counter() for k in ('small', 'medium', 'large', 'weak',
                                    'nonweak', 'unknown_contrast')}
    cases = []
    for iid, info in files.items():
        gray = load_gray(iid)
        if gray.dtype != np.uint8 or gray.shape != (info['height'], info['width']):
            raise ValueError('Expected original uint8 grayscale image')
        rows = preds[iid]
        if any(r.get('image_id', iid) != iid or r.get('category_id', 1) != 1 or
               not 0 <= float(r['score']) <= 1 for r in rows):
            raise ValueError('Prediction identity or score invalid')
        c, items = _image(rows, ann[iid], gray)
        by_image['all'].update(c)
        if shore_ids is not None:
            by_image['inshore' if iid in shore_ids else 'offshore'].update(c)
        cases.append(items)
    valid = [v for records in cases for _, v, _ in records if v is not None]
    cutoff = float(np.percentile(valid, 25)) if valid else None
    for records in cases:
        groups = set()
        for size, value, item in records:
            contrast = ('unknown_contrast' if value is None else
                        'weak' if value <= cutoff else 'nonweak')
            for k in (size, contrast):
                by_gt[k].update(item)
                groups.add(k)
        for k in groups:
            by_gt[k]['images'] += 1
    result = {k: _result(c, True) if k == 'all' or shore_ids is not None else None
              for k, c in by_image.items()}
    result.update({k: _result(c) for k, c in by_gt.items()})
    result['meta'] = dict(score=.30, mask_iou=.50, max_dets=100, large_min_area=9216,
                          contrast_q25=cutoff, contrast_valid=len(valid),
                          contrast_proxy='(box p90 - ring median) / (ring std + 8)',
                          weak_rule='<= split q25, excluding empty masks and rings')
    return result
