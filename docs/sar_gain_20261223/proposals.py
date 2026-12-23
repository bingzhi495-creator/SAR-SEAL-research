"""Aggregate precomputed xyxy proposals without using any instance labels.

Accept the same proposal inputs as sar_design_20261222/assemble.py. Default
family IDs are the coordinate conventions for this experiment only: explicitly
set --families when they do not describe the detector lineages.
"""
import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'sar_design_20261222'))
import assemble
from crops import NAMES, digest, read, roster, save

VARIANTS = ('baseline', 'family', 'consensus', 'rescue')
MATCH = .53


def balance(weights, families):
    """Each family's total weight is its mean supplied weight."""
    count = {f: families.count(f) for f in set(families)}
    return [w / count[f] for w, f in zip(weights, families)]


def iou(xy, area, one):
    wh = np.minimum(xy[:, 2:], one[2:]) - np.maximum(xy[:, :2], one[:2])
    inter = np.maximum(wh, 0).prod(axis=1)
    return inter / np.maximum(area + np.prod(one[2:] - one[:2]) - inter, 1.e-12)


def fuse(views, weights, families, cut, variant):
    """Per-image fusion of already aligned detections, never oracle boxes."""
    if variant == 'baseline':
        return assemble.merge(views, weights, cut)
    wt = balance(weights, families)
    if variant == 'family':
        return assemble.merge(views, wt, cut)
    if variant not in ('consensus', 'rescue'):
        raise ValueError('Unknown fusion variant')

    # The score floor of the upstream detector is unchanged. The recovery tail
    # cannot displace a primary proposal. Even a low floor respects maxDets.
    floor = cut * .5 if variant == 'rescue' else cut
    if len(views) == 1:
        return assemble.merge(views, weights, floor)
    items = [(j, row) for j, boxes in enumerate(views) for row in boxes if row[4] >= floor]
    if not items:
        return []
    # Use confidence to seed neighborhoods. Dividing the anchor rank by the
    # seed count would always prefer a singleton family over a repeated one.
    items.sort(key=lambda r: -r[1][4])
    src = np.array([j for j, _ in items])
    det = np.array([row for _, row in items], dtype=np.float64)
    xy, score = det[:, :4], det[:, 4]
    area = np.prod(xy[:, 2:] - xy[:, :2], axis=1)
    active = np.ones(len(det), dtype=bool)
    wt = np.asarray(wt) / sum(wt)
    rows = []
    for i, anchor in enumerate(xy):
        if not active[i]:
            continue
        ov = iou(xy, area, anchor)
        # Anchor-based membership avoids drift through chains of touching
        # ships. One vote per detector; near-duplicate votes are consumed.
        ids = np.flatnonzero(active & (ov >= MATCH))
        if len(ids) == 0:
            raise ValueError('Invalid proposal area')
        active[ids] = False
        if len(ids) == 1:
            loc = anchor
            conf = score[i] * (.2 + .8 * wt[src[i]])
        else:
            slots = ids[np.argsort(-score[ids] * ov[ids], kind='stable')]
            chosen = slots[np.unique(src[slots], return_index=True)[1]]
            w = wt[src[chosen]]
            p = score[chosen]
            v = xy[chosen]
            # A first-pass location conditions a second weighted estimate.
            # A discordant edge should have less leverage near a tiny ship.
            loc_w = w * np.maximum(p, 1.e-12) ** 1.5
            mean = np.average(v, axis=0, weights=loc_w)
            reliability = iou(v, area[chosen], mean)
            loc = np.average(v, axis=0, weights=loc_w * reliability**2)
            agreement = np.average(reliability, weights=loc_w)
            conf = (.8 * np.dot(p, w) + .2 * p.max()) * (.5 + .5 * agreement)
        if conf >= floor:
            rows.append([*loc.tolist(), min(1., float(conf))])
    return sorted(rows, key=lambda row: -row[4])[:100]


def collect(a):
    if not __debug__:
        raise RuntimeError('Roster validation requires assertions')
    if a.split == 'test' and a.manifest is None:
        raise ValueError('Prediction requires the frozen image-only manifest')
    families = a.families or a.grid
    if not len(families) == len(a.grid) == len(a.weights) == len(a.inputs):
        raise ValueError('One grid, weight and family per detector required')
    if any(not re.fullmatch(r'[a-zA-Z0-9_-]{1,32}', f) for f in families):
        raise ValueError('Use short, non-identifying family IDs')
    if not all(math.isfinite(w) and w > 0 for w in a.weights):
        raise ValueError('Expected strictly positive finite source weights')
    if not math.isfinite(sum(a.weights)) or not 0 <= a.cut <= 1 or not -1 <= a.mask_shift <= 1:
        raise ValueError('Invalid weight sum, threshold or pixel offset')
    ids = list(map(str, roster(a.root, a.work, a.split, a.manifest)))
    sources, hashes = [], []
    for path, grid in zip(a.inputs, a.grid):
        pin = digest(path)
        data = read(path)
        if digest(path) != pin or set(data) != set(ids):
            raise ValueError('Unstable input or incorrect split')
        for boxes in data.values():
            if not isinstance(boxes, list) or len(boxes) > 100:
                raise ValueError('Unexpected proposal list')
            for row in boxes:
                if not isinstance(row, list) or len(row) != 5 or not all(
                        type(t) in (int, float) and math.isfinite(t) for t in row):
                    raise ValueError('Expected finite xyxy and score')
                x, y, u, v, p = row
                if not (0 <= x < u <= 800 and 0 <= y < v <= 800 and 0 <= p <= 1):
                    raise ValueError('Proposal outside image or invalid score')
                if grid == 'mask':
                    # Upstream mask detector regresses tight raster edges, RF
                    # regresses original annotation boxes. Keep their grids distinct.
                    row[2] = min(800., u + 1.)
                    row[3] = min(800., v + 1.)
                    if a.mask_shift:
                        for axis in (0, 1):
                            delta = np.clip(a.mask_shift, -row[axis], 800.-row[axis+2])
                            row[axis] += float(delta)
                            row[axis+2] += float(delta)
        hashes.append(pin)
        sources.append(data)
    boxes = {key:fuse([src[key] for src in sources], a.weights, families, a.cut, a.variant)
             for key in ids}
    return boxes, hashes


def main(a):
    data, pins = collect(a)
    families = a.families or a.grid
    meta = dict(split=a.split, oracle=False, roster=NAMES[a.split], images=len(data),
                boxes=sum(map(len, data.values())), sources=pins, weights=a.weights,
                grid=a.grid, cut=a.cut, variant=a.variant, families=families,
                effective_weights=a.weights if a.variant == 'baseline' else balance(a.weights, families),
                mask_shift=a.mask_shift, match= MATCH,
                floor=a.cut * .5 if a.variant == 'rescue' else a.cut,
                generator=digest(Path(__file__)), original=digest(Path(assemble.__file__)))
    a.out.mkdir()
    save(a.out / 'boxes.json', dict(meta=meta, data=data))
    print(meta)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('work', 'root', 'out'):
        cli.add_argument('--'+k, type=Path, required=True)
    cli.add_argument('--inputs', type=Path, nargs='+', required=True)
    cli.add_argument('--weights', type=float, nargs='+', default=[1.])
    cli.add_argument('--grid', choices=['mask', 'box'], nargs='+', default=['box'])
    cli.add_argument('--cut', type=float, default=.045)
    cli.add_argument('--split', choices=['val', 'test'], default='val')
    cli.add_argument('--manifest', type=Path)
    cli.add_argument('--families', nargs='+')
    cli.add_argument('--variant', choices=VARIANTS, default='consensus')
    cli.add_argument('--mask-shift', type=float, default=0.)
    main(cli.parse_args())
