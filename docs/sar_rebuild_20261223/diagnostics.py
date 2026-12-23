"""SAR ship instance diagnostics on closed, digest-checked HRSID COCO predictions.

Run only on completed exports. The aggregate JSON is publishable, the optional
per-image files are private. See ERROR_METHOD.md for definitions and caveats.
"""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import argparse
import json
import math
import re
import sys

import numpy as np
from pycocotools import mask as mu

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / 'sar_compare_20261223'
sys.path.insert(0, str(REFERENCE))
from cases import digest, ev, group, inputs, read, rle
from pairs import pair_index

SCORES = (.1, .2, .3, .4, .5, .6)
FPI_LIMITS = (.1, .25, .5, 1., 2.)
PAIR_PIN = '9a4723e5d7fc1fa347efb0d52a16aee59759a4aeef9fee16db0e67d7c2cf6708'


def area(masks):
    return np.asarray(mu.area(list(masks)), dtype=np.int64) if masks else np.empty(0, np.int64)


def union(masks):
    if not masks:
        return None, 0
    m = mu.merge(list(masks))
    return m, int(mu.area(m))


def associate(iou, minimum):
    """Stable descending detection order, unused GT with highest IoU, last GT on ties."""
    tt = np.full(len(iou), -1, dtype=np.int64)
    used = np.zeros(iou.shape[1], bool)
    for j, row in enumerate(iou):
        ids = np.flatnonzero((row >= minimum) & ~used)[::-1]
        if len(ids):
            k = ids[row[ids].argmax()]
            tt[j], used[k] = k, True
    return tt


def truth(masks):
    regions = pair_index(mu.toBbox(masks)) if masks else np.empty((0, 2), np.int64)
    gt, gt_px = union(masks)
    sizes = area(masks)
    assert (sizes[regions] > 0).all()
    return masks, sizes, regions, gt, gt_px


def match(t, records):
    g, ga, _, _, _ = t
    rows = sorted(records, key=lambda r: -r['score'])[:100]
    scores = np.asarray([r['score'] for r in rows], dtype=np.float64)
    pd = [r['segmentation'] for r in rows]
    pa = area(pd)
    mat = mu.iou(pd, g, [0] * len(g)) if pd and g else np.zeros((len(pd), len(g)))
    assert np.isfinite(mat).all() and (mat >= 0).all() and (mat <= 1).all()
    # Recover exact integer pairwise intersections from IoU and two integer areas.
    inter = np.rint((pa[:, None] + ga) * mat / (1 + mat)).astype(np.int64)
    assert (inter <= ga).all() and (inter <= pa[:, None]).all()
    assert np.allclose(inter, mat * (pa[:, None] + ga - inter), atol=1e-6, rtol=0)
    return scores, pd, pa, mat, inter, associate(mat, .5), associate(mat, .75)


def split_targets(g, ga, pd, pa, inter):
    """Two mostly pure, substantially distinct fragments of one incomplete GT."""
    flags = []
    if len(pd) < 2:
        return flags
    candidates = (5 * inter >= ga) & (2 * inter >= pa[:, None]) & (inter > 0)
    for j in np.flatnonzero((candidates.sum(axis=0) >= 2) & (5 * inter.max(axis=0) < 4 * ga)):
        idx = np.flatnonzero(candidates[:, j])
        for a, b in combinations(idx, 2):
            overlap = int(mu.area(mu.merge([g[j], pd[a], pd[b]], intersect=True)))
            covered = int(inter[a, j] + inter[b, j]) - overlap
            if 2 * covered >= ga[j] and 10 * overlap <= covered:
                flags.append((int(j), int(a), int(b)))
                break
    return flags


def scene(t, d, n, details=False):
    g, ga, pairs, gt, gt_px = t
    _, pd, pa, mat, inter, m, u = (x[:n] for x in d)
    ok = m >= 0
    gmatch = m[ok]
    hit = np.zeros(len(g), bool)
    hit[gmatch] = True
    strict = np.zeros(len(g), bool)
    strict[u[u >= 0]] = True
    best = mat.max(axis=1) if g else np.zeros(n)
    tp = int(ok.sum())
    assert tp == int(hit.sum()) and int(strict.sum()) == int((u >= 0).sum())
    actual = inter[np.flatnonzero(ok), gmatch]
    pgt = inter.sum(axis=0) > 0
    both = hit[pairs].all(axis=1)
    covered = (2 * inter >= ga) & (ga > 0)
    # A single prediction covers both ships, without two separate successful matches.
    seals = covered[:, pairs].all(axis=2).any(axis=0) & ~both
    split = split_targets(g, ga, pd, pa, inter)
    pu, pu_px = union(pd)
    fg_inter = int(mu.area(mu.merge([pu, gt], intersect=True))) if pu and gt else 0
    assert 0 <= fg_inter <= min(gt_px, pu_px)
    flags = dict(
        fp_bg=(pa > 0) & (best == 0),
        fp_localization=(best > 0) & (best < .50),
        fp_duplicate=~ok & (best >= .50),
        fp_empty=pa == 0,
        fn_uncovered=~hit & ~pgt & (ga > 0),
        fn_overlap=~hit & pgt,
        fn_empty_gt=ga == 0,
    )
    counts = dict(
        images=1, annotations=len(g), detections=n, tp=tp, fp=n-tp, fn=len(g)-tp,
        hits75=int(strict.sum()), pairs=len(pairs), pairs50=int(both.sum()),
        pairs75=int(strict[pairs].all(axis=1).sum()), merged_pairs=int(seals.sum()),
        split_gt=len(split), tp_gt_px=int(ga[gmatch].sum()), tp_pred_px=int(pa[ok].sum()),
        tp_inter_px=int(actual.sum()), fg_gt_px=gt_px, fg_pred_px=pu_px, fg_inter_px=fg_inter,
        **{k: int(v.sum()) for k, v in flags.items()})
    assert counts['fp'] == sum(counts[k] for k in flags if k.startswith('fp_'))
    assert counts['fn'] == sum(counts[k] for k in flags if k.startswith('fn_'))
    if details:
        idx = {k: np.flatnonzero(v).tolist() for k, v in flags.items()}
        idx.update(matched_gt=m.tolist(), split_gt=split, merged_pairs=pairs[seals].tolist())
        return counts, idx
    return counts


def pct(num, den):
    return 100 * num / den if den else None


def describe(c, cut):
    tp, fp, fn = (c[x] for x in ('tp', 'fp', 'fn'))
    gta, pda, ov = (c['tp_' + x + '_px'] for x in ('gt', 'pred', 'inter'))
    gtu, pdu, both = (c['fg_' + x + '_px'] for x in ('gt', 'pred', 'inter'))
    return dict(c, score=cut, pd=pct(tp, tp+fn), miss_rate=pct(fn, tp+fn),
                precision=pct(tp, tp+fp), far=pct(fp, tp+fp), fpi=fp/c['images'],
                f1=pct(2*tp, 2*tp+fp+fn), fom=pct(tp, tp+fn+fp),
                tp_omission=pct(gta-ov, gta), tp_commission=pct(pda-ov, pda),
                fg_omission=pct(gtu-both, gtu), fg_commission=pct(pdu-both, pdu),
                fg_iou=pct(both, gtu+pdu-both), merged_pair_rate=pct(c['merged_pairs'], c['pairs']),
                split_rate=pct(c['split_gt'], tp+fn))


def froc(events, images, annotations):
    """Empirical detection probability achievable under fixed FP/image caps. No interpolation."""
    counts = np.array([events[s] for s in sorted(events, reverse=True)], dtype=np.int64).reshape(-1, 2)
    running = np.vstack([np.zeros((1, 2), dtype=np.int64), counts.cumsum(axis=0)])
    results = []
    for limit in FPI_LIMITS:
        eligible = running[running[:, 1] <= math.floor(limit * images + 1e-9)]
        # Among equal TP counts use the smallest achievable number of false alarms.
        tp, fp = map(int, eligible[eligible[:, 0].argmax()])
        results.append(dict(max_fpi=limit, pd=pct(tp, annotations), tp=tp, fp=fp, fpi=fp/images))
    return results


def write_new(p, data, indent=None):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf8', newline='\n') as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=indent)
        f.write('\n')


def run_system(tag, name, pin, path, gt, ref, private):
    assert re.fullmatch(r'[A-Za-z0-9_.-]{1,110}', tag) and tag not in ('.', '..')
    assert digest(path) == pin
    by_image = group(read(path))
    assert set(by_image) <= set(gt)
    for rows in by_image.values():
        for r in rows:
            assert r['category_id'] == 1 and r['segmentation']['size'] == [800, 800]
            assert isinstance(r['segmentation']['counts'], str) and 0 <= r['score'] <= 1
    events = defaultdict(lambda: [0, 0])
    totals = [Counter() for _ in SCORES]
    per_image = {}
    for i, t in gt.items():
        d = match(t, by_image[i])
        for score, target in zip(d[0], d[-2]):
            events[float(score)][int(target < 0)] += 1
        computed = {}
        for cut, total in zip(SCORES, totals):
            n = int((d[0] >= cut).sum())
            if n not in computed:
                computed[n] = scene(t, d, n, details=True)
            stats, idx = computed[n]
            total.update(stats)
            if cut == .30 and private:
                per_image[i] = dict(describe(stats, cut), indices=idx)
    rows = [describe(c, cut) for c, cut in zip(totals, SCORES)]
    for row in rows:
        assert row['images'] == len(gt) and row['annotations'] == 5922 and row['pairs'] == 834
        assert row['fn_empty_gt'] == 4
        if ref is not None:
            assert ref['prediction'] == pin
            old = next(r for r in ref['rows'] if r['score'] == row['score'])
            assert old['hits50'] == row['tp']
            for key in ['detections', 'hits75', 'pairs50', 'pairs75']:
                assert old[key] == row[key], (tag, key, row[key], old[key])
        tp, fp = map(sum, zip(*([x for s, x in events.items() if s >= row['score']] + [[0, 0]])))
        assert tp == row['tp'] and fp == row['fp']
    assert digest(path) == pin
    if private:
        write_new(private / (tag + '.json'), per_image)
    return dict(name=name, prediction=pin, rows=rows, froc=froc(events, len(gt), rows[0]['annotations']))


def self_test():
    def mask(a, b, y=10):
        arr = np.zeros((800, 800), np.uint8, order='F')
        arr[y:y+10, a:b] = 1
        return mu.encode(arr)
    def assess(g, p):
        t = truth(g)
        d = match(t, [dict(score=.9, segmentation=m) for m in p])
        return scene(t, d, len(p))
    g, h, empty = mask(0, 10), mask(12, 22), mask(0, 0)
    assert assess([g, h], [mask(0, 22)])['merged_pairs'] == 1
    assert assess([g], [mask(0, 5), mask(5, 10)])['split_gt'] == 1
    assert assess([g], [mask(0, 5), mask(0, 5)])['split_gt'] == 0
    c = assess([g, h], [g, g, empty, mask(8, 10), mask(30, 35)])
    assert (c['fp_bg'], c['fp_duplicate'], c['fp_empty'], c['fp_localization']) == (1, 1, 1, 1)
    assert c['fn_uncovered'] == 1 and c['fn_overlap'] == 0
    assert assess([g], [mask(0, 4)])['fn_overlap'] == 1
    assert assess([], [g])['fp_bg'] == 1 and assess([g], [])['fn'] == 1
    assert assess([empty], [])['fn_empty_gt'] == 1
    assert describe(assess([g], [mask(0, 7)]), .3)['tp_omission'] == 30
    assert describe(assess([g], [mask(0, 20)]), .3)['tp_commission'] == 50
    assert describe(assess([], []), .3)['fg_iou'] is None
    assert froc({.5: [1, 2]}, 10, 1)[0]['tp'] == 0
    assert froc({.5: [1, 2]}, 10, 1)[1]['tp'] == 1


def main(a):
    if not __debug__:
        raise RuntimeError('Run Python without optimization to enable all verification checks.')
    assert not a.out.exists()
    self_test()
    db, groups = ev.ground_truth(a.root / 'annotations/test2017.json', 'test')
    assert len(groups) == 1962 and len(db['annotations']) == 5922
    assert not any(t.get('iscrowd') or t.get('ignore') for t in db['annotations'])
    annotations = group(db['annotations'])
    gt = {i: truth([rle(o) for o in annotations[i]]) for i in groups}
    assert sum(len(t[2]) for t in gt.values()) == 834
    assert sum(not t[0] for t in gt.values()) == 1
    pin = REFERENCE / 'results/pairs.json'
    assert digest(pin) == PAIR_PIN
    baseline = read(pin)['systems']
    jobs = {}
    if a.bank or a.pred_root:
        assert a.bank and a.pred_root
        for tag, (label, path, sha, _) in inputs(a).items():
            jobs[tag] = (label, path, sha)
        assert set(jobs) == set(baseline)
    for tag, label, path, sha in a.extra:
        assert tag not in jobs and tag not in baseline
        jobs[tag] = (label, Path(path), sha)
    assert jobs
    result = dict(images=len(groups), annotations=5922, pairs=834, gt_sha256=ev.JPG_TEST,
                  max_dets=100, iou=.50, units='percent except counts, scores, IoU thresholds and FP/image',
                  script=digest(Path(__file__)), prior_pairs=PAIR_PIN, systems={})
    for tag, (name, path, sha) in jobs.items():
        metrics = run_system(tag, name, sha, path, gt, baseline.get(tag), a.private)
        result['systems'][tag] = metrics
        row = metrics['rows'][2]
        print(tag, {k: row[k] for k in ('tp', 'fp', 'fn', 'merged_pairs', 'split_gt')}, flush=True)
    write_new(a.out, result, indent=2)
    print('VERIFIED', len(jobs), digest(a.out), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ['root', 'out', 'bank', 'pred-root', 'private']:
        cli.add_argument('--'+key, type=Path, required=key in ('root', 'out'))
    cli.add_argument('--extra', action='append', default=[], nargs=4,
                     metavar=('TAG', 'LABEL', 'PREDICTIONS', 'SHA256'))
    cli.set_defaults(cats=['cat_base', 'cat'])
    main(cli.parse_args())
