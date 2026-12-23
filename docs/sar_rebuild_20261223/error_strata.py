"""Independent mask verification, size strata and common-ship analysis for diagnostics.py.

Uses COCOeval at the default display operating point. Does not select a model
or threshold. Only closed predictions whose hashes match the report are read.
"""
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import argparse
import itertools
from pathlib import Path

import numpy as np
from diagnostics import digest, ev, group, inputs, mu, pct, read, rle, write_new

CUT = .30
SIZES = ('small', 'medium', 'large')
REFERENCES = ('cat', 'base_edge', 'deep_pair', 'deep_opt')


def mask_area(mask):
    return int(mu.area(mask))


def inter(a, b):
    if a is None or b is None:
        return 0
    return mask_area(mu.merge([a, b], intersect=True))


def model(db, groups, prediction):
    with redirect_stdout(StringIO()):
        gt = ev.COCO()
        gt.dataset = deepcopy(db)
        gt.createIndex()
        dt = gt.loadRes(str(prediction))
        val = ev.COCOeval(gt, dt, 'segm')
        val.params.imgIds = sorted(groups)
        val.params.catIds = [1]
        val.params.iouThrs = np.array([.50, .75])
        val.params.maxDets = [100]
        val.params.areaRng = val.params.areaRng[:1]
        val.params.areaRngLbl = ['all']
        val.evaluate()
    assert len(val.evalImgs) == len(groups)
    return dt, val


def summarize(cnt):
    c = dict(cnt)
    return dict(c, pd=pct(c['tp'], c['annotations']),
                omission=pct(c['uncovered_px'], c['gt_px']),
                tp_omission=pct(c['tp_gt_px'] - c['tp_inter_px'], c['tp_gt_px']),
                tp_commission=pct(c['tp_pred_px'] - c['tp_inter_px'], c['tp_pred_px']))


def verify(db, groups, objects, path, report, per_image):
    dt, val = model(db, groups, path)
    scale = {key: Counter() for key in SIZES}
    checks = Counter()
    areas = {}
    events = defaultdict(lambda: [0, 0])
    for i, rec in zip(sorted(groups), val.evalImgs):
        if rec is None:
            assert not objects[i] and not per_image[str(i)]['detections']
            continue
        assert rec['image_id'] == i and rec['gtIds'] == [r['id'] for r in objects[i]]
        rank = [k for k, sc in zip(rec['dtIds'], rec['dtScores']) if sc >= CUT]
        unique = set(rank)
        matched = rec['gtMatches'][0].astype(int)
        tp_ids = set(matched) & unique
        # Use gtMatches, as target ID 0 is a valid annotation in these data.
        hits = {k for k in matched if k > 0}
        for k, s in zip(rec['dtIds'], rec['dtScores']):
            events[float(s)][int(k not in hits)] += 1
        masks = [dt.anns[k]['segmentation'] for k in rank]
        merged = mu.merge(masks) if masks else None
        gt_masks = [rle(o) for o in objects[i]]
        gu = mu.merge(gt_masks) if gt_masks else None
        stats = Counter(
            tp=len(tp_ids), hits75=len(unique & set(rec['gtMatches'][1])),
            fp=len(unique)-len(tp_ids), fn=len(gt_masks)-len(tp_ids),
            fg_gt_px=mask_area(gu) if gu else 0, fg_pred_px=mask_area(merged) if merged else 0,
            fg_inter_px=inter(merged, gu), tp_gt_px=0, tp_pred_px=0, tp_inter_px=0,
            fn_empty_gt=0, fn_overlap=0, fn_uncovered=0, fp_bg=0, fp_localization=0,
            fp_empty=0, fp_duplicate=0)
        iou = np.array(val.ious[i, 1]).reshape(len(rec['dtIds']), len(gt_masks))
        assert iou.shape[0] >= len(rank)
        for j, (pred, k) in enumerate(zip(masks, rank)):
            if k not in tp_ids:
                if not mask_area(pred):
                    stats['fp_empty'] += 1
                elif not inter(pred, gu):
                    stats['fp_bg'] += 1
                elif np.any(iou[j] >= .50):
                    stats['fp_duplicate'] += 1
                else:
                    stats['fp_localization'] += 1
        for j, (ann, gt_mask, k) in enumerate(zip(objects[i], gt_masks, matched)):
            key = 'small' if ann['area'] < 1024 else 'medium' if ann['area'] < 9216 else 'large'
            a = mask_area(gt_mask)
            seen = inter(gt_mask, merged)
            detected = int(k in tp_ids)
            presence = bool(np.any(iou[:, j] >= .50))
            high = bool(np.any(iou[:len(rank), j] >= .50))
            prior = Counter(annotations=1, tp=detected, fn=1-detected, gt_px=a, uncovered_px=a-seen,
                            fn_no_support=int(not detected and not presence),
                            fn_low_only=int(not detected and presence and not high),
                            fn_competition=int(not detected and high),
                            fn_uncovered=int(not detected and not seen and a > 0),
                            tp_gt_px=0, tp_pred_px=0, tp_inter_px=0)
            if detected:
                assert high
                pred = dt.anns[int(k)]['segmentation']
                p, shared = mask_area(pred), inter(pred, gt_mask)
                assert 3 * shared >= p + a
                for name, quantity in [('tp_gt_px', a), ('tp_pred_px', p), ('tp_inter_px', shared)]:
                    stats[name] += quantity
                    prior[name] += quantity
                areas[ann['id']] = (a, p, shared)
            elif not a:
                stats['fn_empty_gt'] += 1
            elif seen:
                stats['fn_overlap'] += 1
            else:
                stats['fn_uncovered'] += 1
            scale[key].update(prior)
        confirm = per_image[str(i)]
        for key, value in stats.items():
            assert value == confirm[key], (i, key, value, confirm[key])
        checks.update(stats)
    row = next(r for r in report['rows'] if r['score'] == CUT)
    for key, value in checks.items():
        assert value == row[key], (key, value, row[key])
    for rec in report['froc']:
        tp, fp, chosen = 0, 0, (0, 0)
        for s in sorted(events, reverse=True):
            tp += events[s][0]
            fp += events[s][1]
            if fp / len(groups) > rec['max_fpi']:
                break
            if tp > chosen[0]:
                chosen = tp, fp
        assert chosen == (rec['tp'], rec['fp'])
    assert len(areas) == row['tp']
    acc = Counter()
    for c in scale.values():
        assert c['fn'] == c['fn_no_support'] + c['fn_low_only'] + c['fn_competition']
        acc.update(c)
    assert acc['tp'] == checks['tp'] and acc['fn'] == checks['fn']
    assert acc['fn_uncovered'] == checks['fn_uncovered']
    assert acc['annotations'] == 5922
    assert 0 <= acc['uncovered_px'] - (row['fg_gt_px'] - row['fg_inter_px']) <= acc['gt_px'] - row['fg_gt_px']
    return areas, dict(all=summarize(acc), **{k: summarize(v) for k, v in scale.items()})


def compare(left, right, matched):
    common = matched[left].keys() & matched[right].keys()
    result = dict(left=left, right=right, common=len(common),
                  left_only=len(matched[left])-len(common), right_only=len(matched[right])-len(common))
    assert all(matched[left][k][0] == matched[right][k][0] for k in common)
    for tag, key in [(left, 'a'), (right, 'b')]:
        g, p, h = [sum(matched[tag][k][i] for k in common) for i in range(3)]
        result[key] = dict(gt_px=g, pred_px=p, overlap_px=h, omission=pct(g-h, g),
                           commission=pct(p-h, p), iou=pct(h, g+p-h))
    return result


def main(a):
    assert __debug__ and not a.out.exists()
    jobs = {tag: (path, pin) for tag, (_, path, pin, _) in inputs(a).items()} if a.bank else {}
    for tag, path, pin in a.extra:
        assert tag not in jobs
        jobs[tag] = (Path(path), pin)
    reports = {}
    for path in a.report:
        d = read(path)
        assert d['script'] == digest(Path(__file__).parent / 'diagnostics.py')
        assert not (reports.keys() & d['systems'].keys())
        reports.update(d['systems'])
    assert jobs.keys() == reports.keys()
    db, groups = ev.ground_truth(a.root / 'annotations/test2017.json', 'test')
    objects = group(db['annotations'])
    data = dict(script=digest(Path(__file__)), reports=[digest(f) for f in a.report],
                score=CUT, iou=.50, units='percent except counts, pixels and thresholds',
                scale='annotation area <1024, [1024,9216), >=9216. Per-instance pixel denominators.',
                systems={}, common=[])
    matched = {}
    for tag, (path, pin) in jobs.items():
        assert digest(path) == pin == reports[tag]['prediction']
        local = read(a.private / (tag + '.json'))
        assert len(local) == len(groups)
        matched[tag], data['systems'][tag] = verify(db, groups, objects, path, reports[tag], local)
        assert digest(path) == pin
        print(tag, 'OK', [data['systems'][tag][x]['tp'] for x in SIZES], flush=True)
    for left, right in itertools.combinations(matched, 2):
        if left in REFERENCES or right in REFERENCES:
            data['common'].append(compare(left, right, matched))
    write_new(a.out, data, indent=2)
    print('VERIFIED', len(jobs), len(data['common']), digest(a.out), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--report', action='append', required=True, type=Path)
    for k in ['root', 'private', 'out', 'bank', 'pred-root']:
        cli.add_argument('--'+k, type=Path, required=k in ('root', 'private', 'out'))
    cli.set_defaults(cats=['cat_base', 'cat'])
    cli.add_argument('--extra', action='append', default=[], nargs=3,
                     metavar=('TAG', 'PREDICTIONS', 'SHA256'))
    main(cli.parse_args())
