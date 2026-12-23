"""CPU only. Diagnose fixed outputs of the closed HRSID validation run.

Read the original annotations and three existing readouts per model. Never
produce predictions, fit parameters or export image-level diagnostic data.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REF = HERE.parent / 'sar_night_20261223' / 'results'
sys.path.insert(0, str(HERE.parent / 'rfdetr_prompt_20261222'))
import evaluate as ev
import numpy as np
from pycocotools import mask
from scipy.optimize import linear_sum_assignment

NAMES = ('repeat2_best_single', 'repeat2_full', 'repeat2_rf_pair')
MODES = {'main_one': ['main', .5, 1., .6, .6, 1.5, 0],
         'main': ['main', .5, 1., .6, .6, 1.5, 2],
         'main_quality': ['main', .5, .72, .5, .15, 2., 2]}
SHOW = (50, 75, 85, 90, 95)
check = ev.require


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=ev.unique)


def grouped(rows):
    out = defaultdict(list)
    for r in rows:
        out[r['image_id']].append(r)
    return out


def nearest_gap(boxes):
    """Euclidean edge-to-edge distance between axis-aligned annotation boxes."""
    xywh = np.asarray(boxes).reshape(-1, 4)
    lo, hi = xywh[:, :2], xywh[:, :2] + xywh[:, 2:]
    delta = lo[:, None] - hi[None, :]
    gap = np.linalg.norm(np.maximum(0, np.maximum(delta, delta.transpose(1, 0, 2))), axis=2)
    np.fill_diagonal(gap, np.inf)
    return gap.min(axis=1) if len(gap) else np.empty(0)


def population(db, groups):
    ids, sizes, gaps, image_sizes = [], [], [], []
    labels = grouped(db['annotations'])
    for iid in sorted(groups):
        rows = labels[iid]
        if not rows:
            continue
        ids.extend(r['id'] for r in rows)
        sizes.extend(mask.area([mask.merge(mask.frPyObjects(r['segmentation'], 800, 800))
                                for r in rows]))
        gaps.extend(nearest_gap([r['bbox'] for r in rows]))
        image_sizes.extend([len(rows)] * len(rows))
    size, gap = np.array(sizes), np.array(gaps)
    keep = size > 0
    check(len(ids) == len(set(ids)) == 1912 and min(ids) > 0 and keep.sum() == 1911,
          'Invalid validation population')
    bands = dict(nonempty=keep, pixels_1_99=keep & (size < 100),
                 pixels_100_399=(size >= 100) & (size < 400), pixels_400_up=size >= 400,
                 neighbor_within_8px=keep & (gap <= 8), isolated_over_8px=keep & (gap > 8),
                 image_over_100_instances=keep & (np.array(image_sizes) > 100))
    check(np.array_equal(keep.astype(int), sum(bands[k].astype(int) for k in bands
                                                if k.startswith('pixels_'))), 'Area groups')
    return labels, np.array(ids), bands


def proposal_iou(labels, groups, proposals):
    records = []
    for iid in sorted(groups):
        truth = [r['bbox'] for r in labels[iid]]
        if not truth:
            continue
        boxes = [[x, y, r-x, b-y] for x, y, r, b, s in proposals['data'][str(iid)]]
        records.extend(mask.iou(boxes, truth, [0]*len(truth)).max(0)
                       if boxes else np.zeros(len(truth)))
    return np.array(records)


def upper_ap(count, total):
    """Optimistic COCO 101-point AP if all these TPs could precede all FPs."""
    if not count:
        return 0.
    return 100 * int(np.count_nonzero(np.linspace(0., 1., 101) <= count / total)) / 101


def score(db, ids, rows, expected):
    with redirect_stdout(StringIO()):
        source = ev.COCO()
        source.dataset = deepcopy(db)
        source.createIndex()
        pred = source.loadRes(deepcopy(rows))
        coco = ev.COCOeval(source, pred, 'segm')
        coco.params.catIds = [1]
        coco.params.imgIds = sorted(source.imgs)
        coco.evaluate()
        coco.accumulate()
        coco.summarize()
    prec = coco.eval['precision'][:, :, 0, 0, -1]
    rec = coco.eval['recall'][:, 0, 0, -1]
    check(prec.shape == (10, 101) and prec.min() >= 0, 'Missing samples')
    ap = 100 * prec.mean(axis=1)
    measures = dict(AP=ap.mean(), AP50=ap[0], AP75=ap[5], AP90=ap[8], AP95=ap[9],
                    AR100=100 * rec.mean())
    check(all(abs(expected['metrics'][k] - v) < 1e-9 for k, v in measures.items()),
          'COCO scores changed')
    check(len(rows) == expected['detections'], 'Wrong number of masks')

    # COCOeval stores detections in score order, GTs in annotation order for
    # each image when no entries are ignored. Validate both before grouping.
    parts = [v for v in coco.evalImgs if v is not None and v['aRng'] == coco.params.areaRng[0]]
    check(not any(v['gtIgnore'].any() or v['dtIgnore'].any() for v in parts), 'Ignored objects')
    check(np.array_equal(np.concatenate([v['gtIds'] for v in parts]), ids), 'GT order')
    check(all(np.array_equal(v['gtIds'], [t['id'] for t in source.imgToAnns[v['image_id']]])
              for v in parts), 'GT order within image')
    hits = np.concatenate([v['gtMatches'] > 0 for v in parts], axis=1)
    check(np.max(abs(hits.mean(1) - rec)) < 1e-9, 'Recall changed')
    maximum = np.zeros(len(rec), dtype=int)
    best_gt, best_dt = [], []
    for part in parts:
        i, j = len(part['dtIds']), len(part['gtIds'])
        matrix = np.asarray(coco.ious[part['image_id'], 1]).reshape(i, j)
        best_gt.extend(matrix.max(0) if i else np.zeros(j))
        best_dt.extend(matrix.max(1) if j else np.zeros(i))
        if not (i and j):
            continue
        for index, threshold in enumerate(coco.params.iouThrs):
            allowed = matrix >= threshold
            ii, jj = linear_sum_assignment(1 - allowed)
            maximum[index] += allowed[ii, jj].sum()
    check(np.all(maximum >= hits.sum(1)), 'Infeasible match count')
    best_gt = np.array(best_gt)
    order = np.argsort(-np.concatenate([v['dtScores'] for v in parts]), kind='stable')
    dt_hits = np.concatenate([v['dtMatches'] > 0 for v in parts], axis=1)[:, order]
    best_dt = np.array(best_dt)[order]
    check(np.array_equal(dt_hits.sum(1), hits.sum(1)), 'Invalid TP counts')
    detail = {}
    for ix, threshold in enumerate(coco.params.iouThrs):
        count = int(hits[ix].sum())
        bound = upper_ap(maximum[ix], len(ids))
        check(bound + 1e-9 >= ap[ix], 'AP exceeds bound')
        key = str(round(100 * threshold))
        detail[key] = dict(AP=float(ap[ix]), matched=count, missed=int(len(ids) - count),
                           covered_any=int((best_gt >= threshold).sum()),
                           max_matching=int(maximum[ix]), relaxed_AP_bound=bound,
                           gap_to_bound=bound - float(ap[ix]))
        # One fixed global review budget, independent of scores and IoU cutoff.
        top = best_dt[:len(ids)][~dt_hits[ix, :len(ids)]]
        detail[key]['false_positives_first_1912'] = dict(
            count=len(top), below_iou10=int((top < .1).sum()),
            iou10_to_below50=int(((top >= .1) & (top < .5)).sum()),
            iou50_to_below_threshold=int(((top >= .5) & (top < threshold)).sum()),
            already_matched_object=int((top >= threshold).sum()))
        check(len(top) == sum(list(detail[key]['false_positives_first_1912'].values())[1:]),
              'Unclassified FP')
    return dict(metrics=measures, detections=len(rows),
                images_at_cap=sum(len(v['dtIds']) == 100 for v in parts),
                relaxed_AP_bound=float(np.mean([v['relaxed_AP_bound'] for v in detail.values()])),
                thresholds=detail), hits, best_gt


def set_changes(left, right):
    def keys(rows):
        return Counter((r['image_id'], r['segmentation']['counts']) for r in rows)
    a, b = keys(left), keys(right)
    return dict(retained=sum((a & b).values()), removed=sum((a - b).values()),
                added=sum((b - a).values()))


def summarize(band, box, matched, best):
    summary = dict(instances=int(band.sum()), thresholds={})
    for t in SHOW:
        k = (t - 50) // 5
        left, middle, right = [matched[name][k] for name in MODES]
        def count(cond):
            return int((band & cond).sum())
        missed = ~right
        any_mask = best >= np.linspace(.5, .95, 10)[k]
        summary['thresholds'][str(t)] = dict(
            one_matched=count(left), with_backups_matched=count(middle),
            quality_matched=count(right), quality_missed=count(missed),
            backup_gain=count(~left & middle), backup_loss=count(left & ~middle),
            quality_gain=count(~middle & right), quality_loss=count(middle & ~right),
            missed_box_below50=count(missed & (box < .5)),
            missed_box50_to_below75=count(missed & (box >= .5) & (box < .75)),
            missed_box75_up=count(missed & (box >= .75)),
            missed_but_mask_available=count(missed & any_mask),
            missed_box75_up_no_mask=count(missed & (box >= .75) & ~any_mask))
    return summary


def stratified(bands, matched):
    """Check proximity within area bands after excluding overloaded images."""
    out = {}
    for label, area in bands.items():
        if label != 'nonempty' and not label.startswith('pixels_'):
            continue
        out[label] = {}
        for zone in ('neighbor_within_8px', 'isolated_over_8px'):
            take = area & bands[zone] & ~bands['image_over_100_instances']
            out[label][zone] = dict(instances=int(take.sum()),
                                    matched={str(t):int((matched[(t-50)//5] & take).sum())
                                             for t in SHOW})
    return out


def analyze(folder, record, db, groups, labels, ids, bands):
    pred = folder / 'pred'
    scores = read(folder / 'scores.json')
    receipt = read(pred / 'receipt.json')
    proposal_path = folder / 'val' / 'boxes.json'
    proposals = read(proposal_path)
    check(ev.digest(folder / 'scores.json') == record['scores_digest']
          and scores['gt_sha256'] == ev.JPG_TRAIN and scores['split'] == 'val'
          and scores['sorted_names_sha256'] == ev.SPLITS['val'][3]
          and scores['scoring_sha256'] == ev.digest(Path(ev.__file__)), 'Mismatched scores')
    check(receipt['proposal'] == ev.digest(proposal_path) and receipt['meta'] == proposals['meta']
          and receipt['meta']['split'] == 'val' and not receipt['meta']['oracle']
          and receipt['meta']['roster'] == ev.SPLITS['val'][3]
          and set(proposals['data']) == set(map(str, groups)), 'Mismatched proposals')
    box = proposal_iou(labels, groups, proposals)
    report, matched, rows, available = {}, {}, {}, {}
    for name, config in MODES.items():
        expected = scores['results'][name]
        info = receipt['results'][name]
        check(info['config'] == config and info['sha256'] == expected['sha256'],
              'Mismatched readout')
        rows[name], _, unsorted = ev.read_detections(pred / (name + '.jsonl'), groups, info['sha256'])
        check(unsorted == 0, 'Unsorted predictions')
        report[name], matched[name], available[name] = score(db, ids, rows[name], expected)
        check(abs(report[name]['metrics']['AP'] - record['readouts'][name]) < 1e-9,
              'Mismatched comparison table')
        print(folder.name, name, round(report[name]['metrics']['AP'], 6), flush=True)
    return dict(proposals=receipt['meta']['boxes'], readouts=report,
                backup_change=set_changes(rows['main_one'], rows['main']),
                score_change=set_changes(rows['main'], rows['main_quality']),
                by_gt={k:summarize(band, box, matched, available['main_quality'])
                       for k, band in bands.items()},
                quality_excluding_over_100=stratified(bands, matched['main_quality']))


def run(night, root, out):
    check(read(night / 'status.json')['status'] == 'complete', 'Need closed archive')
    audit = read(REF / 'final_checks.json')
    check(ev.digest(REF / 'final_checks.json') == read(REF / 'coverage.json')['final_checks_sha256']
          and audit['board_sha256'] == ev.digest(night / 'board.json')
          and audit['primary'] == 'main_quality' and audit['split'] == 'val', 'Wrong archive')
    board = {r['name']:r for r in read(night / 'board.json')['runs']}
    db, groups = ev.ground_truth(root / 'annotations' / 'train2017.json', 'val')
    labels, ids, bands = population(db, groups)
    counts = [len(labels[key]) for key in groups]
    report = dict(split='val', images=len(groups), gt_count=len(ids), prefixes=len(set(groups.values())),
                  empty_gt_masks=1, gt_nonempty=1911, max_dets=100,
                  images_over_100_instances=sum(x > 100 for x in counts),
                  cap_excess_instances=sum(max(0, x-100) for x in counts),
                  max_instances_per_image=max(counts), validation_audit_sha256=ev.digest(REF / 'final_checks.json'),
                  notes='COCO scores include all 1912 GT. Area and gap diagnostics exclude one empty mask. '
                  'Relaxed bounds use per-IoU maximum one-to-one matching and perfect TP-first order. '
                  'They are not measured AP or attainable improvements.',
                  systems={k:analyze(night / 'runs' / k, board[k], db, groups, labels, ids, bands)
                           for k in NAMES})
    with out.open('x', encoding='utf8') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('night', 'root', 'out'):
        parser.add_argument('--' + field, type=Path, required=True)
    run(**vars(parser.parse_args()))
