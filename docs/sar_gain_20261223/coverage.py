"""Compare final proposals, masks and COCO matches on two closed validation runs.

Only count paired GT status changes, never export image- or object-level data.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnose as diag

ev, check = diag.ev, diag.check
ARM = 'main_quality'
PINS = dict(base_edge='b0f52435a4c0a3bb68ca485d5b68b3e24eaee0b73d56d9637f31a35b83cadc4f',
            local_pair='2c654b5ec5d196b5e00ba70dbbc583ad07b7da3f327c6b298411aa3bdf8db32b')
THRESHOLDS = (50, 75, 90)


def arm(name, folder, db, groups, labels, ids):
    scores = diag.read(folder / 'scores.json')
    pred = folder / 'pred'
    receipt = diag.read(pred / 'receipt.json')
    path = folder / 'boxes.json'
    proposals = diag.read(path)
    m = proposals['meta']
    check(scores['gt_sha256'] == ev.JPG_TRAIN and scores['split'] == 'val'
          and scores['images'] == len(groups) == 552 and scores['annotations'] == len(ids)
          and scores['sorted_names_sha256'] == ev.SPLITS['val'][3]
          and scores['scoring_sha256'] == ev.digest(Path(ev.__file__))
          and scores['max_dets'] == [1, 10, 100], 'Wrong score protocol')
    check(receipt['proposal'] == ev.digest(path) and receipt['meta'] == m
          and not m['oracle'] and m['split'] == 'val' and m['roster'] == ev.SPLITS['val'][3]
          and m['images'] == len(groups) and set(proposals['data']) == set(map(str, groups))
          and sum(map(len, proposals['data'].values())) == m['boxes'], 'Mismatched proposals')
    expected = scores['results'][ARM]
    record = receipt['results'][ARM]
    check(record['config'] == diag.MODES[ARM]
          and record['sha256'] == expected['sha256'] == PINS[name], 'Wrong readout')
    rows, _, unsorted = ev.read_detections(pred / (ARM + '.jsonl'), groups, PINS[name])
    check(unsorted == 0, 'Unsorted detections')
    stats, matched, best = diag.score(db, ids, rows, expected)
    box = diag.proposal_iou(labels, groups, proposals)
    check(box.shape == best.shape == ids.shape, 'Inconsistent truth population')
    report = dict(metrics=stats['metrics'], proposals=m['boxes'], detections=len(rows),
                  images_at_cap=stats['images_at_cap'], boxes_sha256=receipt['proposal'],
                  jsonl_sha256=PINS[name], first_1912_fp={
                      str(t): stats['thresholds'][str(t)]['false_positives_first_1912']
                      for t in THRESHOLDS})
    return dict(report=report, meta=m, box=box, best=best, matched=matched)


def paired(take, base, tiles, t):
    i = (t - 50) // 5
    threshold = np.linspace(.5, .95, 10)[i]
    left, right = base['matched'][i], tiles['matched'][i]

    def count(flag):
        return int((take & flag).sum())

    def changes(a, b):
        return dict(base=count(a), tiles=count(b), gained=count(~a & b), lost=count(a & ~b),
                    net=count(b) - count(a), missed_both=count(~a & ~b))

    def other_side(event, other):
        # This decomposition describes alternatives on the side missing the GT.
        # One box can cover several GTs and the mask may use a different box.
        any_mask = other['best'] >= threshold
        coarse = other['box'] >= .5
        x = dict(no_mask_box_below50=count(event & ~any_mask & ~coarse),
                 no_mask_box50_up=count(event & ~any_mask & coarse),
                 mask_present_unmatched=count(event & any_mask))
        check(sum(x.values()) == count(event), 'Miss counts failed')
        return x

    return dict(any_box=changes(base['box'] >= threshold, tiles['box'] >= threshold),
                any_mask=changes(base['best'] >= threshold, tiles['best'] >= threshold),
                coco_tp=changes(left, right),
                gained_base_miss=other_side(~left & right, base),
                lost_tiles_miss=other_side(left & ~right, tiles))


def run(root, base, tiles, out):
    db, groups = ev.ground_truth(root / 'annotations' / 'train2017.json', 'val')
    labels, ids, bands = diag.population(db, groups)
    ref = arm('base_edge', base, db, groups, labels, ids)
    alt = arm('local_pair', tiles, db, groups, labels, ids)
    a, b = ref['meta'], alt['meta']
    check(a['sources'] == b['sources'][:1] and len(b['sources']) == 2
          and a['weights'] == [1.] and b['weights'] == [1., .65] and a['cut'] == b['cut'] == .02
          and a['grid'] == ['mask'] and b['grid'] == ['mask'] * 2
          and b['variant'] == 'baseline' and b['mask_shift'] == 0, 'Unexpected view combination')
    for label in ('neighbor_within_8px', 'isolated_over_8px'):
        bands[label + '_at_most_100_instances'] = bands[label] & ~bands['image_over_100_instances']
        bands[label + '_pixels_1_99'] = bands[label] & bands['pixels_1_99']
    summary = dict(split='val', images=len(groups), annotations=len(ids), max_dets=100,
                   arm=ARM, prefixes=len(set(groups.values())), base='base_edge', tiles='local_pair',
                   notes=[
                       'AP uses all 1912 annotations. Paired counts exclude one empty GT raster.',
                       'Gained and lost are per-GT transitions from base_edge to local_pair.',
                       'Any-box and any-mask test maximum IoU at the indicated threshold. '
                       'Only coco_tp uses one-to-one score-ordered mask matching.',
                       'Miss breakdowns always split boxes at 0.50. They describe associations, '
                       'not causal attribution. Pixel counts use raster mask area.',
                       'Nearest-neighbor distance is the Euclidean gap between annotation boxes. '
                       'Groups overlap. The image cap applies to detections, not the GT count.'],
                   base_edge=ref['report'], local_pair=alt['report'],
                   delta={k: alt['report']['metrics'][k] - v for k, v in ref['report']['metrics'].items()},
                   groups={label: dict(count=int(band.sum()), thresholds={
                       str(t): paired(band, ref, alt, t) for t in THRESHOLDS})
                           for label, band in bands.items()})
    for t in THRESHOLDS:
        g = summary['groups']['nonempty']['thresholds'][str(t)]
        for name, side in (('base', ref), ('tiles', alt)):
            check(g['coco_tp'][name] == int(side['matched'][(t - 50) // 5].sum()),
                  'Empty raster affected mask matches')
    raw = json.dumps(summary, indent=2, allow_nan=False)
    with out.open('x', encoding='utf8', newline='\n') as stream:
        stream.write(raw + '\n')
    print('mask AP', ref['report']['metrics']['AP'], alt['report']['metrics']['AP'])
    for label, row in summary['groups'].items():
        print(label, row['count'], [v['coco_tp']['net'] for v in row['thresholds'].values()])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'base', 'tiles', 'out'):
        cli.add_argument('--' + key, required=True, type=Path)
    run(**vars(cli.parse_args()))
