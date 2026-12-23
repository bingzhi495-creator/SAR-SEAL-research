"""Paired HRSID source-prefix bootstrap of fixed-score SAR diagnostics.

Inputs are aggregated diagnostics plus private per-image counts, never model
weights or running inference jobs. The same image clusters are drawn for both
systems. Differences are candidate minus reference. See ERROR_INTERVALS.md.
"""
import argparse
from pathlib import Path
import numpy as np
from diagnostics import digest, ev, read, write_new

SEED = 20261223
REPS = 2000
FIELDS = ('images', 'annotations', 'detections', 'tp', 'fp', 'fn', 'fp_bg', 'tp_gt_px',
          'tp_inter_px', 'tp_pred_px', 'fg_gt_px', 'fg_inter_px', 'fg_pred_px',
          'pairs', 'merged_pairs', 'pairs50', 'pairs75', 'split_gt')
DEFAULT = [('deep_pair', 'cat'), ('deep_opt', 'cat'), ('deep_pair', 'base_edge'),
           ('deep_opt', 'deep_pair')]


def rates(x):
    n = dict(zip(FIELDS, x.T))
    def fraction(num, den):
        return np.divide(100.0 * num, den, out=np.full(len(num), np.nan), where=den > 0)
    return dict(pd=fraction(n['tp'], n['annotations']),
                miss_rate=fraction(n['fn'], n['annotations']),
                far=fraction(n['fp'], n['detections']),
                fpi=n['fp'] / n['images'], bg_fpi=n['fp_bg'] / n['images'],
                fom=fraction(n['tp'], n['annotations'] + n['fp']),
                tp_omission=fraction(n['tp_gt_px']-n['tp_inter_px'], n['tp_gt_px']),
                tp_commission=fraction(n['tp_pred_px']-n['tp_inter_px'], n['tp_pred_px']),
                fg_omission=fraction(n['fg_gt_px']-n['fg_inter_px'], n['fg_gt_px']),
                fg_commission=fraction(n['fg_pred_px']-n['fg_inter_px'], n['fg_pred_px']),
                fg_iou=fraction(n['fg_inter_px'], n['fg_gt_px']+n['fg_pred_px']-n['fg_inter_px']),
                merged_pair_rate=fraction(n['merged_pairs'], n['pairs']),
                pairs50_rate=fraction(n['pairs50'], n['pairs']),
                pairs75_rate=fraction(n['pairs75'], n['pairs']),
                split_rate=fraction(n['split_gt'], n['annotations']))


def system(tag, results, groups, samples, private):
    rows = read(private / (tag + '.json'))
    assert set(rows) == {str(i) for i in groups}
    source = np.zeros((samples.shape[1], len(FIELDS)), dtype=np.int64)
    for i, k in groups.items():
        row = rows[str(i)]
        assert row['score'] == .30 and row['images'] == 1
        assert row['tp'] + row['fn'] == row['annotations']
        assert row['tp'] + row['fp'] == row['detections']
        source[k] += [row[name] for name in FIELDS]
    reference = next(r for r in results[tag]['rows'] if r['score'] == .30)
    assert list(source.sum(axis=0)) == [reference[x] for x in FIELDS]
    values = rates(samples @ source)
    for key, val in values.items():
        if key in reference and reference[key] is not None:
            assert abs(val[0] - reference[key]) < 1e-8
    return values


def paired(a, b):
    metrics = {}
    for k in a:
        gap = a[k] - b[k]
        valid = gap[1:][np.isfinite(gap[1:])]
        if len(valid) < .95 * REPS or not np.isfinite(gap[0]):
            metrics[k] = None
            continue
        lo, hi = np.quantile(valid, [.025, .975])
        metrics[k] = dict(delta=float(gap[0]), lo=float(lo), hi=float(hi), valid=len(valid))
    return metrics


def main(a):
    assert __debug__ and not a.out.exists()
    _, groups = ev.ground_truth(a.root / 'annotations/test2017.json', 'test')
    assert set(groups.values()) == set(range(136)) and len(groups) == 1962
    records = {}
    for f in a.report:
        x = read(f)
        assert x['script'] == digest(Path(__file__).parent / 'diagnostics.py')
        assert x['gt_sha256'] == ev.JPG_TEST
        assert not (records.keys() & x['systems'].keys())
        records.update(x['systems'])
    comparisons = a.pair or DEFAULT
    tags = sorted({k for pair in comparisons for k in pair})
    assert set(tags) <= records.keys()
    # First row reproduces the full dataset once. Subsequent rows resample 136 clusters.
    draws = np.random.default_rng(SEED).integers(0, 136, size=(REPS, 136))
    samples = np.vstack([np.ones(136, dtype=np.int64)] + [np.bincount(d, minlength=136) for d in draws])
    assert samples.shape == (REPS+1, 136) and np.all(samples.sum(axis=1) == 136)
    data = {tag: system(tag, records, groups, samples, a.private) for tag in tags}
    out = dict(score=.30, iou=.50, seed=SEED, repeats=REPS, groups=136, images=1962,
               units='percentage points except fpi and bg_fpi (FP/image)',
               method='paired source-prefix percentile bootstrap, pooled counts, 95% unadjusted',
               script=digest(Path(__file__)), reports=[digest(f) for f in a.report],
               comparisons=[])
    for cand, ref in comparisons:
        assert cand != ref
        cont = paired(data[cand], data[ref])
        out['comparisons'].append(dict(candidate=cand, reference=ref, metrics=cont))
        print(cand, ref, cont['fom'], flush=True)
    write_new(a.out, out, indent=2)
    print('VERIFIED', len(comparisons), digest(a.out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'private', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--report', action='append', type=Path, required=True)
    parser.add_argument('--pair', action='append', nargs=2, metavar=('CANDIDATE', 'REFERENCE'))
    main(parser.parse_args())
