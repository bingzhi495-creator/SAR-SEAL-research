"""Re-read the 15 completed pairs. Reuse each prefix draw across all fixed seeds.

This is a retrospective validation audit. There is no fitting, model selection,
inference or access to test data. The private COCO files must stay local.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from night_check import Checker, digest, evidence, read, check, strict


def summarize(values):
    low, high = np.quantile(values[1:], [.025, .975], axis=0)
    return {key:dict(delta=float(values[0,i]), lo=float(low[i]), hi=float(high[i]))
            for i, key in enumerate(strict.PAIRED)}


def main(night, root, out, supplement):
    last = read(night / 'last_check.json')
    path = night / last['directory'] / 'checks.json'
    audit, extra = read(path), read(supplement)
    check(last['stage'] == 'final' and read(night / 'status.json')['status'] == 'complete'
          and digest(path) == last['sha256'] == extra['final_checks_sha256']
          and digest(night / 'board.json') == audit['board_sha256'] == last['board'],
          'Need matching closed run and supplement')
    runs = evidence(night, read(night / 'board.json'))
    out.mkdir(parents=True, exist_ok=False)
    checker = Checker(root / 'annotations/train2017.json', out / 'private', runs)
    check(checker.weight_sha == audit['weights_sha256'], 'Draws changed')
    results = {}
    for label, row in extra['matched'].items():
        left, right = label.split(' minus ')
        diffs, individual = [], {}
        for seed in row['by_seed']:
            arm, control = [checker.verify(prefix + '_' + seed) for prefix in (left, right)]
            contrast = checker.contrast(arm, control)
            if not left.startswith('d_'):
                check(contrast['same_proposal_receipt'], 'Different mask proposals')
            diffs.append(checker.draws[arm] - checker.draws[control])
            individual[seed] = contrast
        # Use the SAME scene-prefix multiplicities for all comparisons in a draw.
        # Only the prefixes vary. Do not treat the seeds as independent images.
        fixed = summarize(np.mean(np.stack(diffs, axis=0), axis=0))
        check(all(abs(t['delta'] - row['mean'][key]) < 1e-9 for key,t in fixed.items()),
              'Paired mean does not agree with unrounded validation table')
        results[label] = dict(pairs=individual, fixed_seed_mean=fixed)
    data = dict(split='val', primary='main_quality', images=552, annotations=1912,
                final_checks_sha256=last['sha256'], supplement_sha256=digest(supplement),
                weights_sha256=checker.weight_sha, draws=audit['draws'], groups=audit['groups'],
                analysis='Mean of paired AP differences over completed fixed seeds using the same '
                'prefix draws, 95% percentile interval. Exploratory, no correction for search, '
                'multiple comparisons, or training variability.',
                contrasts=results, checked=checker.checked)
    with (out / 'paired_checks.json').open('x', encoding='utf8') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')
    print('Verified', len(checker.checked), 'readouts in', len(results), 'contrasts')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('night','root','out','supplement'):
        p.add_argument('--'+field, type=Path, required=True)
    args = p.parse_args()
    main(args.night, args.root, args.out, args.supplement)
