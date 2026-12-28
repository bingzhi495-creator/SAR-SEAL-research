"""Post-test diagnostics. They motivated robust.py, but never enter its fit or calibration."""
import argparse
import json
from pathlib import Path
import numpy as np


def interval(values):
    rng = np.random.default_rng(88192)
    x = rng.choice(values, (10000, len(values))).mean(axis=1)
    return {'mean': float(values.mean()), 'ci95': np.quantile(x, [.025, .975]).tolist()}


def check(path, ref):
    runs = [json.loads((path / str(seed) / 'item_scores.json').read_text()) for seed in ref['seeds']]
    pos = np.array(runs[0]['positive'])
    assert all(np.array_equal(x['positive'], pos) for x in runs)
    assert len(runs) == 3

    def matrix(key, field):
        return np.array([x['actions'][key][field] for x in runs])

    cand = np.stack([matrix('pair' + str(i), 'dice')[:, pos] for i in range(4, 7)], axis=-1)
    same = cand.max(2)
    fixed = matrix('fixed', 'dice')[:, pos]
    assert np.allclose(same, matrix('oracle', 'dice')[:, pos])
    assert np.allclose(fixed.mean(1), ref['actions']['fixed']['per_seed'])
    # For a held seed, use the light(s) that the other seeds prefer on this very
    # test object, with access to ground truth. Average ties uniformly.
    replay = np.empty_like(fixed)
    for s in range(3):
        rest = np.delete(cand, s, axis=0).mean(0)
        ties = rest == rest.max(1, keepdims=True)
        replay[s] = (cand[s] * ties).sum(1) / ties.sum(1)
    assert (replay <= same + 1e-12).all()
    all_agree = (cand == same[..., None]).all(0).any(1)
    shared = cand.mean(0).max(1)
    result = {
        'seeds': ref['seeds'], 'positives': int(pos.sum()),
        'common_best_light_including_ties': int(all_agree.sum()),
        'individual_oracle': float(same.mean()), 'shared_oracle': float(shared.mean()),
        'other_two_seeds_oracle': float(replay.mean()),
        'other_two_minus_fixed': interval((replay - fixed).mean(0)),
        'individual_minus_other_two': interval((same - replay).mean(0))
    }
    for key in ['local', 'fixed']:
        a = matrix(key, 'alarm')
        counts = a[:, pos].sum(1)
        assert np.isclose(counts.mean()/pos.sum(), ref['actions'][key]['alarm_recall'])
        result[key + '_detected'] = counts.astype(int).tolist()
        if (~pos).any():
            assert np.array_equal(a[:, ~pos].sum(1), ref['actions'][key]['clean_false_alarms'])
    delta = matrix('local', 'alarm') - matrix('fixed', 'alarm')
    result['recall_change'] = interval(delta[:, pos].mean(0))
    result['false_alarm_rate_change'] = interval(delta[:, ~pos].mean(0)) if (~pos).any() else None
    result['newly_detected'] = (delta[:, pos] > 0).sum(1).tolist()
    result['newly_missed'] = (delta[:, pos] < 0).sum(1).tolist()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('private', type=Path, help='Parent directory of washer/ and screw/')
    args = parser.parse_args()
    out = {name: check(args.private / name, json.loads(Path(name+'_result.json').read_text()))
           for name in ['washer', 'screw']}
    Path('stability.json').write_text(json.dumps(out, allow_nan=False, indent=2))
    print(out)
