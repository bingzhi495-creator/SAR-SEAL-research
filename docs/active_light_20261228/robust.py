"""Post-hoc analysis of relative switching targets, conditional on existing split and maps."""
import argparse
import json
from pathlib import Path
import numpy as np
from segment import SEEDS, meta
from policy import features, forest, summarize_train, training_rows, TILES
from stability import interval

TAGS = ('one', 'average', 'object_min', 'block_min')


def relative_targets(g, student, f):
    # dimensions: teacher, object with anchor, tile, relative action
    h = g - g[..., f:f+1]
    assert (h[..., f] == 0).all()
    whole = h.sum(axis=2)
    worst = whole.argmin(axis=0)
    selected = np.take_along_axis(h, worst[None, :, None, :], axis=0)[0]
    np.testing.assert_allclose(selected.sum(axis=1), whole.min(axis=0), atol=1e-8)
    block = h.min(axis=0)
    assert (block.sum(axis=1) <= whole.min(axis=0) + 1e-8).all()
    return dict(one=h[student], average=h.mean(axis=0), object_min=selected, block_min=block)


def train(path):
    train_set = dict(np.load(path/'Train.npz'))
    _, _, w = meta(train_set)
    data, fixed = [], []
    for seed in SEEDS:
        oof = np.load(path/str(seed)/'oof.npy', mmap_mode='r')
        t, area, val = summarize_train(train_set, oof, w)
        f, g, _, _, weights = training_rows(train_set, oof, w, t, area)
        data.append((f, g, np.repeat(weights, TILES)))
        fixed.append(int(val[4:7].argmax()))
    gains = np.stack([r[1] for r in data])
    models = []
    for i, (x, _, weights) in enumerate(data):
        labels = relative_targets(gains, i, fixed[i])
        models.append({tag: forest(x.reshape(-1, x.shape[-1]), labels[tag].reshape(-1, 3),
                                   weights, SEEDS[i], 24) for tag in TAGS})
    return fixed, models


def decide(first, first_map, fixed, models):
    x = np.stack([features(u, p, 0) for u, p in zip(first, first_map)])
    out = {}
    for tag, model in models.items():
        scores = model.predict(x.reshape(-1, x.shape[-1])).reshape(len(first), TILES, 3).sum(1)
        assert np.all(scores[:, fixed] == 0)
        out[tag] = np.where(scores.max(1) > 0, scores.argmax(1), fixed)
    return out


def measure(path):
    fixed, models = train(path)
    first = np.load(path/'Test.npz')['x'][:, 0].copy()
    actions = []
    for i, seed in enumerate(SEEDS):
        maps = np.load(path/str(seed)/'test_predictions.npy', mmap_mode='r')
        actions.append(decide(first, maps[:, 0].copy(), fixed[i], models[i]))
    runs = [json.loads((path/str(s)/'item_scores.json').read_text()) for s in SEEDS]
    pos = np.array(runs[0]['positive'])
    assert all(np.array_equal(x['positive'], pos) for x in runs)
    for i, run in enumerate(runs):
        assert (np.array(run['actions']['fixed']['p'])[:, 4+fixed[i]] == 1).all()
    base = np.array([x['actions']['fixed']['dice'] for x in runs])[:, pos]

    def values(tag, metric):
        v = []
        for run, act in zip(runs, actions):
            matrix = np.stack([run['actions']['pair'+str(a)][metric] for a in [4, 5, 6]], axis=1)
            v.append(matrix[np.arange(len(pos)), act[tag]])
        return np.stack(v)

    report = {}
    avg = values('average', 'dice')[:, pos]
    for tag in TAGS:
        choice = np.stack([a[tag] for a in actions])
        moved = choice != np.array(fixed)[:, None]
        alarm = values(tag, 'alarm')
        dice = values(tag, 'dice')[:, pos]
        report[tag] = {
            'changed_positive': moved[:, pos].sum(1).tolist(),
            'changed_clean': moved[:, ~pos].sum(1).tolist() if (~pos).any() else None,
            'per_seed': dice.mean(1).tolist(),
            'positive_dice': float(dice.mean()),
            'compared_with_fixed': interval((dice - base).mean(0)),
            'compared_with_average': interval((dice - avg).mean(0)),
            'alarm_recall': float(alarm[:, pos].mean()),
            'clean_false_alarms': alarm[:, ~pos].sum(1).astype(int).tolist() if (~pos).any() else None,
            'gated_dice': float((dice * alarm[:, pos]).mean())
        }
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('private', type=Path)
    args = p.parse_args()
    results = {}
    for name in ['washer', 'screw']:
        results[name] = measure(args.private/name)
        print(name, results[name], flush=True)
    Path('robust.json').write_text(json.dumps(results, allow_nan=False, indent=2))
