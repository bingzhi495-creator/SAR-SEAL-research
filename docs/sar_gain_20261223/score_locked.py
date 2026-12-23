"""Score a closed set of HRSID JPG predictions on the previously used test set.

--pin and --seal are independently retained SHA256 digests. The output directory
must be new. Only summary.json is aggregate. Keep all COCO exports private.
Run under the CPU environment used by the historical scoring programs.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
COMMON = DOCS / 'rfdetr_prompt_20261222'
OLD = DOCS / 'sar_design_20261222'
REQUIRED = (Path(__file__).resolve(), COMMON / 'evaluate.py', COMMON / 'independent.py',
            OLD / 'refined.py')
PRIMARY, DIAGNOSTIC = 'main_quality', 'main_one'
CONFIG = {PRIMARY: ['main', .5, .72, .5, .15, 2., 2],
          DIAGNOSTIC: ['main', .5, 1., .6, .6, 1.5, 0]}
DRAWS = 1000
# Historical primary arm, verify_<key>.json and test_<key>.json byte digests.
HISTORY = {
    'own': (PRIMARY,
            'f332d398a783fff0954a26a42fcb018896ca0942ba392f558850ec95c1cc34cd',
            '1babe90d5e5b9e9fde6de515d13706fb84aa0161a2f6849bb2dfb44922a326ef'),
    'extended': ('main_certainty',
                 '7631ab7de43e5ef9f9d265d21a1f27548ff3aad984aae1edbcdd3beb11957e10',
                 '307163dc72274e906a3ded4e73bb4ada21d54c98a5fd79740de5b2713bdbea58'),
}
REFERENCE = {'single': 'own', 'own': 'own', 'extended': 'extended'}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def unique(pairs):
    data = dict(pairs)
    check(len(data) == len(pairs), 'Duplicate JSON field')
    return data


def read(path, pin):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == pin, 'Digest mismatch for ' + path.name)
    return json.loads(raw, object_pairs_hook=unique)


def locks(a):
    plan = read(a.plan, a.pin)
    seal = read(a.sealed, a.seal)
    check(seal['pin'] == a.pin, 'Seal belongs to another plan')
    for src in REQUIRED:
        key = src.relative_to(DOCS).as_posix()
        check(key in plan['sources'], 'Missing source pin for ' + key)
    for key, pin in plan['sources'].items():
        path = (DOCS / key).resolve()
        check(path.relative_to(DOCS).as_posix() == key and digest(path) == pin,
              'Changed plan source ' + key)
    systems = {}
    check(isinstance(plan['systems'], list) and plan['systems'], 'Empty plan')
    for system in plan['systems']:
        name, category = system['name'], system['category']
        check(re.fullmatch(r'[A-Za-z0-9_-]+', name) and category in REFERENCE
              and name.lower() not in {k.lower() for k in systems}, 'Invalid or repeated system')
        systems[name] = category
    check(set(systems) == set(seal['systems']), 'Sealed systems differ from plan')
    return systems, seal['systems']


def qualify(a, ev, independent):
    """Validate all planned JSONL records using a pinned historical ID set before GT."""
    systems, pins = locks(a)
    split = independent.SPECS['test']
    gt, roster, ni, ng = split
    check((ni, ng, 136, roster) == ev.SPLITS['test'] and gt == ev.JPG_TEST,
          'Historical test definition changed')
    jobs, history = {}, {}
    for key in sorted({REFERENCE[c] for c in systems.values()}):
        arm, verify_pin, test_pin = HISTORY[key]
        verify = read(OLD / 'results' / ('verify_' + key + '.json'), verify_pin)
        test = read(OLD / 'results' / ('test_' + key + '.json'), test_pin)
        row = test['results'][arm]
        check(verify['name'] == arm and verify['sha256'] == row['sha256']
              and verify['exact_detections_and_order'] and test['draws'] == DRAWS
              and test['seed'] == ev.SEED and test['scoring_sha256'] == digest(Path(ev.__file__))
              and verify['scoring_sha256'] == digest(Path(independent.__file__)),
              'Incompatible historical reference')
        history[key] = (verify, test)
        jobs['history.' + key] = (a.work / ('official_' + key), arm, row['sha256'],
                                  verify['receipt_sha256'])
    for name in systems:
        folder = a.pred_root / name / 'pred'
        receipt_sha = digest(folder / 'receipt.json')
        check(set(pins[name]) == set(CONFIG), 'Wrong set of sealed readouts')
        for arm in CONFIG:
            jobs[name + '.' + arm] = (folder, arm, pins[name][arm], receipt_sha)
    first, arm, pin, _ = next(iter(jobs.values()))
    roster_file = first / (arm + '.jsonl')
    check(digest(roster_file) == pin, 'Historical ID roster changed')
    with roster_file.open('rb') as f:
        ids = {json.loads(line, object_pairs_hook=unique)['image_id'] for line in f}
    check(len(ids) == ni, 'Incorrect historical ID count')
    for label, (folder, arm, pin, receipt_sha) in jobs.items():
        receipt = read(folder / 'receipt.json', receipt_sha)
        m, result = receipt['meta'], receipt['results'][arm]
        check((m['split'], m['roster'], m['images']) == ('test', roster, ni)
              and m['oracle'] is False and result['sha256'] == pin
              and receipt['source'] == digest(OLD / 'refined.py'), 'Invalid receipt for ' + label)
        if not label.startswith('history.'):
            check(set(receipt['results']) == set(CONFIG) and result['config'] == CONFIG[arm],
                  'Changed readout for ' + label)
        path = folder / (arm + '.jsonl')
        independent.read_arm(path, pin, ids)
        _, _, unsorted = ev.read_detections(path, dict.fromkeys(ids), pin)
        check(unsorted == 0, 'Unsorted detections in ' + label)
    return systems, pins, jobs, history, ids


def run(a):
    check(not a.out.exists(), 'Supply a new output directory')
    locks(a)
    sys.path.insert(0, str(COMMON))
    import evaluate as ev
    import independent
    import numpy as np
    check(all(Path(mod.__file__).resolve() == COMMON / (mod.__name__ + '.py')
              for mod in (ev, independent)), 'Unexpected evaluator module')
    systems, pins, jobs, history, ids = qualify(a, ev, independent)

    def unchanged():
        check(locks(a) == (systems, pins), 'Plan or seal changed')
        for folder, arm, pin, receipt_sha in jobs.values():
            check(digest(folder / (arm + '.jsonl')) == pin
                  and digest(folder / 'receipt.json') == receipt_sha, 'Changed prediction files')

    unchanged()
    print('QUALIFIED', len(systems), 'systems', len(jobs), 'readouts', flush=True)
    a.out.mkdir(parents=True)
    private = a.out / 'private'
    private.mkdir()
    gt = a.root / 'annotations' / 'test2017.json'
    db, groups = ev.ground_truth(gt, 'test')
    n = len(set(groups.values()))
    check(ids == groups.keys() and n == 136, 'Wrong ground truth image groups')
    rng = np.random.default_rng(ev.SEED)
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=DRAWS)])
    weight_pin = sha256(weights.astype('<i4').tobytes()).hexdigest()
    den = weights @ np.bincount([groups[t['image_id']] for t in db['annotations']], minlength=n)
    check(den[0] == 5922 and den.min() > 0 and
          all(test['weights_sha256'] == weight_pin for _, test in history.values()),
          'Historical bootstrap differs')
    ev.initialize(db, groups, weights, den)
    checked, samples = {}, {}
    for label, (folder, arm, pin, receipt_sha) in jobs.items():
        _, row, draws = ev.score((label, folder / (arm + '.jsonl'), pin))
        out = private / (label + '.json')
        export = private / (label + '.coco.json')
        independent.run(argparse.Namespace(gt=gt, split='test', name=arm, directory=folder,
                                           out=out, export=export))
        proof = read(out, digest(out))
        check(proof['exact_detections_and_order'] and proof['sha256'] == row['sha256'] == pin
              and proof['receipt_sha256'] == receipt_sha and proof['coco_sha256'] == digest(export)
              and proof['detections'] == row['detections'] and proof['empty_images'] == row['empty_images']
              and set(proof['metrics']) == {'AP', 'AP50', 'AP75', 'AP90', 'AP95'}
              and all(abs(row['metrics'][m] - v) < 1e-9 for m, v in proof['metrics'].items()),
              'COCO readback mismatch for ' + label)
        if label.startswith('history.'):
            verify, test = history[label.split('.')[1]]
            expected = test['results'][arm]
            check(proof['coco_sha256'] == verify['coco_sha256']
                  and all(abs(row['metrics'][m] - v) < 1e-9 for m, v in expected['metrics'].items())
                  and all(abs(proof['metrics'][m] - v) < 1e-9 for m, v in verify['metrics'].items()),
                  'Historical result did not reproduce')
        checked[label] = dict(row, arm=arm, independent=proof)
        samples[label] = draws

    def pair(candidate, reference):
        d = samples[candidate] - samples[reference]
        lo, hi = np.quantile(d[1:], [.025, .975], axis=0)
        values = {m: dict(delta=float(d[0, j]), lo=float(lo[j]), hi=float(hi[j]))
                  for j, m in enumerate(ev.PAIRED)}
        print('PAIRED', candidate, reference, values['AP'], flush=True)
        return dict(candidate=candidate, reference=reference, paired=values)

    comparisons = {}
    for name, category in systems.items():
        main = name + '.' + PRIMARY
        comparisons[name] = dict(category=category,
                                 vs_historical=pair(main, 'history.' + REFERENCE[category]),
                                 vs_main_one=pair(main, name + '.' + DIAGNOSTIC))
    unchanged()
    check(digest(gt) == ev.JPG_TEST, 'Ground truth changed')
    summary = dict(pin=a.pin, seal=a.seal, split='test', historical_test_reused=True,
                   images=len(groups), annotations=len(db['annotations']), groups=n,
                   metric='COCO segm', units='percent', max_dets=[1, 10, 100],
                   gt_sha256=ev.JPG_TEST, sorted_names_sha256=ev.SPLITS['test'][3],
                   driver_sha256=digest(Path(__file__)), scoring_sha256=digest(Path(ev.__file__)),
                   primary=PRIMARY, diagnostic=DIAGNOSTIC, draws=DRAWS, seed=ev.SEED,
                   weights_sha256=weight_pin, checked=checked, paired=comparisons,
                   scope='Paired 95% percentile intervals by filename prefix for fixed predictions. '
                         'No training or selection adjustment. Main versus main_one changes ranking '
                         'and alternatives. The historical extended system used main_certainty.')
    with (a.out / 'summary.json').open('x', encoding='utf8', newline='\n') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write('\n')
    print('VERIFIED', digest(a.out / 'summary.json'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('plan', 'sealed', 'pred-root', 'work', 'root', 'out'):
        parser.add_argument('--' + field, type=Path, required=True)
    for field in ('pin', 'seal'):
        parser.add_argument('--' + field, required=True)
    run(parser.parse_args())
