"""Complete the independent COCO readback of all primary validation results.

Run after verify_morning.py and verify_pairs.py with the closed run and the
two aggregate JSON files. Keep private/ local. No new predictions are made.
"""
import argparse
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from night_check import check, digest, evidence, independent, read, PRIMARY


def main(night, root, supplement, pairs, out):
    last = read(night / 'last_check.json')
    source = night / last['directory'] / 'checks.json'
    extra, matched, final = read(supplement), read(pairs), read(source)
    gt = root / 'annotations/train2017.json'
    check(read(night / 'status.json')['status'] == 'complete' and last['stage'] == 'final'
          and last['board'] == final['board_sha256'] == digest(night / 'board.json')
          and digest(source) == last['sha256'] == extra['final_checks_sha256']
          == matched['final_checks_sha256'] and digest(supplement) == matched['supplement_sha256']
          and digest(gt) == final['gt_sha256']
          and digest(Path(independent.__file__)) == final['independent_sha256'], 'Evidence changed')
    runs = evidence(night, read(night / 'board.json'))
    out.mkdir(parents=True, exist_ok=False)
    reports, counts = {}, {}
    prior = [('final_checks', final), ('supplement', extra), ('paired_checks', matched)]
    for name, row in runs.items():
        label = name + '/' + PRIMARY
        old = row['arms'][PRIMARY]
        existing = [(tag,d['checked'][label]) for tag,d in prior if label in d['checked']]
        if existing:
            origin, entry = existing[0]
            check(all(entry == item for tag,item in existing), 'Inconsistent prior checks')
            other = dict(entry)
            other.update(entry['independent'])
        else:
            origin = 'remaining'
            dest = out / 'private' / name
            file = dest / 'readback.json'
            independent.run(argparse.Namespace(gt=gt, directory=row['pred'], name=PRIMARY,
                                              split='val', out=file, export=dest / 'main.coco.json'))
            other = read(file)
        check(other['sha256'] == old['sha256'] and other['receipt_sha256'] == row['receipt_sha256']
              and other['exact_detections_and_order'] and other['detections'] == old['detections']
              and other['empty_images'] == old['empty_images'], 'COCO order mismatch ' + name)
        keys = ('AP','AP50','AP75','AP90','AP95')
        delta = max(abs(old['metrics'][k]-other['metrics'][k]) for k in keys)
        check(delta < 1e-9, 'COCO scores mismatch ' + name)
        reports[name] = dict(readback=origin, exact_detections_and_order=True,
                             max_abs_difference=delta, coco_sha256=other['coco_sha256'],
                             metrics={k:other['metrics'][k] for k in keys})
        counts[origin] = counts.get(origin, 0) + 1
    check(len(reports) == last['runs'] and digest(night / 'board.json') == last['board'],
          'Incomplete validation coverage')
    summary = dict(split='val', primary=PRIMARY, final_checks_sha256=last['sha256'],
                   supplement_sha256=digest(supplement), paired_checks_sha256=digest(pairs),
                   total=len(reports), counts=counts, checked=reports)
    with (out / 'coverage.json').open('x', encoding='utf8') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write('\n')
    print('Primary readback coverage', len(reports), counts)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('night','root','supplement','pairs','out'):
        p.add_argument('--'+key, required=True, type=Path)
    args = p.parse_args()
    main(args.night, args.root, args.supplement, args.pairs, args.out)
