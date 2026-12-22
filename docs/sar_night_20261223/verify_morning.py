"""Summarize the completed HRSID night run and audit single vs ensemble on val.

Reads a closed run, never launches training or inference. Use a NEW private
output directory. Keep private/ local. Only the two aggregate files are public.
"""
import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from night_check import Checker, digest, evidence, read, check, PRIMARY


def training(night, rows, audit):
    records = {}
    phase = HERE.parent / 'sar_design_20261222' / 'phase.py'
    for name in rows:
        if not (name == 'long' or re.fullmatch(r'[dmb]_[a-z]+_[0-9]+', name)):
            continue
        tag = 'long_base' if name == 'long' else name
        role = tag[0]
        folder = night / tag
        rec = read(folder / ('done.json' if role in 'ml' else 'train.json'))
        if role == 'l':
            source = phase
            seed = 8111
        else:
            _, variant, seed = tag.split('_')
            check(variant == rec['variant'], 'Unexpected variant')
            source = HERE / dict(b='boundary.py', m='ship_head.py',
                                 d='semantic.py' if variant in ('high', 'local')
                                 else 'det_experiment.py')[role]
        budget = dict(b=(4000, 24), d=(10500, 8), m=(9600, 20), l=(9600, 20))
        check(rec['source'] == digest(source) and rec['seed'] == int(seed)
              and (rec['steps'], rec['batch']) == budget[role], 'Training mismatch ' + name)
        check(digest(folder / 'ema.pt') == rec.get('sha256', rec.get('weights')),
              'Weight mismatch ' + name)
        if role in 'lm':
            check(rec['size'] == 160, 'Mask crop changed')
        if role == 'm':
            check(rec['phase'] == digest(phase), 'Grid source changed')
        if role == 'b':
            check(rec['examples'] == 8901, 'Boundary set changed')
        info = {k:rec[k] for k in ('steps', 'batch', 'seed')}
        info['parameters'] = rec.get('parameters', rec.get('params'))
        if role != 'b':
            info['initialization_sha256'] = rec['init']
        if role == 'd':
            bbox = read(folder / 'bbox.json')
            check(bbox['gt_sha256'] == audit['gt_sha256'] and bbox['split'] == 'val'
                  and bbox['sorted_names_sha256'] == audit['sorted_names_sha256']
                  and bbox['boxes_sha256'] == digest(folder / 'multi.json')
                  and rec['side'] == 384 and rec['images'] == 3090, 'Box mismatch')
            info['bbox_AP'] = bbox['metrics']['AP']
        records[tag] = info
    check(len({r['initialization_sha256'] for r in records.values()
               if 'initialization_sha256' in r}) == 1, 'Unexpected initialization')
    return records


def effects(rows, records):
    pairs = {}
    for left, right in [('b_edge','b_base'), ('d_detail','d_base'),
                        ('m_axis','m_iso'), ('d_high','d_local')]:
        matched = {}
        for arm in sorted(k for k in rows if k.startswith(left + '_')):
            seed = arm.split('_')[-1]
            control = right + '_' + seed
            if control not in rows:
                continue
            a, b = rows[arm], rows[control]
            varying = dict(b='polish', m='heads', d='detectors')[arm[0]]
            check(all(a[k] == b[k] for k in ('detectors','heads','polish','cut','weights')
                      if k != varying), 'Other branches changed')
            delta = {k:a['metrics'][k] - b['metrics'][k] for k in ('AP','AP50','AP75','AP90')}
            delta['main_one'] = a['readouts']['main_one'] - b['readouts']['main_one']
            if arm.startswith('d_'):
                delta['bbox_AP'] = records[arm]['bbox_AP'] - records[control]['bbox_AP']
            matched[seed] = delta
        if matched:
            means = {k:statistics.mean(x[k] for x in matched.values())
                     for k in next(iter(matched.values()))}
            pairs[left + ' minus ' + right] = dict(by_seed=matched, mean=means)
    return pairs


def run(n, root, out):
    status, last, board = (read(n / f) for f in ('status.json','last_check.json','board.json'))
    check(status['status'] == 'complete' and last['stage'] == 'final'
          and status['check'] == last['directory'], 'Not final')
    source = n / last['directory'] / 'checks.json'
    doc = read(source)
    report = (n / 'REPORT.md').read_text(encoding='utf8')
    check(digest(source) == last['sha256'] and last['sha256'] in report
          and last['board'] == digest(n / 'board.json') == doc['board_sha256']
          and digest(HERE / 'night_check.py') == doc['check_sha256'], 'Audit mismatch')
    events = [json.loads(line) for line in (n / 'events.jsonl').read_bytes().splitlines()]
    check(events[-1] == status and len(board['errors']) == status['issues']
          and all(x['state'] == 'skipped' and x['reason'] == 'Skip: Disk reserve reached'
                  for x in board['errors']), 'Check final events')
    launches = [e['log'] for e in events if e['status'] == 'running']
    exits = [e['log'] for e in events if e['status'] == 'done' and e['exit_code'] == 0]
    check(exits == launches and not any(e['status'] in ('failed','error','unverified')
                                       for e in events), 'Check process results')
    rows = {r['name']:r for r in board['runs']}
    scores = {row['name']:row['AP'] for item in doc['families'].values() for row in item['ranking']}
    check(len(rows) == status['validated'] == last['runs'] == len(scores)
          and scores == {e['step']:e['mask_AP'] for e in events if e['status'] == 'validated'},
          'Unexpected population')
    runs = evidence(n, board)
    table = {}
    for line in report.splitlines():
        if line.startswith('| '):
            cells = [cell.strip() for cell in line.strip('|').split('|')]
            if cells[0] in rows:
                table[cells[0]] = cells
    for key, row in rows.items():
        check(row['metrics']['AP'] == scores[key] and row['scores_digest'] == runs[key]['scores_sha256']
              and row['readouts'] == {k:v['metrics']['AP'] for k,v in runs[key]['arms'].items()},
              'Readout mismatch ' + key)
        values = [row['metrics'][k] for k in ('AP','AP50','AP75','AP90')] + [row['readouts']['main_one']]
        expected = [key, ' + '.join(row['detectors']), ' + '.join(row['heads']), row['polish']]
        check(table[key] == expected + [format(v,'.3f') for v in values], 'Table mismatch ' + key)
    records = training(n, rows, doc)
    own = doc['families']['own']
    single = next(t['name'] for t in own['ranking'] if
                  len(rows[t['name']]['detectors']) == len(rows[t['name']]['heads']) == 1)
    out.mkdir(parents=True, exist_ok=False)
    checker = Checker(root / 'annotations/train2017.json', out / 'private', runs)
    check(checker.weight_sha == doc['weights_sha256'], 'Bootstrap changed')
    ref, solo, best = [checker.verify(k, PRIMARY) for k in (own['reference'], single, own['selected'])]
    check(checker.contrast(best, ref) == own['vs_reference'], 'Bootstrap reproduction failed')
    summary = dict(split='val', images=552, annotations=1912, primary=PRIMARY,
                   final_checks_sha256=last['sha256'], queue_tasks=len(exits),
                   skipped=board['errors'], training=records, matched=effects(rows, records),
                   single=single, single_vs_reference=checker.contrast(solo, ref),
                   ensemble_vs_single=checker.contrast(best, solo), checked=checker.checked,
                   interpretation='Exploratory validation selection. Fixed predictions, 20 scene prefixes, '
                   '1000 paired draws. No adjustment for model selection or training variability.')
    with (out / 'supplement.json').open('x', encoding='utf8') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write('\n')
    with (out / 'validation.csv').open('x', encoding='utf8', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        keys = ['family','name','detectors','heads','polish','weights','cut','boxes']
        metrics = ['AP','AP50','AP75','AP90','AP95','APs','APm','APl','AR100']
        arms = sorted(rows[single]['readouts'])
        w.writerow(keys + metrics + arms)
        for row in sorted(rows.values(), key=lambda r:(r['family'] != 'own', -r['metrics']['AP'], r['name'])):
            fields = ['+'.join(map(str,row[k])) if isinstance(row[k],list) else row[k] for k in keys]
            w.writerow(fields + [row['metrics'][k] for k in metrics] + [row['readouts'][k] for k in arms])
    print(len(records), 'trained branches,', len(rows), 'verified configurations, single', single)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('night','root','out'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    run(args.night, args.root, args.out)
