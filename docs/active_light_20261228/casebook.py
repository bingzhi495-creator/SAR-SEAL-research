"""Build a private offline reviewer from local CSEM-MISD files. Never commit its output."""
from pathlib import Path
import json
import argparse
import base64
import numpy as np
import cv2

SEEDS = [17, 29, 43]
LIGHTS = [501, 504, 507, 510]


def encode(arr):
    ok, buf = cv2.imencode('.png', arr, [cv2.IMWRITE_PNG_COMPRESSION, 4])
    assert ok and np.array_equal(arr, cv2.imdecode(buf, cv2.IMREAD_UNCHANGED))
    return 'data:image/png;base64,' + base64.b64encode(buf).decode('ascii')


def read_cases(folder):
    z = dict(np.load(folder/'Test.npz'))
    data = [json.loads((folder/str(s)/'item_scores.json').read_text()) for s in SEEDS]
    maps = [np.load(folder/str(s)/'test_predictions.npy', mmap_mode='r') for s in SEEDS]
    cases = []
    for i, (frames, y) in enumerate(zip(z['x'], z['y'])):
        case = dict(n=i+1, product=folder.name, images=[encode(u) for u in frames],
                    positive=bool(y.any()), area=int(y.sum()), trials=[])
        for q, run in enumerate(data):
            actions = run['actions']
            trial = dict(t=run['threshold'], limit=run['alarm_area'], views=[])
            for method in ('fixed', 'local'):
                trial[method] = int(np.argmax(actions[method]['p'][i])) - 3
                assert trial[method] in (1, 2, 3)
            for j, act in enumerate([0, 4, 5, 6]):
                a = actions['first' if not j else 'pair'+str(act)]
                p = maps[q][i, act] >= trial['t']
                # Class separation map on a dark canvas. Source frame is shown independently.
                vis = np.full((*p.shape, 3), [38, 30, 20], np.uint8)
                vis[y & p] = [177, 218, 44]
                vis[y & ~p] = [70, 133, 255]
                vis[~y & p] = [255, 128, 167]
                score = float(2*(p & y).sum()/max(1, y.sum()+p.sum()))
                alarm = bool(p.sum() >= trial['limit'])
                assert np.isclose(score, a['dice'][i]) and alarm == a['alarm'][i]
                trial['views'].append(dict(score=score, predicted=int(p.sum()), alarm=alarm, img=encode(vis)))
            for m in ['local', 'fixed']:
                u = trial['views'][trial[m]]
                assert np.isclose(u['score'], actions[m]['dice'][i]) and u['alarm'] == actions[m]['alarm'][i]
            case['trials'].append(trial)
        cases.append(case)
    return cases


def main():
    p = argparse.ArgumentParser()
    p.add_argument('private', type=Path, help='Parent of washer/ and screw/ with evaluation caches')
    p.add_argument('out', type=Path, help='New private folder, outside the public repository')
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    cases = read_cases(args.private/'washer') + read_cases(args.private/'screw')
    html = Path(__file__).with_name('casebook.html').read_text(encoding='utf8')
    (args.out/'index.html').write_text(html, encoding='utf8')
    with (args.out/'cases.js').open('w', encoding='utf8') as f:
        f.write('const cases=')
        json.dump(cases, f, separators=(',', ':'), allow_nan=False)
        f.write(';')
    print('Verified', len(cases), 'test objects /', len(cases)*len(SEEDS)*4, 'maps. Keep this folder private.')


if __name__ == '__main__':
    main()
