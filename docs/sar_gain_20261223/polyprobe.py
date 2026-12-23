"""Validation-only contour probe. Hold all scores, NMS and alternate masks fixed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from pycocotools import mask

HERE = Path(__file__).resolve().parent
METRIC = HERE.parent / 'rfdetr_prompt_20261222'
sys.path.insert(0, str(HERE.parent / 'sar_design_20261222'))
import refined as base
from crops import digest, read, save, roster, NAMES

# (contour method, thresholds in hundredths, fraction of the area field)
ARMS = dict(main_quality=('original', [42, 42, 50], .55),
            trace=('full', [42, 42, 50], .55),
            simplify=('dp', [42, 42, 50], .55),
            pool=('simple', [27, 34, 40, 45, 50, 56, 63], .55),
            contour=('simple', [27, 34, 40, 45, 50, 56, 63], .30),
            area=('simple', [27, 34, 40, 45, 50, 56, 63], .78),
            centered=('simple', [32, 38, 44, 50, 56, 62, 68], .55),
            spread=('simple', [16, 26, 36, 46, 56, 66, 76], .55))


def training_stats(root, work):
    train = roster(root, work, 'train')
    polys = [row['segmentation'] for row in read(root / 'annotations/train2017.json')['annotations']
             if row['image_id'] in train]
    assert len(train) == 3090 and len(polys) == 9135 and all(len(v) == 1 for v in polys)
    vv = [np.array(v[0]).reshape(-1, 2) for v in polys]
    n = np.array(list(map(len, vv)))
    integral = [v for v in vv if np.all(v == np.rint(v))]
    return dict(images=len(train), annotations=len(vv), integer_polygons=len(integral),
                eight_vertices_or_fewer=int((n <= 8).sum()),
                integer_polygons_linf_step_at_most_one=sum(
                    int(abs(v - np.roll(v, 1, axis=0)).max() <= 1) for v in integral),
                vertices_q25_q50_q75=np.percentile(n,[25,50,75]).tolist())


def decode(z, mode):
    if mode == 'simple':
        return base.d.contour(z)
    contours = cv2.findContours(z.astype('u1'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if mode == 'dp':
        contours = [cv2.approxPolyDP(v, .70, True) for v in contours]
    else:
        assert mode == 'full'
    polys = [v.reshape(-1).astype(float).tolist() for v in contours if len(v) >= 3]
    if not polys:
        return z.astype('f')
    return mask.decode(mask.merge(mask.frPyObjects(polys, *z.shape))).astype('f')


def alternatives(i, box, primary, extras):
    out = {k:primary for k in ARMS}
    if not 4 <= max(box[2]-box[0], box[3]-box[1]) <= 108:
        return out
    x, y, w = base.geo[i]
    ax, ay = max(0,int(x)-2), max(0,int(y)-2)
    right, bottom = min(800,int(x+w)+3), min(800,int(y+w)+3)
    size = (right-ax, bottom-ay)
    p, v = base.fields[i].astype('f')
    a = base.d.paint(base.geo[i], p, -.5, -.5, (ax,ay), size)
    raw = base.d.paint(base.geo[i], v, 0, 0, (ax,ay), size)
    u, t = base.orig[i]
    x0,y0,x1,y1 = max(u,ax),max(t,ay),min(u+128,right),min(t+128,bottom)
    ar, vr = a.copy(), raw.copy()
    if x1 > x0 and y1 > y0:
        ar[y0-ay:y1-ay,x0-ax:x1-ax], vr[y0-ay:y1-ay,x0-ax:x1-ax] = (
            base.native[i,:,y0-t:y1-t,x0-u:x1-u])
    area = .35*a + .65*ar
    raw = .30*raw + .70*vr
    cache = {}

    def vote(method, threshold):
        key = method, threshold
        if key not in cache:
            cache[key] = decode(raw > threshold/100., method)
        return cache[key]

    def blend(method, thresholds, frac):
        if thresholds == [42,42,50]:
            contour = (1./3.)*vote(method,50) + (2./3.)*vote(method,42)
        else:
            contour = np.mean([vote(method,t) for t in thresholds],axis=0)
        return frac*area + (1-frac)*contour > .50

    original = blend('simple',[42,42,50],.55)
    assert base.d.encode(original,ax,ay)['counts'] == primary['counts']
    skip = {r['counts'] for r,_ in extras}
    for k, (method,thresholds,frac) in ARMS.items():
        if method == 'original':
            continue
        z = blend(method, thresholds, frac)
        if np.array_equal(z, original) or not z.any():
            continue
        variant = base.d.encode(z, ax, ay)
        # Keep the frozen alternatives and avoid making an exact copy of one.
        if variant['counts'] not in skip:
            out[k] = variant
    return out


def one(task):
    iid, start, boxes = task
    rows = []
    for i,b in enumerate(boxes,start):
        result = base.build(i,b)
        if 'main_quality' in result:
            rows.append((*result['main_quality'], i,b))
    rows.sort(key=lambda r:-r[0])
    kept,first,other = [],[],[]
    counts = dict.fromkeys(ARMS,0)
    for score,lead,extra,i,b in rows:
        if kept and mask.iou([lead],kept,[0]*len(kept)).max() > .60:
            continue
        kept.append(lead)
        seen, unique = {lead['counts']}, []
        for r,rate in extra:
            if r and r['counts'] not in seen:
                unique.append((r,rate))
                seen.add(r['counts'])
                other.append((score*rate,dict.fromkeys(ARMS,r)))
        first.append((score,alternatives(i,b,lead,unique),))
        if len(kept) == 100:
            break
    rows = sorted(first + other, key=lambda r:-r[0])[:100]
    result = {}
    for k in ARMS:
        counts[k] = sum(m[k]['counts'] != m['main_quality']['counts'] for _,m in rows)
        result[k] = dict(image_id=iid,coco=[dict(image_id=iid,category_id=1,
                                                score=s,segmentation=m[k]) for s,m in rows])
    return result,counts


def run(a):
    if not __debug__:
        raise RuntimeError('Need assertions')
    train = training_stats(a.root,a.work)
    print('TRAIN',train,flush=True)
    folder = a.folder
    data = read(folder/'boxes.json')
    meta = data['meta']
    assert meta['split']=='val' and not meta['oracle'] and meta['roster']==NAMES['val']
    rec, nat = folder/'main/fields.json',folder/'main_native/native.json'
    info, r = read(rec),read(nat)
    assert info['proposals']==digest(folder/'boxes.json') and info['meta']==meta
    assert r['fields']==digest(rec) and r['sha256']==digest(nat.parent/'x.npy')
    assert r['origin']==digest(nat.parent/'origin.npy')
    assert all(digest(rec.parent/n)==h for n,h in info['cache'].items())
    tasks,idx = [],0
    for iid,boxes in data['data'].items():
        tasks.append((int(iid),idx,boxes))
        idx += len(boxes)
    assert idx==meta['boxes'] and len(tasks)==meta['images']==552
    a.out.mkdir()
    pred = a.out/'pred'
    pred.mkdir()
    changed = dict.fromkeys(ARMS,0)
    with ExitStack() as stack:
        handles = {k:stack.enter_context((pred/(k+'.jsonl')).open('x',encoding='utf8')) for k in ARMS}
        pool = stack.enter_context(ProcessPoolExecutor(3,initializer=base.init,
                                                      initargs=(folder,'main',['main_quality'])))
        for row,counts in pool.map(one,tasks,chunksize=3):
            for k,h in handles.items():
                changed[k] += counts[k]
                h.write(json.dumps(row[k],allow_nan=False,separators=(',',':'))+'\n')
    print('CHANGED',changed,flush=True)
    ids = {k:digest(pred/(k+'.jsonl')) for k in ARMS}
    assert ids['main_quality']==digest(folder/'pred/main_quality.jsonl')
    assert ids['main_quality']==read(folder/'scores.json')['results']['main_quality']['sha256']
    receipt = dict(meta=meta,proposal=info['proposals'],native=digest(nat),
                   source=digest(Path(__file__)),refined=digest(Path(base.__file__)),
                   decide=digest(Path(base.d.__file__)),
                   results={k:dict(config=ARMS[k],sha256=ids[k]) for k in ARMS})
    save(pred/'receipt.json',receipt)
    subprocess.run([sys.executable,'-I','-B','-X','utf8','-u',str(METRIC/'evaluate.py'),
                    '--directory',str(pred),'--gt',str(a.root/'annotations/train2017.json'),
                    '--split','val','--base','main_quality','--workers','3','--draws','1000',
                    '--out',str(a.out/'scores.json')],check=True)
    summary = read(a.out/'scores.json')
    assert summary['split']=='val' and summary['annotations']==1912 and summary['images']==552
    baseline = summary['results']['main_quality']
    assert baseline == dict(read(folder/'scores.json')['results']['main_quality'],vs_base=baseline['vs_base'])
    for k, r in summary['results'].items():
        assert r['sha256']==ids[k] and r['detections']==baseline['detections']
        assert r['unsorted_images']==0
        r.update(changed_masks=changed[k],contour_config=ARMS[k])
    summary.update(training_polygons=train, baseline_byte_identical=True, proposal_count=idx,
                   protocol='Fixed original post-NMS order, scores and alternatives. Only primary '
                            'masks of boxes with longest edge in [4,108] can change. Revert empty '
                            'masks and exact copies of their retained alternatives.',
                   source_sha256=receipt['source'], refined_sha256=receipt['refined'],
                   decide_sha256=receipt['decide'], proposals_sha256=receipt['proposal'])
    with a.summary.open('x',encoding='utf8',newline='\n') as f:
        json.dump(summary,f,allow_nan=False,indent=2)
        f.write('\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('root','work','folder','out','summary'):
        cli.add_argument('--'+k,type=Path,required=True)
    run(cli.parse_args())
