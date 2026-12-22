"""DEV-only FIT-trained score / mask intervention on the original sd_focus roster."""
import sys
import argparse
from pathlib import Path
from contextlib import ExitStack
from itertools import zip_longest
from hashlib import sha256
import numpy as np
import json

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from combine import read, clusters, SETS, STOCK, encode
from register import align

RANK={'weak':(1,1),'rank':(1,2),'strong':(1,4),'sharp':(1,8),'shape':(0,2),'perm':(2,2)}
ARMS=['base',*RANK,'pick','weight','both']


def h(path):
    return sha256(path.read_bytes()).hexdigest()


def quality(data,root,seed,view,rng):
    p=root/(seed+'_'+view+'.json')
    entry=data['seeds'][seed]['views'][view]
    assert entry['sha256']==h(p)
    rows=read(p)
    perm=rng.permutation([row[3] for row in rows])
    q={(i,r):(a,b,c) for (i,r,a,b),c in zip(rows,perm)}
    assert len(rows)==len(q)==entry['windows']
    return q


def write_image(sources,q,views,reference,output,diag):
    iid=reference['image_id']
    blocks=[]
    for view,b,s in zip(views,sources,q):
        assert iid==b['image_id']
        block=[]
        for j,d in enumerate(b['coco']):
            z=s.pop((iid,j),None)
            if z is not None:
                assert d['score']>=.02
            block.append(dict(d,view=view,q=z))
        blocks.append(block)
    groups=clusters(blocks)[:100]
    assert len(groups)==len(reference['coco'])
    result={k:[] for k in ARMS}
    data=[]
    for (p,_,members),det in zip(groups,reference['coco']):
        assert det['score']==p
        qbar=[.8]*3
        choice=weighted=det['segmentation']
        if any(d['q'] is not None for d in members):
            scores=np.array([d['score'] for d in members])
            qmat=np.array([d['q'] if d['q'] is not None else [.8]*3 for d in members]).clip(.55,.95)
            qbar=np.average(qmat,axis=0,weights=scores**1.5)
            # Only change weights inside the fixed original clusters. align() raises
            # each score to 1.5, so this multiplies its weight by exp(15*delta).
            quality_weights=np.exp(10*(qmat[:,1]-qmat[:,1].max()))
            updated=[dict(d,score=d['score']*m) for m,d in zip(quality_weights,members)]
            if updated[0]['score']>=.01:
                weighted=align(updated,['focus'])['focus']
            choice=members[int(np.argmax(scores*quality_weights))]['segmentation']
        data.append([p,*qbar])
        result['base'].append(det)
        for key,(j,power) in RANK.items():
            result[key].append(dict(det,score=float(p*(qbar[j]/.95)**power)))
        result['weight'].append(dict(det,segmentation=weighted))
        result['both'].append(dict(result['rank'][-1],segmentation=weighted))
        result['pick'].append(dict(det,segmentation=choice))
    for key,items in result.items():
        ranked=sorted(items,key=lambda d:-d['score'])
        row=dict(image_id=iid,native_ranks=reference['native_ranks'],coco=ranked)
        if key=='base':assert row==reference
        output[key].write(encode(row))
    diag.write(encode([iid,data]))


def main(a):
    plan=read(HERE/'results/plan.json')
    assert h(HERE/'results/plan.json')==a.pin
    selector=plan['fusion']
    assert selector['candidate']=='sd_focus'
    ref=a.dest/'sd'/'focus'/STOCK
    assert h(ref)==selector['reference']
    fit=read(a.fit/'summary.json')
    paths=[]
    q=[]
    views=[]
    rng=np.random.default_rng(5251)
    inputs={}
    for v in SETS[selector['views']]:
        for seed in ('5202','5203'):
            p=a.dest/seed/'views'/v/'dev'/selector['arm']/STOCK
            d=h(p)
            assert d==plan['dev'][seed][v][selector['arm']]
            inputs[seed+'_'+v]=d
            paths.append(p)
            views.append(v)
            q.append(quality(fit,a.fit,seed,v,rng))
    a.out.mkdir()
    seen=set()
    total=0
    with ExitStack() as stack:
        files=[stack.enter_context(p.open('rb')) for p in paths+[ref]]
        diag=stack.enter_context((a.out/'diagnostics_PRIVATE.jsonl').open('xb'))
        output={}
        for key in ARMS:
            (a.out/key).mkdir()
            output[key]=stack.enter_context((a.out/key/STOCK).open('xb'))
        for lines in zip_longest(*files):
            assert all(lines)
            *rows,baseline=map(json.loads,lines)
            assert baseline['image_id'] not in seen
            seen.add(baseline['image_id'])
            write_image(rows,q,views,baseline,output,diag)
            total+=len(baseline['coco'])
            if len(seen)%100==0:print('done',len(seen),flush=True)
    assert not any(q) and len(seen)==705
    arms={key:dict(sha256=h(a.out/key/STOCK),detections=total,passes=8) for key in ARMS}
    assert arms['base']['sha256']==selector['reference']
    meta=dict(arms=arms,inputs=inputs,split='dev',images=705,source=selector['arm'],
              scheme=selector['views'],fit_sha256=h(a.fit/'summary.json'),plan=a.pin)
    (a.out/'export.json').write_bytes(encode(meta))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('dest','fit','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--pin',required=True)
    main(p.parse_args())
