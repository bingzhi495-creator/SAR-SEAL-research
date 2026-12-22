"""Second DEV-only pilot: size-conditioned boundary thresholds and robust pooling.
The inference path never loads labels, the optional diagnosis is a separate command.
"""
import argparse
from pathlib import Path
from contextlib import ExitStack
from itertools import zip_longest
import json
import sys
import numpy as np
from scipy.ndimage import shift, gaussian_filter
from hashlib import sha256
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from combine import clusters,read,encode,STOCK,SETS,codec,edt
from register import OFFSET

ARMS=['base','small','trim','expand','mid','smooth','adaptive','alltrim','median','robust','robust_small','extra']


def diagnostic(a):
    sys.path.insert(0,str(HERE.parent/'rfdetr_geofield_20261221'/'real'))
    import metrics as m
    g,_=m.ground_truth(a.root,'dev')
    truth={t['id']:codec.merge(codec.frPyObjects(t['segmentation'],800,800)) for t in g['annotations']}
    rec,h=m.predictions(a.dest/'sd/focus',{i['id']:[800,800] for i in g['images']})
    assert h==read(HERE/'results/plan.json')['fusion']['reference']
    _,hits=m.coco_score(g,rec)
    def center(rle):
        ar=codec.decode(rle)
        return np.array([ar.sum(0)@np.arange(800),ar.sum(1)@np.arange(800)])/ar.sum()
    rows=[]
    for key,i in hits.items():
        r=rec[key]['segmentation']
        rows.append([*(center(r)-center(truth[i])),float(codec.area(r))/codec.area(truth[i]),
                     float(codec.area(truth[i])),float(codec.area(r))])
    data=np.array(rows)
    stats={}
    for k,j in [('truth',3),('prediction',4)]:
        stats[k]={}
        for lo,hi in [(0,640001),(0,256),(256,1024),(1024,640001)]:
            sub=data[(data[:,j]>=lo)&(data[:,j]<hi)]
            stats[k][str((lo,hi))]=dict(matches=len(sub),
                quartiles=np.quantile(sub[:,:3],[.25,.5,.75],axis=0).tolist())
    with a.out.open('x',encoding='utf8') as stream:
        json.dump(dict(split='DEV705',prediction=h,matches50=len(hits),groups=stats,
            columns=['pred_minus_GT_x','pred_minus_GT_y','pred_area_over_GT']),stream,indent=2,allow_nan=False)


def variants(group,base):
    out=dict.fromkeys(ARMS,base)
    if group[0]['score']<.01:return out
    boxes=codec.toBbox([d['segmentation'] for d in group]).astype(int)
    x,y=np.maximum(0,boxes[:,:2].min(0)-3)
    xx,yy=np.minimum(800,(boxes[:,:2]+boxes[:,2:]).max(0)+3)
    if xx<=x or yy<=y:return out
    crop=np.s_[y:yy,x:xx]
    w=np.array([d['score'] for d in group])**1.5
    w/=w.sum()
    w*=np.array([2 if d['view']=='id' else 1 for d in group])
    w/=w.sum()
    fields=[]
    for d in group:
        z=codec.decode(d['segmentation'])[crop].copy()
        field=np.where(z,edt(z)-.5,.5-edt(1-z)).clip(-3,3)
        dx,dy=OFFSET[d['view']]
        if dx or dy:field=shift(field,(-dy,-dx),order=1,mode='nearest')
        fields.append(field)
    stack=np.stack(fields)
    field=np.einsum('ijk,i->jk',stack,w)
    old=codec.decode(base)[crop]
    if (field>0).any():assert np.array_equal(old,field>0)
    n=old.sum()
    small=float(np.clip((340.-n)/160.,0.,1.))
    mid=1.-small if n<1024 else 0.
    med=np.median(stack,axis=0)
    robust=med+np.einsum('ijk,i->jk',(stack-med).clip(-.65,.65),w)
    smooth=gaussian_filter(field,sigma=.75,mode='nearest')
    tests=dict(small=field-.12*small,trim=field-.24*small,expand=field+.12*small,
               mid=field+.08*mid,smooth=smooth,adaptive=smooth-.08*small+.06*mid,
               alltrim=field-.12,median=med,robust=robust,robust_small=robust-.12*small,
               extra=field-.12*small+.08*mid)
    canvas=np.zeros((800,800),order='F',dtype='u1')
    for name,f in tests.items():
        pix=f>0
        if not pix.any() or np.array_equal(old,pix):continue
        canvas[crop]=pix
        r=codec.encode(canvas)
        out[name]=dict(size=r['size'],counts=r['counts'].decode('ascii'))
    return out


def run(a):
    plan=read(HERE/'results/plan.json')
    assert sha256((HERE/'results/plan.json').read_bytes()).hexdigest()==a.pin
    sel=plan['fusion']
    ref=a.dest/'sd'/'focus'/STOCK
    assert sha256(ref.read_bytes()).hexdigest()==sel['reference']
    paths=[]
    views=[]
    inputs={}
    for v in SETS[sel['views']]:
        for s in ('5202','5203'):
            p=a.dest/s/'views'/v/'dev'/sel['arm']/STOCK
            h=sha256(p.read_bytes()).hexdigest()
            assert h==plan['dev'][s][v][sel['arm']]
            inputs[s+'_'+v]=h
            views.append(v)
            paths.append(p)
    a.out.mkdir()
    seen=set()
    changed=dict.fromkeys(ARMS,0)
    total=0
    with ExitStack() as stack:
        files=[stack.enter_context(p.open('rb')) for p in paths+[ref]]
        streams={}
        for k in ARMS:
            (a.out/k).mkdir()
            streams[k]=stack.enter_context((a.out/k/STOCK).open('xb'))
        for lines in zip_longest(*files):
            assert all(lines)
            *items,baseline=map(json.loads,lines)
            iid=baseline['image_id']
            assert iid not in seen and all(b['image_id']==iid for b in items)
            seen.add(iid)
            data=[[dict(d,view=v) for d in b['coco']] for v,b in zip(views,items)]
            groups=clusters(data)[:100]
            assert len(groups)==len(baseline['coco'])
            batch={key:[] for key in ARMS}
            for (score,_,members),det in zip(groups,baseline['coco']):
                assert det['score']==score
                old=det['segmentation']
                for key,rle in variants(members,old).items():
                    batch[key].append(dict(det,segmentation=rle))
                    changed[key]+=int(rle!=old)
            for key,rows in batch.items():
                streams[key].write(encode(dict(baseline,coco=rows)))
            total+=len(groups)
            if len(seen)%100==0:print('done',len(seen),flush=True)
    assert len(seen)==705
    arms={key:dict(sha256=sha256((a.out/key/STOCK).read_bytes()).hexdigest(),
                   detections=total,passes=8,changed_masks=changed[key]) for key in ARMS}
    assert arms['base']['sha256']==sel['reference']
    meta=dict(arms=arms,inputs=inputs,split='dev',images=705,source=sel['arm'],scheme=sel['views'],plan=a.pin)
    (a.out/'export.json').write_bytes(encode(meta))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('dest','out'):parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--root',type=Path,help='Diagnostic mode only')
    parser.add_argument('--pin')
    args=parser.parse_args()
    if args.root:diagnostic(args)
    else:run(args)
