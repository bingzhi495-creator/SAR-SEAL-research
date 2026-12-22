"""Fuse independent 624 detector views on their common original lattice. No labels."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
from contextlib import ExitStack
import numpy as np
from pycocotools import mask as codec
from scipy.ndimage import distance_transform_edt as edt
STOCK='STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl'
SETS={'two':['id'],'four':['id','h'],'six':['id','h','v'],'eight':['id','h','v','r']}
SETS['square']=['id','h','v','u']
SETS['all']=['id','h','v','r','t','u','l','a']
POLICIES=['top','vote','cover','trim','distance','plain']


def read(p):
    return json.loads(p.read_bytes())


def encode(x):
    return (json.dumps(x,separators=(',',':'),allow_nan=False)+'\n').encode()


def clusters(blocks):
    # Keep all native candidates from all sources. The most confident unused
    # candidate is the next reference. At most one member per source per cluster.
    dets=[d for b in blocks for d in b]
    if not dets:return []
    p=np.array([d['score'] for d in dets])
    masks=[d['segmentation'] for d in dets]
    labels=np.repeat(np.arange(len(blocks)),[len(b) for b in blocks])
    cuts=np.cumsum([0]+[len(b) for b in blocks])
    valid=np.ones(len(dets),dtype=bool)
    mat=codec.iou(masks,masks,[0]*len(masks))
    groups=[]
    for j in np.argsort(-p,kind='stable'):
        if not valid[j]:continue
        valid[j]=False
        options=(mat[j]>=.45)&valid
        ids=[j]
        for src in np.unique(labels[options]):
            if src==labels[j]:continue
            lo,hi=cuts[src:src+2]
            a=lo+np.argmax(options[lo:hi]*mat[j,lo:hi]*p[lo:hi])
            ids.append(int(a))
            valid[a]=False
        vals=p[ids]
        n=len(ids)
        peak=float(p[j])
        support=float(vals.sum()/len(blocks))
        align=float(np.average(mat[j,ids],weights=vals)) if n>1 else 1.
        score=(.8*support+.2*peak)*(.5+.5*align)
        groups.append((score,support,[dets[i] for i in ids]))
    return sorted(groups,key=lambda row:-row[0])


def decide(members,policies):
    out={k:members[0]['segmentation'] for k in policies}
    if len(members)<2 or members[0]['score']<.01:return out
    items=[m['segmentation'] for m in members]
    boxes=codec.toBbox(items).astype(int)
    x,y=np.maximum(0,boxes[:,:2].min(0)-3)
    xx,yy=np.minimum(800,(boxes[:,:2]+boxes[:,2:]).max(0)+3)
    if xx<=x or yy<=y:return out
    crop=np.s_[y:yy,x:xx]
    stack=np.stack([codec.decode(item)[crop].copy() for item in items])
    w=np.array([m['score'] for m in members])**1.5
    w=w/w.sum()
    field=np.einsum('ijk,i->jk',stack,w)
    canvas=np.zeros((800,800),dtype=np.uint8,order='F')
    for k in policies:
        if k=='top':continue
        if k=='distance':
            # Distances from pixel boundaries, clipped to a small local band.
            field2=np.stack([np.where(z,edt(z)-.5,.5-edt(1-z)).clip(-3,3) for z in stack])
            pix=np.einsum('ijk,i->jk',field2,w)>0.
        else:
            pix=field>dict(vote=.5,cover=.43,trim=.57,plain=.5)[k]
        if pix.any():
            canvas[crop]=pix
            rle=codec.encode(canvas)
            out[k]=dict(size=rle['size'],counts=rle['counts'].decode('ascii'))
    return out


def fuse(iid,blocks,policies):
    groups=clusters(blocks)
    ranks={k:[] for k in policies}
    for j,(score,support,members) in enumerate(groups):
        if j>=100 and 'plain' not in policies:break
        values=decide(members,policies)
        for k in policies:
            ranks[k].append(dict(image_id=iid,category_id=1,score=support if k=='plain' else score,
                                  segmentation=values[k]))
    rows={}
    for k,dets in ranks.items():
        dets=sorted(dets,key=lambda d:-d['score'])[:100]
        rows[k]=dict(image_id=iid,native_ranks=list(range(1,len(dets)+1)),coco=dets)
    return rows


def run(a):
    a.out.mkdir(parents=True)
    meta=dict(inputs={},arms={},split='dev',images=705,source=a.stage)
    data={}
    for view in SETS[a.sets[-1]]:
        for s in ('5202','5203'):
            key=s+'_'+view
            p=a.dest/s/a.stage/view/'dev'
            info=read(p/'export.json')
            assert info['seed']==int(s) and info['view']==view and info['images']==705
            raw=(p/a.arm/STOCK).read_bytes()
            digest=sha256(raw).hexdigest()
            assert digest==info['arms'][a.arm]['sha256']
            meta['inputs'][key]=dict(arm=a.arm,sha256=digest)
            data[key]=list(map(json.loads,raw.splitlines()))
            assert len(data[key])==705
    for scheme in a.sets:
        keys=[s+'_'+view for view in SETS[scheme] for s in ('5202','5203')]
        policies=POLICIES if a.full else ['vote','distance']
        heads={k:scheme+'_'+k for k in policies}
        with ExitStack() as stack:
            streams={}
            counts={k:0 for k in policies}
            for k,tag in heads.items():
                dst=a.out/tag
                dst.mkdir()
                streams[k]=stack.enter_context((dst/STOCK).open('xb'))
            for i in range(705):
                blocks=[data[k][i] for k in keys]
                iid=blocks[0]['image_id']
                assert all(b['image_id']==iid for b in blocks)
                results=fuse(iid,[b['coco'] for b in blocks],policies)
                for k,r in results.items():
                    counts[k]+=len(r['coco'])
                    streams[k].write(encode(r))
                if i%200==0:print(scheme,i,flush=True)
        for k,tag in heads.items():
            meta['arms'][tag]=dict(sha256=sha256((a.out/tag/STOCK).read_bytes()).hexdigest(),
                                   detections=counts[k],passes=len(keys))
    (a.out/'export.json').write_bytes(encode(meta))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',default='views')
    p.add_argument('--arm',default='shuffle')
    p.add_argument('--sets',nargs='+',default=['two','four','six','eight'],choices=list(SETS))
    p.add_argument('--full',action='store_true')
    run(p.parse_args())
