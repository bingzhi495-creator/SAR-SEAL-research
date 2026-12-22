"""Subpixel registration of view-specific signed mask distances. No annotations."""
from pathlib import Path
from contextlib import ExitStack
from hashlib import sha256
import sys
import argparse
import numpy as np
from scipy.ndimage import shift
sys.path.insert(0,str(Path(__file__).resolve().parent))
from combine import STOCK,SETS,clusters,codec,edt,read,encode,json

# (x,y), derived from medians of high confidence matched DEV predictions.
OFFSET={'id':(0.,0.),'h':(.61,0.),'v':(0.,1.02),'r':(.79,.23)}
# Additional symmetries use b - R^-1 b, b=(.305,.51), with no new calibration.
OFFSET.update(u=(.61,1.02),t=(-.205,.205),l=(-.205,.815),a=(.815,.815))
ARMS=['none','half','full','wider','focus','plain','extra']


def centroids(blocks):
    a,b=blocks
    x=[d['segmentation'] for d in a if d['score']>.45]
    y=[d['segmentation'] for d in b if d['score']>.25]
    if not x or not y:return []
    values=[]
    m=codec.iou(x,y,[0]*len(y))
    def center(rle):
        c=codec.decode(rle)
        grid=np.arange(800)
        return np.array([c.sum(0)@grid,c.sum(1)@grid])/c.sum()
    for i,j in enumerate(m.argmax(1)):
        if m[i,j]>=.55 and codec.toBbox([x[i],y[j]])[:,2:].max()<=72:
            values.append(center(y[j])-center(x[i]))
    return values


def align(group,policies):
    top=group[0]['segmentation']
    out=dict.fromkeys(policies,top)
    if group[0]['score']<.01:return out
    boxes=codec.toBbox([d['segmentation'] for d in group]).astype(int)
    x,y=np.maximum(0,boxes[:,:2].min(0)-3)
    xx,yy=np.minimum(800,(boxes[:,:2]+boxes[:,2:]).max(0)+3)
    if xx<=x or yy<=y:return out
    crop=np.s_[y:yy,x:xx]
    w=np.array([d['score'] for d in group])**1.5
    w/=w.sum()
    fields=[]
    coords=[]
    for d in group:
        z=codec.decode(d['segmentation'])[crop].copy()
        fields.append(np.where(z,edt(z)-.5,.5-edt(1-z)).clip(-3,3))
        coords.append(OFFSET[d['view']])
    canvas=np.zeros((800,800),dtype=np.uint8,order='F')
    memory={}
    for kind in policies:
        if kind=='none' and len(group)==1:continue
        scale={'none':0.,'half':.5,'extra':1.25,'balanced':1.25}.get(kind,1.)
        if scale not in memory:
            memory[scale]=np.stack([shift(f,(-dy*scale,-dx*scale),order=1,mode='nearest')
                                  if scale and (dx or dy) else f for f,(dx,dy) in zip(fields,coords)])
        weights=w
        if kind in ('focus','balanced'):
            weights=w*np.array([2 if d['view']=='id' else 1 for d in group])
            weights/=weights.sum()
        if kind=='axes':
            weights=w*np.array([2 if d['view'] in ('id','h','v','u') else 1 for d in group])
            weights/=weights.sum()
        pix=np.einsum('ijk,i->jk',memory[scale],weights)>(-.10 if kind=='wider' else 0.)
        if pix.any():
            canvas[crop]=pix
            r=codec.encode(canvas)
            out[kind]=dict(size=r['size'],counts=r['counts'].decode('ascii'))
    return out


def registered(iid,blocks,views,policies):
    tagged=[[dict(m,view=view) for m in dets] for dets,view in zip(blocks,views)]
    groups=clusters(tagged)
    ranks={k:[] for k in policies}
    for i,(score,support,objects) in enumerate(groups):
        if i>=100 and 'plain' not in policies:break
        values=align(objects,policies)
        for k in policies:
            ranks[k].append(dict(image_id=iid,category_id=1,score=support if k=='plain' else score,
                                  segmentation=values[k]))
    result={}
    for k,dets in ranks.items():
        dets=sorted(dets,key=lambda d:-d['score'])[:100]
        result[k]=dict(image_id=iid,native_ranks=list(range(1,len(dets)+1)),coco=dets)
    return result


def run(a):
    a.out.mkdir(parents=True)
    views=SETS[a.scheme]
    sources={}
    meta=dict(arms={},split='dev',images=705,scheme=a.scheme,source=a.arm,inputs={},offset=OFFSET,diagnostic={})
    for view in views:
        for seed in ('5202','5203'):
            p=a.dest/seed/'views'/view/'dev'
            raw=(p/a.arm/STOCK).read_bytes()
            meta['inputs'][seed+'_'+view]=sha256(raw).hexdigest()
            assert read(p/'export.json')['arms'][a.arm]['sha256']==meta['inputs'][seed+'_'+view]
            sources[seed,view]=list(map(json.loads,raw.splitlines()))
            assert len(sources[seed,view])==705
            if a.diagnose:
                pairs=[]
                for row,base in zip(sources[seed,view],sources[seed,'id']):
                    pairs.extend(centroids([base['coco'],row['coco']]))
                meta['diagnostic'][seed+'_'+view]=dict(n=len(pairs),quartiles=np.quantile(pairs,[.25,.5,.75],axis=0).tolist())
    arms=['full','wider','focus'] if a.short else ARMS
    if a.extend:arms=['full','wider','focus','extra','balanced','axes']
    with ExitStack() as stack:
        streams={}
        for tag in arms:
            (a.out/tag).mkdir()
            streams[tag]=stack.enter_context((a.out/tag/STOCK).open('xb'))
        nums=dict.fromkeys(arms,0)
        for i in range(705):
            items=[d[i] for d in sources.values()]
            iid=items[0]['image_id']
            assert all(d['image_id']==iid for d in items)
            fused=registered(iid,[d['coco'] for d in items],[v for s,v in sources],arms)
            for tag,result in fused.items():
                streams[tag].write(encode(result))
                nums[tag]+=len(result['coco'])
            if i%200==0:print(a.scheme,i,flush=True)
    for tag in arms:
        h=sha256((a.out/tag/STOCK).read_bytes()).hexdigest()
        meta['arms'][tag]=dict(sha256=h,detections=nums[tag],passes=2*len(views))
        if tag=='none' and a.arm=='shuffle':
            p=a.dest/('few' if a.scheme=='four' else 'many')/'export.json'
            assert h==read(p)['arms'][a.scheme+'_distance']['sha256']
    (a.out/'export.json').write_bytes(encode(meta))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('dest','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--scheme',choices=['four','six','eight','square','all'],required=True)
    p.add_argument('--arm',default='shuffle')
    p.add_argument('--diagnose',action='store_true')
    p.add_argument('--short',action='store_true')
    p.add_argument('--extend',action='store_true')
    run(p.parse_args())
