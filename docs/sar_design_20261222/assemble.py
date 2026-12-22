"""Import original detector outputs and consolidate overlaps. Validation oracle is separate."""
import sys,argparse,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crops import read,save,digest,NAMES,roster

def collect(a):
    files=roster(a.root,a.work,a.split,a.manifest)
    ids=[str(i)for i in files]
    arrays=[]
    hashes=[]
    if a.oracle:
        assert not a.inputs and a.split=='val'
        out={k:[] for k in ids}
        for t in read(a.root/'annotations/train2017.json')['annotations']:
            k=str(t['image_id'])
            if k in out:
                x,y,w,h=t['bbox']
                out[k].append([x,y,x+w,y+h,1.])
        assert sum(map(len,out.values()))==1912
        return out,hashes
    assert len(a.inputs)==len(a.weights)==len(a.grid)
    for p,grid in zip(a.inputs,a.grid):
        data=read(p)
        assert set(data)==set(ids)
        hashes.append(digest(p))
        for iid,boxes in data.items():
            assert len(boxes)<=100
            for row in boxes:
                assert len(row)==5 and all(math.isfinite(k) for k in row)
                x,y,X,Y,s=row
                assert x<X and y<Y and 0<=s<=1
                if grid=='mask':
                    # Original HRSID bboxes include the last vertex while COCO raster bounds exclude it.
                    row[2]=min(800.,X+1.)
                    row[3]=min(800.,Y+1.)
        arrays.append(data)
    assert min(a.weights)>0
    out={k:merge([r[k]for r in arrays],a.weights,a.cut)for k in ids}
    return out,hashes

def merge(views,wt,cut):
    items=[]
    for j,(v,w) in enumerate(zip(views,wt)):
        for box in v:
            if box[4]>=cut:items.append((box[4]*w,j,box))
    if not items:return []
    if len(views)==1:return sorted((r for _,_,r in items),key=lambda r:-r[4])[:100]
    items.sort(key=lambda t:-t[0])
    means=np.zeros((len(items),4)); support=np.zeros((len(items),len(views)))
    cnt=0
    for weight,j,row in items:
        x=np.array(row[:4])
        active=means[:cnt]
        if cnt:
            wh=np.maximum(0.,np.minimum(x[2:],active[:,2:])-np.maximum(x[:2],active[:,:2]))
            inter=wh[:,0]*wh[:,1]
            area=(active[:,2:]-active[:,:2]).prod(1)
            overlap=inter/(area+np.prod(x[2:]-x[:2])-inter+1.e-8)
            k=int(overlap.argmax())
            if overlap[k]<.53:k=cnt
        else:k=cnt
        if k==cnt:cnt+=1
        if support[k,j]>0:continue
        total=support[k].sum()
        means[k]=(total*means[k]+weight*x)/(total+weight)
        support[k,j]=weight
    rows=[]
    for xy,v in zip(means[:cnt],support[:cnt]):
        avg=v.sum()/sum(wt)
        peak=max(m/w for m,w in zip(v,wt))
        score=.8*avg+.2*peak
        if score>=cut:rows.append([*xy.tolist(),float(score)])
    return sorted(rows,key=lambda r:-r[4])[:100]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','root','out'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--inputs',type=Path,nargs='+')
    p.add_argument('--weights',type=float,nargs='+',default=[1.])
    p.add_argument('--grid',choices=['mask','box'],nargs='+',default=['box'])
    p.add_argument('--cut',type=float,default=.045)
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--manifest',type=Path)
    p.add_argument('--oracle',action='store_true')
    a=p.parse_args()
    if a.split=='test' and a.oracle:raise ValueError('No test annotations in proposal generation')
    data,pins=collect(a)
    a.out.mkdir()
    meta=dict(split=a.split,oracle=a.oracle,roster=NAMES[a.split],images=len(data),boxes=sum(map(len,data.values())),
              sources=pins,weights=a.weights,grid=a.grid,cut=a.cut)
    save(a.out/'boxes.json',dict(meta=meta,data=data))
    print(meta)
