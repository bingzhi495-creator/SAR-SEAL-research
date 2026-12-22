"""Load one completed 624 model and produce one COCO mask list or replay DEV705."""
from pathlib import Path
import sys
import json
from hashlib import sha256
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from readout import (torch,model_for,inputs,render,resize,_raster,images,
                     codebook,STOCK,encode)
from engine import parser


@torch.no_grad()
def predict(net,prep,image,iid,alpha,cut,gain):
    if image.size!=(800,800):
        raise ValueError("Expected an HRSID-format 800 x 800 RGB or grayscale image")
    raw=net.raw(prep(image.convert('RGB')))
    prob=raw['pred_logits'][0].sigmoid()
    q=net.quality(raw)[0].sigmoid()
    # Match the exact row layout used by calibrate.py's batched mask dot product.
    ids=set()
    for a in (.45,.65,.80,1.,alpha):
        scores=prob.clone()
        scores[:,0]=(1-a)*prob[:,0]+a*q
        selected,ranks,values=codebook(scores)
        ids.update(selected)
    ids=sorted(ids)
    data=inputs(net,ids)
    coarse=resize(data[0],624)
    z=render(net.heads['lie'],data,net.rgb,624)
    planes=z[0]-cut if gain==1 else (coarse+gain*(z-coarse))[0]-cut
    assert torch.isfinite(planes).all()
    masks=dict(zip(ids,_raster(planes),strict=True))
    rows=[dict(image_id=iid,category_id=1,score=p,segmentation=masks[k])
          for p,k in zip(values,selected,strict=True)]
    return rows,ranks


def run(a):
    info=json.loads((a.work/str(a.seed)/a.checkpoint/'train.json').read_bytes())
    assert info['sensor']=='grid' and info['detector_size']==624 and info['seed']==a.seed
    a.rate=info['rate']
    assert 0<=a.alpha<=1
    net,prep=model_for(a)
    try:
        if a.image:
            with Image.open(a.image) as im:
                rows,_=predict(net,prep,im,a.image_id,a.alpha,a.cut,a.gain)
            data=rows
        else:
            raw=(a.check/STOCK).read_bytes()
            meta=json.loads((a.check.parent/'export.json').read_bytes())
            arm=meta['arms'][a.check.name]
            digest=sha256(raw).hexdigest()
            assert meta['seed']==a.seed and meta['checkpoint']==a.checkpoint and meta['split']=='dev'
            assert digest==arm['sha256'] and (arm['alpha'],arm['gain'],arm['cut'])==(a.alpha,a.gain,a.cut)
            n=0
            for i,((sample,im),expected) in enumerate(zip(images(a,'dev'),map(json.loads,raw.splitlines()),strict=True),1):
                iid=sample['image_id']
                rows,ranks=predict(net,prep,im,iid,a.alpha,a.cut,a.gain)
                assert expected['image_id']==iid and expected['native_ranks']==ranks and rows==expected['coco'],i
                n+=len(rows)
                if i%250==0:
                    print(i,n,flush=True)
            assert i==705 and n==arm['detections']
            data=dict(images=i,seed=a.seed,model=a.checkpoint,reference_sha256=digest,detections=n,
                      alpha=a.alpha,gain=a.gain,cut=a.cut,exact_ranks_scores_rles=True)
        with a.out.open('xb') as fp:
            fp.write(encode(data))
        print('verified' if not a.image else 'saved',len(data) if a.image else data)
    finally:
        net.close()


if __name__=='__main__':
    p=parser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--checkpoint',default='sarfit')
    p.add_argument('--alpha',type=float,default=.65)
    p.add_argument('--gain',type=float,default=1.5)
    p.add_argument('--cut',type=float,default=-.25)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--image-id',type=int,default=1)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--image',type=Path)
    g.add_argument('--check',type=Path)
    p.set_defaults(size=624)
    run(p.parse_args())
