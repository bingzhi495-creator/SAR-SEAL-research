"""HRSID long-box proposals and hull posteriors at native pixel coordinates.
This stage reads the image roster, network files and images only.
"""
import argparse,sys,time,json,hashlib,copy
from pathlib import Path
import cv2,numpy as np,torch
from pycocotools import mask as mu
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_efficiency_20261223'))
import deploy
from network import Network,fast_detector,fast_masks,query_data,read,digest
from fast_masks import fields,h
from data import Archive,roster,save

def weights(folder,module,branch):
    t=read(folder/'train.json')
    record=read(folder/('sampling.json' if branch=='det' else 'completion.json'))
    assert digest(folder/'train.json')==record['history']
    assert record['train']==read(HERE/'results/input.json')['train']['sha256']
    assert record['weights']==digest(folder/'ema.pt')==t.get('sha256',t.get('weights'))
    model=copy.deepcopy(module)
    model.load_state_dict(torch.load(folder/'ema.pt',map_location='cpu',weights_only=True))
    return model.eval(),record['weights']

def decode(iid,b,grid,raw,q):
    x,y,w=grid
    xmin=max(0,int(x)-2);ymin=max(0,int(y)-2)
    size=(min(800,int(x+w)+3)-xmin,min(800,int(y+w)+3)-ymin)
    if min(size)<=0:return None
    field=h.d.paint(grid,raw[0].astype('f'),-.5,-.5,(xmin,ymin),size)
    pos=field>.5
    certainty=float(field[pos].sum()/max(1.,pos.sum()+field[~pos].sum()))
    if certainty<.12:return None
    def mask(th):
        binary=(field>th).astype('u1')
        if int(binary.sum())<2800:return None
        r=h.d.encode(binary,xmin,ymin)
        return r
    levels=[mask(th) for th in (.5,.28)]
    if not any(levels):return None
    return dict(score=float(b[4]),box=list(map(float,b[:4])),certainty=certainty,presence=float(q[0]),
        quality=float(q[1:].mean()),levels=levels)

@torch.inference_mode()
def run(a):
    deploy.setup()
    table=roster(a.root,a.work,a.split,a.manifest)
    arc=Archive(a.root)
    cfg=Network(a,'mono')
    detectors={'original':cfg.detectors[0]}
    masks={'source':cfg.heads[0]}
    pins={}
    for key in a.det:
        if key!='original':detectors[key],pins[key]=weights(a.cache/key,cfg.detectors[0],'det')
    for key in a.head:
        if key!='source':masks[key],pins[key]=weights(a.cache/key,cfg.heads[0],'mask')
    a.out.mkdir()
    start=time.perf_counter()
    count={k:0 for k in a.det}
    times=[];hashes=hashlib.sha256()
    with (a.out/'candidates.jsonl').open('x',encoding='utf-8') as f:
        for j,(iid,name) in enumerate(table.items()):
            gray=arc.image(name);hashes.update(gray.tobytes())
            t=time.perf_counter()
            results={}
            for k in a.det:
                boxes=fast_detector.boxes_for([detectors[k]],gray,((384,512),4))
                take=[]
                for b in boxes:
                    w,l=b[2]-b[0],b[3]-b[1]
                    if max(w,l)>=110 and w*l>=5500:take.append(b)
                take=take[:16];count[k]+=len(take)
                if take:
                    chips=list(fields.examples(gray,take,160,.93))
                    batch,geo=fast_masks._rotated_batch(chips,(0,1,2,3),'cuda')
                for m in a.head:
                    rows=[]
                    if take:
                        p,q=fast_masks._infer([masks[m]],batch,(0,1,2,3))
                        for i,b in enumerate(take):
                            r=decode(iid,b,geo[i],p[i],q[i])
                            if r:rows.append(r)
                    results[k+'_'+m]=rows
            times.append(time.perf_counter()-t)
            f.write(json.dumps(dict(image_id=iid,groups=results),allow_nan=False)+'\n')
            if (j+1)%100==0:print(j+1,count,round(time.perf_counter()-start,1),flush=True)
    arc.close()
    rec=dict(source=digest(Path(__file__)),models=pins,split=a.split,images=len(table),gray=hashes.hexdigest(),
             candidates=count,elapsed=time.perf_counter()-start,seconds_after_warmup=sum(times[4:]),
             detector=a.det,head=a.head,sha256=digest(a.out/'candidates.jsonl'),
             detector_parameters=cfg.npar['detector'],head_parameters=cfg.npar['masks'])
    save(a.out/'receipt.json',rec)
    print('DONE',rec,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cache','root','work','night','bank','model','out','manifest'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--det',nargs='+',default=['original','reg','view','wide'])
    p.add_argument('--head',nargs='+',default=['source','normalmask','longmask'])
    p.add_argument('--split',choices=['val','test'],required=True)
    run(p.parse_args())
