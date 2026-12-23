"""Readout ablation on completed probability fields. Does not load image labels."""
import argparse, json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import numpy as np
from pycocotools import mask
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_design_20261222'))
import refined as old
from crops import read,save,digest,NAMES
# primary mask score modulation, alternate exponent, extra-mask multiplier.
ARMS={'main_quality':('fixed',0,1.), 'thin':('fixed',0,.20),
      'wide':('fixed',0,3.), 'spread':('fixed',1,1.), 'strict':('shape',1,1.),
      'consistent':('agree',1,1.), 'precise':('strict',1,1.),'rank':('agree',0,1.),
      'one':('agree',0,0.)}

def init(folder,names):
    global arms
    arms=names
    old.init(folder,'main',['main_quality','grid','integer'])

def features(i,b):
    vals=old.build(i,b)
    if 'main_quality' not in vals:return
    score,lead,others=vals['main_quality']
    area=float(mask.area(lead))
    geom=[v[1]for k,v in vals.items() if k!='main_quality']
    q=old.quality[i]
    agree=float(mask.iou(geom,[lead],[0]).mean()) if geom else .5
    reliability=float(np.clip((q[7]+q[8])*.5,0,1))
    shape=float(np.exp(-2.8/np.sqrt(area+10)))
    # Compare hypotheses to the same decoded mask inside a proposal.
    benefit=[]
    if others:
        overlaps=mask.iou([m for m,_ in others],[lead],[0])[:,0]
        for j,((m,r),ov) in enumerate(zip(others,overlaps)):
            # Retain moderately different masks. Strong differences tend to be
            # background, nearly identical copies have little marginal coverage.
            value=float(np.exp(-.5*((ov-.865)/.095)**2))
            benefit.append((m,r,value))
    factors=dict(fixed=1.,shape=shape**2,agree=(.2+.8*agree)**2,
                 strict=(.35+.65*reliability)*shape*(.5+.5*agree))
    return lead,score,factors,benefit

def one(item):
    iid,start,boxes=item
    options=[features(i,b) for i,b in enumerate(boxes,start)]
    out={}
    for name in arms:
        key,external,rate=ARMS[name]
        order=sorted([(m,s*coef[key],other) for m,s,coef,other in filter(None,options)],key=lambda row:-row[1])
        kept=[];first=[];extra=[]
        for m,s,candidates in order:
            if kept and mask.iou([m],kept,[0]*len(kept)).max()>.60:continue
            kept.append(m);first.append((s,m))
            if rate>0:
                seen={m['counts']}
                for alt,r,div in candidates:
                    if alt['counts'] in seen:continue
                    seen.add(alt['counts'])
                    extra.append((s*r*rate*((.18+1.52*div) if external else 1.),alt))
            if len(first)>=100:break
        rows=sorted(first+extra,key=lambda row:-row[0])[:100]
        out[name]=dict(image_id=iid,coco=[dict(image_id=iid,category_id=1,score=s,segmentation=m)
                                        for s,m in rows])
    return out

def run(folder,out,names,workers=3):
    info=read(folder/'boxes.json')
    meta=info['meta']
    assert not meta['oracle'] and meta['roster']==NAMES[meta['split']]
    assert meta['split']=='val' or (meta['split']=='test' and len(names)==1)
    fields=folder/'main/fields.json'
    native=folder/'main_native/native.json'
    f=read(fields);v=read(native)
    assert f['proposals']==digest(folder/'boxes.json') and f['meta']==meta
    assert v['fields']==digest(fields) and v['sha256']==digest(native.parent/'x.npy')
    assert v['origin']==digest(native.parent/'origin.npy')
    assert all(digest(fields.parent/n)==h for n,h in f['cache'].items())
    tasks=[];start=0
    for iid,boxes in info['data'].items():
        tasks.append((int(iid),start,boxes));start+=len(boxes)
    assert start==meta['boxes'] and len(tasks)==meta['images']
    out.mkdir(parents=True)
    with ExitStack() as stack:
        sinks={k:stack.enter_context((out/(k+'.jsonl')).open('x',encoding='utf8'))for k in names}
        pool=stack.enter_context(ProcessPoolExecutor(workers,initializer=init,initargs=(folder,names)))
        for row in pool.map(one,tasks,chunksize=4):
            for k,h in sinks.items():h.write(json.dumps(row[k],allow_nan=False,separators=(',',':'))+'\n')
    save(out/'receipt.json',dict(meta=meta,proposal=f['proposals'],native=digest(native),
        source=digest(Path(__file__)),refined=digest(Path(old.__file__)),
        results={k:dict(config=ARMS[k],sha256=digest(out/(k+'.jsonl'))) for k in names}))

if __name__=='__main__':
    import subprocess
    p=argparse.ArgumentParser()
    for k in ['folder','out','root']:p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args()
    assert read(a.folder/'boxes.json')['meta']['split']=='val'
    pred=a.out/'pred'
    run(a.folder,pred,list(ARMS))
    assert digest(pred/'main_quality.jsonl')==digest(a.folder/'pred/main_quality.jsonl')
    ev=HERE.parent/'rfdetr_prompt_20261222/evaluate.py'
    subprocess.run([sys.executable,'-I','-B','-X','utf8','-u',str(ev),'--directory',str(pred),
                    '--gt',str(a.root/'annotations/train2017.json'),'--split','val','--base','main_quality',
                    '--workers','3','--draws','0','--out',str(a.out/'scores.json')],check=True)
