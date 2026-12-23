"""Validation only. Keep all original proposals, separating rescue and alignment."""
from pathlib import Path
import sys,argparse
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import proposals, trials
from trials import read,digest,save,NAMES

def update(main,local,mode):
    out=[row.copy() for row in main]
    xy=np.asarray(main,dtype=float).reshape(-1,5)[:,:4]
    area=(xy[:,2:]-xy[:,:2]).prod(1)
    used=set()
    for row in local:
        z=np.asarray(row[:4])
        overlap=proposals.iou(xy,area,z)
        if mode=='keep':
            # Never consume one of the reserved primary slots.
            if len(out)<100 and (not len(xy) or overlap.max()<.35):
                out.append([*row[:4],row[4]*.20])
        elif mode=='small':
            if not len(xy):continue
            j=int(overlap.argmax())
            if j in used or area[j]>256 or overlap[j]<.60:continue
            used.add(j)
            w=.65*row[4]/(.65*row[4]+main[j][4])
            out[j][:4]=list((1-w)*xy[j]+w*z)
        else:raise ValueError(mode)
    assert len(main)<=len(out)<=100
    assert all(x[4]==y[4] for x,y in zip(main,out))
    return sorted(out,key=lambda r:-r[4])

def inputs(a,spec,out):
    assert spec['detectors']==['d_base_8201','tiles'] and spec['cut']==.02
    folders=[a.night/'d_base_8201',a.bank/'tiles']
    for loc in folders:
        info=read(loc/'infer.json')
        assert info['roster']==NAMES['val'] and info['results']['multi']['sha256']==digest(loc/'multi.json')
    views=[]
    for loc in folders:
        ns=argparse.Namespace(root=a.root,work=a.work,split='val',manifest=None,inputs=[loc/'multi.json'],
                grid=['mask'],weights=[1.],cut=.02,mask_shift=0.,families=None,variant='baseline')
        views.append(proposals.collect(ns)[0])
    original=a.bank/'cross/base_edge/boxes.json'
    assert read(original)['data']==views[0]
    boxes={k:update(v,views[1][k],spec['variant']) for k,v in views[0].items()}
    size=sum(map(len,boxes.values()))
    print('PROPOSALS',spec['variant'],size,flush=True)
    out.mkdir()
    save(out/'boxes.json',dict(data=boxes,meta=dict(split='val',roster=NAMES['val'],images=len(boxes),oracle=False,
        variant=spec['variant'],boxes=size,original=digest(original),local=digest(folders[1]/'multi.json'),
        generator=digest(Path(__file__)),preprocess=digest(Path(proposals.__file__)))))
    save(out/'config.json',spec)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','work','night','bank','gpu','matrix'):
        p.add_argument('--'+name,type=Path,required=True)
    trials.inputs=inputs
    trials.run(p.parse_args())
