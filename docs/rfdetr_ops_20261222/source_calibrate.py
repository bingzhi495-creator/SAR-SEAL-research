"""Low-amplitude score and boundary probes after an already refined detector."""
import argparse
from pathlib import Path
import json
import numpy as np
from source_apply import encode


def apply(a):
    base=json.loads(a.base.read_bytes())
    with np.load(a.work/'share.npz') as d:
        ids,regions,x=d['ids'].tolist(),d['regions'].tolist(),d['x']
    orig=np.array([base[i]['score'] for i in ids])
    assert np.allclose(x[:,4,0,0],orig)
    edge=np.maximum(0,1-np.abs(x[:,3]*3)/2)
    mass=edge.sum((1,2)).clip(min=1)
    with a.changes.open('x') as out:
        def add(name,scores=None,rles=None):
            if scores is None:
                scores=[None]*len(ids)
            if rles is None:
                rles=[None]*len(ids)
            edits=[[i,v,r] for i,v,r in zip(ids,scores,rles) if v is not None or r is not None]
            out.write(json.dumps(dict(name=name,edits=edits),allow_nan=False,separators=(',',':'))+'\n')
        for group in a.groups:
            fields,qualities=[],[]
            for arm in group.split('+'):
                for seed in (5217,5218):
                    with np.load(a.work/str(seed)/arm/'share.npz') as p:
                        fields.append(p['delta'])
                        qualities.append(p['quality'])
            d=np.mean(fields,axis=0)
            q=np.mean(qualities,axis=0)
            sd=np.std(fields,axis=0)
            motion=(edge*np.abs(d)).sum((1,2))/mass
            spread=(edge*sd).sum((1,2))/mass
            bias=(edge*d).sum((1,2))/mass
            if a.joint:
                for b,n in [(.025,0),(0,.075),(.025,.075),(.0125,.125),(.025,.15),(.05,.075)]:
                    add(f'{group}_b{b:g}_n{n:g}',orig*np.exp(-b*np.abs(bias)-n*spread))
                continue
            for w in (.025,.075):
                for key,risk in [('edge',motion),('noise',spread),('bias',np.abs(bias)),('quality',1-q)]:
                    add(f'{group}_{key}{w:g}',orig*np.exp(-w*risk))
                add(f'{group}_soft{w:g}',(1-w)*orig+w*q)
            # Keep agreement on sign, downweight local differences among the heads.
            stable=np.sign(d)*np.maximum(0,np.abs(d)-sd)
            for scale in (.125,.25):
                rles=[encode(base[i]['segmentation'],*c,f,scale) for i,c,f in zip(ids,regions,stable)]
                add(f'{group}_stable{scale:g}',rles=rles)
            print(group,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['work','base','changes']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--groups',nargs='+',default=['conv','combo','lie+gauss+shuffle+cbam+former+snake+combo'])
    p.add_argument('--joint',action='store_true')
    apply(p.parse_args())
