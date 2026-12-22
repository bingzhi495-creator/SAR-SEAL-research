"""Use predicted displacement as an uncertainty feature. No labels or refitting."""
import argparse
import json
from pathlib import Path

import numpy as np


def main(a):
    with np.load(a.work/(a.tag+'.npz')) as pack:
        ids=pack['ids'].tolist()
        x=pack['x']
    scores=x[:,4,0,0].astype('float64')
    # Use exact submitted scores for edits. Retain all unedited candidates.
    base=json.loads(a.base.read_bytes())
    original=np.array([base[i]['score'] for i in ids])
    assert np.allclose(scores,original,atol=1.e-7,rtol=0)
    sample=x[:,3]*3
    edge=np.maximum(0,1-np.abs(sample)/2)
    inside=x[:,2]
    total=inside.sum((1,2)).clip(min=1)
    with a.changes.open('x',encoding='utf-8') as stream:
        def write(name,value):
            assert np.isfinite(value).all()
            edits=[[i,v,None] for i,v in zip(ids,value.clip(0,1).tolist())]
            stream.write(json.dumps(dict(name=name,edits=edits),allow_nan=False,separators=(',',':'))+'\n')
        for group in a.groups:
            fields=[]
            for arm in group.split('+'):
                for seed in (5217,5218):
                    with np.load(a.work/str(seed)/arm/(a.tag+'.npz')) as p:
                        fields.append(p['delta'])
            disp=np.stack(fields)
            del fields
            mean=disp.mean(0)
            # Expected edit and variation across initialized heads on a two-cell boundary band.
            change=(edge*np.abs(mean)).sum((1,2))/total
            uncertain=(edge*disp.std(0)).sum((1,2))/total
            moved=(sample+mean>0)
            iou=(moved*inside).sum((1,2))/(moved+(1-moved)*inside).sum((1,2)).clip(min=1)
            for weight in (.25,.75,1.5):
                write(f'{group}_motion{weight:g}',original*np.exp(-weight*change))
                write(f'{group}_spread{weight:g}',original*np.exp(-weight*uncertain))
                write(f'{group}_overlap{weight:g}',original*np.exp(-weight*(1-iou)))
            print(group,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['work','base','changes']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--tag',default='share')
    p.add_argument('--groups',nargs='+',default=['conv','combo','lie+gauss+shuffle+cbam+former+snake+combo'])
    main(p.parse_args())
