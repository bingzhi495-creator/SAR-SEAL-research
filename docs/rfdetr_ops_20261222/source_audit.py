"""Validate cached ROI identities, membership, all model outputs and training receipts."""
import argparse
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from pycocotools import mask
import torch

from source_heads import ARMS, SourceHead, modules
from source_data import FLOOR, fit_gt, m, resize


@torch.no_grad()
def audit(a):
    torch.set_num_threads(3)
    src=modules(a.source)
    raw=a.base.read_bytes()
    dets=json.loads(raw)
    if a.tag=='share':
        assert sha256(raw).hexdigest()=='219a284f67f0a19495a0ce9179b195a78824b3457f7a68e6cfb0aef028f1de5c'
    else:
        ids={d['image_id']:[800,800] for d in dets}
        rows,_=m.predictions(a.original,ids)
        assert list(rows.values())==dets
    assert len(set(d['image_id'] for d in dets))==705
    gt,_=m.ground_truth(a.root,'dev')
    sets=[{i['file_name'].split('_')[0] for i in t['images']} for t in (fit_gt(a.root),gt)]
    with np.load(a.work/(a.tag+'.npz')) as pack:
        ids=pack['ids'].tolist()
        regions=pack['regions'].tolist()
        x=pack['x']
    assert len(ids)==len(regions)==len(x)
    assert np.isfinite(x).all()
    expected=[]
    for i,d in enumerate(dets):
        if d['score']<FLOOR:
            continue
        col,row,w,h=map(int,mask.toBbox(d['segmentation']))
        if min(w,h)<3 or max(w,h)>160:
            continue
        j=len(expected)
        left,top,s=regions[j]
        assert 0<=left<=col and col+w<=left+s<=800
        assert 0<=top<=row and row+h<=top+s<=800
        tile=mask.decode(d['segmentation'])[top:top+s,left:left+s]
        assert np.array_equal(resize(tile),x[j,2]) and np.float32(d['score'])==x[j,4,0,0]
        expected.append(i)
    assert expected==ids
    result=dict(tag=a.tag,base_sha256=sha256(raw).hexdigest(),count=len(dets),
                regions=len(ids),all_mask_crops_match=True,shared_prefixes=len(sets[0]&sets[1]),heads=[])
    data=torch.from_numpy(x)
    for seed in [5217,5218]:
        for name in ARMS:
            folder=a.work/str(seed)/name
            model=SourceHead(src,name).eval()
            model.load_state_dict(torch.load(folder/'head.pt',map_location='cpu',weights_only=True),strict=True)
            with np.load(folder/(a.tag+'.npz')) as cache:
                y,q=cache['delta'],cache['quality']
            assert y.shape==(len(x),32,32) and q.shape==(len(x),)
            assert np.isfinite(y).all() and np.isfinite(q).all()
            assert (q>=0).all() and (q<=1).all()
            diff=0.
            for start in range(0,len(data),32):
                sl=slice(start,start+32)
                yp,qp=model(data[sl])
                assert torch.isfinite(yp).all() and torch.isfinite(qp).all()
                diff=max(diff,float(np.abs(y[sl]-yp.numpy()).max()),float(np.abs(q[sl]-qp.numpy()).max()))
            assert diff<.0001,diff
            print(a.tag,seed,name,diff,flush=True)
            train=json.loads((folder/'train.json').read_bytes())
            assert train['seed']==seed and train['name']==name and train['epochs']==len(train['loss'])==12
            assert np.isfinite(train['loss']).all() and train['grad_norm_step2']>0
            result['heads'].append(dict(seed=seed,name=name,max_delta=diff))
    with (a.work/('audit_'+a.tag+'.json')).open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','root','work','base']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--tag',required=True)
    p.add_argument('--original',type=Path)
    audit(p.parse_args())
