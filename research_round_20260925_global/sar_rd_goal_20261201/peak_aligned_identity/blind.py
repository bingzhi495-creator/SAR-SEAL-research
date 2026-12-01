"""Scan July training blocks first, with no reference catalogue; match the old calibration scan exactly."""
from collections import defaultdict
from pathlib import Path
import argparse,json,sys
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'dense_identity_heads'))
from identity_data import split,adapt,EARLY,SEEDS,get
from dense import peak_indices,CenterModel,suppress

def suppress_blocks(chunks):
    rows=[('sea',float(s),0,0,int(r),int(c),c*20.,r*20.) for s,r,c in np.concatenate(chunks)]
    return np.asarray([(v[1],v[4],v[5]) for v in suppress(rows)],dtype='f8').reshape(-1,3)



def dump(file,obj):
    (HERE/file).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')


def scan(day,data,nets):
    cache=data/HERE.name
    src=data/'dense_polar_channels'/day
    blobs=defaultdict(list);hidden=[]
    cells=defaultdict(int)
    for name in get(src/'grid.json')['files']:
        with np.load(src/name) as z,torch.inference_mode():
            ro,co=z['offset'];sr,sc,h,w=z['core']
            r,c=ro+sr,co+sc
            group=split(day,r,c)
            rr,cc=np.ogrid[r:r+h,c:c+w]
            domain=z['domain']
            mask=np.zeros_like(domain)
            mask[sr:sr+h,sc:sc+w]=domain[sr:sr+h,sc:sc+w]&adapt.inside(rr,cc)
            cells[group]+=int(mask.sum())
            if not mask.any():continue
            image=torch.from_numpy(np.stack([z['vh'],z['vv']])[None]).cuda()
            hs=[net.net[:-1](image) for net in nets]
            field=torch.stack([net.net[-1](v) for net,v in zip(nets,hs)]).mean(0)[0,0].cpu().numpy()
            a,b=peak_indices(field,domain)
            keep=mask[a,b]
            a,b=a[keep],b[keep]
            blobs[group].append(np.column_stack([field[a,b],a+ro,b+co]))
            if group=='train':
                norm=torch.from_numpy(domain[None,None]).cuda().float()
                val=torch.cat([*hs,image],1)
                conv=F.avg_pool2d(val*norm,3,1,1)[0,:,a,b]/F.avg_pool2d(norm,3,1,1)[0,:,a,b]
                hidden.append(conv.T.cpu().numpy())
    train,cal=[suppress_blocks(blobs[mode]) for mode in ('train','cal')]
    with np.load(data/'dense_polar_channels'/(day+'_calls.npz')) as old:
        assert np.array_equal(cal,old['aligned'])
    pre=np.concatenate(blobs['train']);features=np.concatenate(hidden)
    key={tuple(rc):i for i,rc in enumerate(pre[:,1:])}
    assert len(key)==len(pre)
    ix=np.array([key[tuple(rc)] for rc in train[:,1:]])
    assert np.array_equal(pre[ix],train) and np.isfinite(features[ix]).all()
    np.savez_compressed(cache/(day+'_blind.npz'),calls=train,features=features[ix])
    assert all(get(HERE.parent/'dense_polar_channels'/'admission.json')[day][g+'_cells']==c for g,c in cells.items())
    return dict(training_cells=cells['train'],calibration_cells=cells['cal'],train_before_suppression=len(pre),
                train_after_suppression=len(train),calibration_after_suppression=len(cal),
                frozen_calibration_candidates_equal_every_row=True,reference_rows_used_to_build_peaks=0)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);data=p.parse_args().data
    (data/HERE.name).mkdir(exist_ok=True,parents=True)
    torch=adapt.gpu_setup()
    nets=[]
    for seed in SEEDS:
        net=CenterModel()
        net.net[0]=torch.nn.Conv2d(2,12,3,padding=1)
        net.load_state_dict(torch.load(data/'dense_polar_channels'/f'aligned_{seed}.pt',weights_only=True,map_location='cpu'))
        nets.append(net.cuda().requires_grad_(False).eval())
    report={}
    for d in EARLY:
        report[d]=scan(d,data,nets)
        dump('blind.json',report)
        print(d,report[d],flush=True)
