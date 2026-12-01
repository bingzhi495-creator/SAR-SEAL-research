"""Extract frozen SAR-pretrained features from fixed-area core and disjoint context crops."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torchvision.ops import roi_align

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'foundation_rerank'))
from rerank import db,make_model


def normalized(path,sigma):
    a=db(path);return np.clip((a-np.median(a))/(4*sigma)+.5,0,1)


def tensors(records,vv,vh):
    grouping=defaultdict(list)
    for i,r in enumerate(records):grouping[r['chart']].append((i,r))
    all_views={n:torch.empty(len(records),2,96,96) for n in ('core','ring')}
    # Two native guard pixels also cover both crops' bilinear sampling footprints.
    d=(torch.arange(96)+.5)/96-.5; center=(d[:,None].abs()<=26/112)&(d[None,:].abs()<=26/112)
    for k,items in grouping.items():
        a=torch.from_numpy(np.stack([normalized(vv/(k+'.npy'),5.25697717),normalized(vh/(k+'.npy'),5.91150917)]))[None]
        ids=[i for i,_ in items]
        for name,side in (('core',48),('ring',112)):
            h=side/2;b=torch.tensor([[r['x']-h,r['y']-h,r['x']+h,r['y']+h] for _,r in items],dtype=torch.float32)
            views=roi_align(a,[b],output_size=96,spatial_scale=1,sampling_ratio=2,aligned=True)
            if name=='ring':views[:,:,center]=.5
            all_views[name][ids]=views
    return all_views


@torch.inference_mode()
def run(root):
    p=root/'candidate_identity/private';torch.set_num_threads(3)
    net=make_model(root/'foundation_rerank/private/s1_moco.pth','moco')
    data=[('train',root/'detector_local/phase_vv_train',root/'phase_adapt/train_private'),('weak',root/'native_background/private/projection_vv',root/'native_background/private/projection_vh'),('val',root/'detector_local/phase_vv_val',root/'detector_local/phase_val')]
    for key,vv,vh in data:
        records=json.loads((p/(key+'.json')).read_text());views=tensors(records,vv,vh);emb={}
        for name,x in views.items():
            for pol in ('vh','dual'):
                pieces=[]
                for chunk in x.split(32):
                    a=chunk.cuda()
                    if pol=='vh':a[:,0]=.5
                    pieces.append(net(a).cpu().numpy())
                emb[name+'_'+pol]=np.concatenate(pieces)
        np.savez(p/(key+'_features.npz'),**emb);print(key,len(records),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);run(p.parse_args().root)
