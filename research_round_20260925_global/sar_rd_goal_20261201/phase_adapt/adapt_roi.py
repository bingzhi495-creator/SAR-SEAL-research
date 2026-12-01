"""Adapt the frozen SSDD detector's final classifier to phase-projected true RD."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import box_iou

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'sar_rd_cv_training_20261201'))
from train_cv import build_model


def image(path, device):
    a=np.load(path,allow_pickle=False)
    if a.shape!=(512,512) or not np.isfinite(a).all() or (a<0).any():raise ValueError(path.name)
    hi=max(float(np.percentile(a,99.8)),1e-6)
    return torch.from_numpy(np.clip(a/hi,0,1)).to(device).unsqueeze(0).repeat(3,1,1)


def assign(proposals,boxes,roles):
    # -1 retains only the source probability, -2 suppresses any supervision.
    overlaps=box_iou(proposals,boxes)
    answer=torch.full((len(proposals),),-1,dtype=torch.long,device=proposals.device)
    within=[]
    for tag in (0,1,2):
        use=overlaps[:,roles==tag]
        within.append(use.amax(1) if use.shape[1] else torch.zeros_like(answer,dtype=torch.float32))
    neg,pos,unknown=within
    touches=(neg>0)|(pos>0)|(unknown>0)
    answer[touches]=-2
    answer[(pos>=.5)&(unknown==0)&(neg==0)]=1
    answer[(neg>=.5)&(unknown==0)&(pos==0)]=0
    return answer


@torch.inference_mode()
def features(net,img,objects,generator):
    tensors,_=net.transform([img],None)
    fmap=net.backbone(tensors.tensors)
    proposals,_=net.rpn(tensors,fmap)
    h,w=tensors.image_sizes[0]
    gt=img.new_tensor([o['box'] for o in objects])*img.new_tensor([w,h,w,h])/512
    roles=torch.tensor([{'ship':1,'nonship':0,'unknown':2}[o['role']] for o in objects],device=img.device)
    proposals=torch.cat([gt,proposals[0]])
    tags=assign(proposals,gt,roles)
    selected=[]
    for role,limit in ((1,48),(0,48),(-1,64)):
        ids=torch.where(tags==role)[0].tolist()
        if role in (0,1):
            explicit=[i for i in ids if i<len(gt)]
            extra=[i for i in ids if i>=len(gt)]
            ids=explicit+generator.sample(extra,min(max(0,limit-len(explicit)),len(extra)))
        else:
            ids=generator.sample(ids,min(len(ids),limit))
        selected.extend(ids[:limit])
    if not selected:
        return torch.empty((0,1024),dtype=torch.float16),torch.empty(0,dtype=torch.long),torch.empty(0)
    selected=torch.tensor(selected,device=img.device)
    roi=net.roi_heads.box_roi_pool(fmap,[proposals[selected]],tensors.image_sizes)
    vec=net.roi_heads.box_head(roi)
    logits=net.roi_heads.box_predictor.cls_score(vec)
    return vec.cpu().half(),tags[selected].cpu(),logits.cpu().softmax(1)[:,1]


def adapt(net,bank,records,steps):
    layer=net.roi_heads.box_predictor.cls_score
    layer.requires_grad_(True)
    opt=torch.optim.AdamW(layer.parameters(),lr=.0001,weight_decay=.001)
    rng=random.Random(23)
    groups={k:[i for i,r in enumerate(records) if r['group']==k and (bank[i][1]==int(k=='ship')).any()] for k in ('ship','nonship')}
    order={k:[] for k in groups}
    counts=Counter();losses=[];draws=Counter();seen=set()
    for step in range(steps):
        samples=[]
        for group in groups:
            if not order[group]:order[group]=rng.sample(groups[group],len(groups[group]))
            idx=order[group].pop();draws[group]+=1;seen.add(idx)
            x,y,soft=bank[idx]
            for tag,limit in ((0,16),(1,16),(-1,32)):
                ids=torch.where(y==tag)[0].tolist()
                if ids:
                    keep=rng.sample(ids,min(len(ids),limit)); samples.append((x[keep],y[keep],soft[keep]))
                    counts[str(tag)]+=len(keep)
        xx,yy,teacher=[torch.cat(group).cuda() for group in zip(*samples)]
        logits=layer(xx.float());delta=logits[:,1]-logits[:,0]
        explicit=[F.binary_cross_entropy_with_logits(delta[yy==c],yy[yy==c].float()) for c in (0,1) if torch.any(yy==c)]
        if not explicit:raise ValueError('Batch lacks explicit roles')
        loss=torch.stack(explicit).mean()
        if torch.any(yy==-1): loss=loss+F.binary_cross_entropy_with_logits(delta[yy==-1],teacher[yy==-1])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(float(loss.detach()))
    return dict(draws=dict(draws),distinct_training_charts=len(seen),eligible_charts={k:len(v) for k,v in groups.items()},sampled_features=counts,
                first32_loss=float(np.mean(losses[:32])),last32_loss=float(np.mean(losses[-32:])))


@torch.inference_mode()
def predict(net,val,out):
    inputs=sorted(val.glob('*.npy'))
    if len(inputs)!=311:raise ValueError('Expected all validation charts')
    pred={}
    for i in range(0,len(inputs),4):
        group=inputs[i:i+4]
        for path,item in zip(group,net([image(p,'cuda') for p in group])):
            pred[path.stem]=dict(boxes=item['boxes'].cpu().tolist(),scores=item['scores'].cpu().tolist())
    out.write_text(json.dumps(pred),encoding='utf8')
    return sum(len(v['scores']) for v in pred.values())


def main(args):
    torch.manual_seed(23);torch.set_num_threads(4)
    net,_,_=build_model(SimpleNamespace(model='faster',min_size=448,max_size=640))
    net.load_state_dict(torch.load(args.teacher,map_location='cpu',weights_only=True)); net=net.eval().requires_grad_(False).cuda()
    rec=json.loads((args.train/'records_private.json').read_text(encoding='utf8'))
    if len(rec)!=240 or {r['group'] for r in rec}!={'ship','nonship'}:raise ValueError('Unexpected cohort')
    rng=random.Random(23);bank=[]
    for i,record in enumerate(rec):
        bank.append(features(net,image(args.train/(record['id']+'.npy'),'cuda'),record['objects'],rng))
        if (i+1)%60==0:print('ROI train features',i+1,flush=True)
    summary=adapt(net,bank,rec,320)
    torch.save(net.roi_heads.box_predictor.cls_score.state_dict(),args.weights)
    n=predict(net,args.val,args.pred)
    out=dict(seed=23,updates=320,batch_charts=2,head_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
             validation_charts=311,validation_output_count=n,unscored_test=True,training=summary)
    args.summary.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('train','val','teacher','pred','weights','summary'):
        p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
