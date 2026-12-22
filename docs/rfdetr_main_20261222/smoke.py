"""Check graph placement, identity and gradient flow on one real FIT image."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from network import Fusion,make_arms,modules,torch
from engine import parser, load, time
from train import fit_rows,sample,HungarianMatcher

if __name__=='__main__':
    p=parser()
    p.add_argument('--source',type=Path,required=True)
    a=p.parse_args()
    model,prep=load(a)
    db,rows=fit_rows(a.root)
    image,target=sample(a.root,db,rows[0])
    batch=prep(image)
    with torch.no_grad():
        base=model(batch)
    tags='base d1-lie d4-shuffle neck-cbam neck-ps neck-tem q2-grid q4-lie m1-lie m4-conv post-shuffle'.split()
    arms=make_arms(tags,modules(a.source),5217)
    net=Fusion(model,arms)
    matcher=HungarianMatcher(cost_class=2,cost_bbox=5,cost_giou=2,cost_mask_ce=5,cost_mask_dice=5,mask_point_sample_ratio=16)
    matcher._mask_compact_device_supported=lambda *args,**kwargs:False
    for i in range(4):
        t=time.perf_counter()
        out=net(batch)
        pairs=matcher(out,[target]*len(tags),group_detr=1)
        if not i:
            for k,v in out.items():
                print(k,v.shape,(v-v[:1]).abs().max().item(),(v[:1]-base[k]).abs().max().item())
        loss=sum(v.mean() for v in out.values())
        loss.backward()
        print(i,torch.cuda.max_memory_allocated()/2**20,float(loss),time.perf_counter()-t,flush=True)
    for k,m in arms.items():
        print(k,[(n,round(float(p.grad.norm()),10)) for n,p in m.named_parameters() if p.grad is not None and p.grad.norm()>0][:2])
    net.close()
