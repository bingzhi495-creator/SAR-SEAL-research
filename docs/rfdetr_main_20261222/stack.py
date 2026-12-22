"""Frozen composition check. Feed decoder sampling changes through trained detail and quality heads."""
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from heads_inside import (parser,load,modules,torch,images,OutputTap,restore,mask,quality,rgb_from,
                          choices,codebook,emit,_raster,sha,encode,STOCK,json)
from integrate import checked_load
from deform import SampleFusion,build_arms


@torch.no_grad()
def evaluate(a):
    det,prep=load(a)
    tap=OutputTap(det)
    ops=modules(a.source)
    root=a.work/str(a.seed)
    fine=restore(root/'fine',ops,tap)
    if a.upstream=='none':
        net=det
    else:
        info=json.loads((root/a.from_group/'train.json').read_bytes())
        upstream=build_arms(det,[a.upstream],ops,info['init'])
        checked_load(upstream[a.upstream],root/a.from_group,info,a.upstream)
        net=SampleFusion(det,upstream)
    out=root/a.group/'dev'
    out.mkdir(parents=True)
    report=dict(upstream=a.upstream,origin=a.from_group,seed=a.seed,arms={})
    t=time.perf_counter()
    for i,(row,im) in enumerate(images(a,'dev'),1):
        batch=prep(im)
        raw=net(batch)
        rgb=rgb_from(batch)
        qs={k[2:]:quality(head,tap,raw,rgb)[0].sigmoid() for k,head in fine.items() if k.startswith('Q-')}
        probabilities=choices(raw['pred_logits'][0].sigmoid(),qs,a.alpha)
        assert all(torch.isfinite(v).all() for v in probabilities.values())
        codes={k:codebook(p) for k,p in probabilities.items()}
        ids=sorted(set(v for code in codes.values() for v in code[0]))
        ix=torch.tensor(ids,device='cuda')
        for tag in a.detail:
            z=raw['pred_masks'][:,ix] if tag=='base' else mask(fine[tag],tap,rgb,ix)
            assert torch.isfinite(z).all()
            rles=dict(zip(ids,_raster(z[0]),strict=True))
            for name,code in codes.items():
                key=tag if name=='orig' else tag+'_'+name
                if i==1:
                    (out/key).mkdir()
                    report['arms'][key]=dict(detections=0)
                emit(out/key,row['image_id'],code,rles)
                report['arms'][key]['detections']+=len(code[0])
        if i%100==0 or i==1:
            print('eval',i,round(time.perf_counter()-t,1),flush=True)
    assert i==705
    if net is not det:
        net.close()
    tap.close()
    for key,item in report['arms'].items():
        item['sha256']=sha((out/key/STOCK).read_bytes())
    report.update(images=i,seconds=time.perf_counter()-t)
    (out/'export.json').write_bytes(encode(report))
    print('stack',len(report['arms']),flush=True)


if __name__=='__main__':
    p=parser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--from-group',default='sample')
    p.add_argument('--upstream',default='a2-psO')
    p.add_argument('--group',default='stack')
    p.add_argument('--alpha',nargs='+',type=float,default=[.5])
    p.add_argument('--detail',nargs='+',default=['base','last','lie','shuffle','ps'])
    evaluate(p.parse_args())
