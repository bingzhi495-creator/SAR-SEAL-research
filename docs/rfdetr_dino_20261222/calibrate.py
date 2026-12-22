"""Keep the same DINO/LIE weights. Change the quality coefficient before class top-k."""
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from readout import (torch,model_for,inputs,render,resize,_raster,native_raster,emit,codebook,
                     arguments,images,sha,encode,STOCK)


@torch.no_grad()
def run(a):
    root=a.work/str(a.seed)/a.name
    root.mkdir(parents=True)
    net,prep=model_for(a)
    for split in ('dev','rsdd'):
        out=root/split
        out.mkdir()
        start=time.perf_counter()
        meta=dict(input=a.size,checkpoint=a.checkpoint,seed=a.seed,split=split,arms={})
        for i,(row,image) in enumerate(images(a,split),1):
            raw=net.raw(prep(image))
            prob=raw['pred_logits'][0].sigmoid()
            q=net.quality(raw)[0].sigmoid()
            codes={}
            for k in (45,65,80,100):
                a1=k/100
                scores=prob.clone()
                scores[:,0]=(1-a1)*prob[:,0]+a1*q
                codes[k]=codebook(scores)
            ids=sorted(set().union(*(c[0] for c in codes.values())))
            data=inputs(net,ids)
            coarse=resize(data[0],a.size)
            z=render(net.heads['lie'],data,net.rgb,a.size)
            assert torch.isfinite(z).all()
            def export(cut,gain,names):
                planes=z[0]-cut if gain==1 else (coarse+gain*(z-coarse))[0]-cut
                masks=_raster(planes) if split=='dev' else native_raster(planes,image.size[::-1])
                rles=dict(zip(ids,masks,strict=True))
                for label,k in names.items():
                    dst=out/label
                    if i==1:
                        dst.mkdir()
                        meta['arms'][label]=dict(alpha=k/100,cut=cut,gain=gain,detections=0)
                    emit(dst,row['image_id'],codes[k],rles)
                    meta['arms'][label]['detections']+=len(codes[k][0])
            export(0.,1.,{'stock':65})
            export(-.25,1.,{'lower':65,'q45_lower':45,'q80_lower':80,'q100_lower':100})
            export(-.5,1.,{'wide':65})
            export(-.25,1.5,{'boost_lower':65,'boost80_lower':80})
            if i%200==0:
                print(i,round(time.perf_counter()-start,1),flush=True)
        assert i==(705 if split=='dev' else 74)
        for name,info in meta['arms'].items():
            info['sha256']=sha((out/name/STOCK).read_bytes())
        meta.update(images=i,seconds=time.perf_counter()-start)
        (out/'export.json').write_bytes(encode(meta))
        print(split,i,meta['seconds'],flush=True)
    net.close()


if __name__=='__main__':
    p=arguments()
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--size',type=int,default=624)
    run(p.parse_args())
