"""Sweep the query-conditioned image residual with equal resolution in DINO and LIE."""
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
        total=0
        meta=dict(input=a.size,checkpoint=a.checkpoint,seed=a.seed,split=split,arms={},
                  alpha=.65,criterion='coarse + gain * LIE residual > cutoff')
        for i,(row,image) in enumerate(images(a,split),1):
            batch=prep(image)
            raw=net.raw(batch)
            prob=raw['pred_logits'][0].sigmoid()
            prob[:,0]=.35*prob[:,0]+.65*net.quality(raw)[0].sigmoid()
            code=codebook(prob)
            ids=code[0]
            total+=len(ids)
            data=inputs(net,ids)
            coarse=resize(data[0],a.size)
            z=render(net.heads['lie'],data,net.rgb,a.size)
            residual=z-coarse
            assert torch.isfinite(z).all()
            def export(label,planes):
                if i==1:
                    (out/label).mkdir()
                masks=_raster(planes[0]) if split=='dev' else native_raster(planes[0],image.size[::-1])
                emit(out/label,row['image_id'],code,dict(zip(ids,masks,strict=True)))
            export('stock',z)
            for k in (75,125,150):
                export('gain'+str(k),coarse+k/100*residual)
            export('lower',z+.25)
            export('higher',z-.25)
            other=render(net.heads['lie'],data,net.rgb,432)
            export('split',.5*(z+resize(other,a.size)))
            if i%200==0:
                print(i,round(time.perf_counter()-start,1),flush=True)
        assert i==(705 if split=='dev' else 74)
        for folder in sorted(out.iterdir()):
            meta['arms'][folder.name]=dict(sha256=sha((folder/STOCK).read_bytes()),detections=total)
        meta.update(images=i,seconds=time.perf_counter()-start)
        (out/'export.json').write_bytes(encode(meta))
        print(split,i,total,meta['seconds'],flush=True)
    net.close()


if __name__=='__main__':
    p=arguments()
    p.add_argument('--checkpoint',default='anchor')
    p.add_argument('--size',type=int,default=576)
    run(p.parse_args())
