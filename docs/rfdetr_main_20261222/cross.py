"""Check a fixed two-head model with and without layer-2 offset interventions."""
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from integrate import IntegratedRFDETR, torch, load, modules, parser, images, sha, encode, STOCK
from heads_inside import codebook, emit, choices, native_raster
from raster import _raster


@torch.no_grad()
def run(a):
    detector,prep=load(a)
    ops=modules(a.source)
    root=a.work/str(a.seed)
    nets={'direct':None, 'plain':'offset/a2-plainO', 'ps':'offset/a2-psO'}
    for split in ['dev','rsdd']:
        out=root/'cross'/split
        out.mkdir(parents=True)
        t=time.perf_counter()
        report=dict(seed=a.seed,split=split,arms={},offsets=nets)
        for tag,up in nets.items():
            net=IntegratedRFDETR(detector,ops,root,up,'lie','plain',.5)
            # Capture the two existing outputs before blending. Only the scores
            # are interpolated for different alphas, leaving all 164 masks intact.
            saved={}
            def tap_cls(mod,args,out):
                saved['p']=out[-1].sigmoid().reshape(164,2)
            def tap_q(mod,args,out):
                saved['q']=out.sigmoid().reshape(164)
            h=detector.class_embed.register_forward_hook(tap_cls)
            hq=net.heads['Q-plain'].register_forward_hook(tap_q)
            for i,(row,im) in enumerate(images(a,split),1):
                saved.clear()
                pred=net(prep(im))
                probs=choices(saved['p'],{'plain':saved['q']},[.5,.65,.8])
                assert torch.equal(pred['probabilities'][0],probs['plain50'])
                codes={tag+'_'+key:codebook(p) for key,p in probs.items() if key!='orig'}
                ids=sorted(set(q for c in codes.values() for q in c[0]))
                planes=pred['pred_masks'][0,ids]
                encoded=_raster(planes) if split=='dev' else native_raster(planes,im.size[::-1])
                rles=dict(zip(ids,encoded,strict=True))
                for key,code in codes.items():
                    if i==1:
                        (out/key).mkdir()
                        report['arms'][key]=dict(detections=0)
                    emit(out/key,row['image_id'],code,rles)
                    report['arms'][key]['detections']+=len(code[0])
                if i==1 or i%200==0:
                    print(split,tag,i,round(time.perf_counter()-t,1),flush=True)
            assert i=={'dev':705,'rsdd':74}[split]
            h.remove()
            hq.remove()
            net.close()
            del net
        report.update(images=i,seconds=time.perf_counter()-t)
        for key,v in report['arms'].items():
            v['sha256']=sha((out/key/STOCK).read_bytes())
        (out/'export.json').write_bytes(encode(report))
        print(split,i,len(report['arms']),report['seconds'],flush=True)


if __name__=='__main__':
    p=parser()
    p.add_argument('--source',required=True,type=Path)
    run(p.parse_args())
