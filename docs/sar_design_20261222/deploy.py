"""Image-only detector forward and single-image full-system timing. No test labels."""
from pathlib import Path
import argparse,time,sys
import torch
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crops import Archive,roster,save,read,digest,NAMES
import assemble,decide as d,refined as h,fields,native,phase
from det_cnn_predict import predict as cnn
from det_cnn import load_detector
import scale_net

def prepare(work,models):
    if 'rf' in models:
        import det_rf_eval as rf
        rf.configure(7231)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.48)
    cv2.setNumThreads(1)
    result={};params={}
    def ready(model,name):
        params[name]=sum(p.numel()for p in model.parameters())
        return model.eval().to(device='cuda',memory_format=torch.channels_last)
    for k in models:
        if k=='rf':
            model=rf.RFDetector(work/'rf')
            result[k]=lambda img,m=model:m(img).tolist()
            params[k]=sum(p.numel()for p in model.net.parameters())
        elif k in ('cnn','scale','cnn1','scale1','cnn4','scale4'):
            model=load_detector(work/'cnn')if k.startswith('cnn')else scale_net.load(work)
            model=ready(model,k)
            profile='single'if k.endswith('1')else 'r4' if k.endswith('4')else 'multi'
            result[k]=lambda img,m=model,p=profile:cnn(m,img,profile=p)
        else:raise ValueError(k)
    return result,params

def combine(cfg,raw):
    views=[]
    for name in cfg['sources']:
        v=[]
        for x,y,X,Y,s in raw[name]:
            if name!='rf':
                X=min(800.,X+1)
                Y=min(800.,Y+1)
            v.append([x,y,X,Y,s])
        views.append(v)
    return assemble.merge(views,cfg['weights'],cfg['cut'])

@torch.inference_mode()
def bench(a):
    cfg=read(a.config)
    design=cfg['systems'][a.name]
    det,counts=prepare(a.work,design['sources'])
    files=roster(a.root,a.work,'val')
    db=Archive(a.root)
    net=phase.newnet(a.work,'dual1').to(device='cuda',memory_format=torch.channels_last)
    counts['dual']=sum(p.numel()for p in net.parameters())
    extra=design['decoder']=='refined'
    if extra:
        correction=native.load(a.work).to(device='cuda',memory_format=torch.channels_last)
        counts['residual']=sum(p.numel()for p in correction.parameters())
    name=design['primary']
    def once(im):
        raw={k:f(im) for k,f in det.items()}
        boxes=combine(design,raw)
        if not boxes:return 0,0
        items=list(fields.examples(im,boxes,design['size'],design['zoom']))
        parts=[fields.apply(net,items[i:i+32],design['size'],design['tta'])for i in range(0,len(items),32)]
        p,q,g=[np.concatenate(x)for x in zip(*parts)]
        if extra:
            origins=[];tiles=[]
            for j,b in enumerate(boxes):
                pos=np.rint((np.asarray(b[:2])+b[2:4])*.5-64).astype(int)
                origins.append(pos)
                z=g[j].copy()
                z[:2]-=pos
                tiles.append((native.native(im,pos),native.sample_fields(p[j],z)))
            h.native=np.concatenate([native.predict(correction,tiles[i:i+24])for i in range(0,len(tiles),24)])
            h.orig=np.asarray(origins)
            h.arms=[name];h.fields=p;h.quality=q;h.geo=g
            rows=h.one((0,0,boxes))
        else:
            d.names=[name];d.caches=[(p,q,g)]
            rows=d.one((0,0,boxes))
        return len(boxes),len(rows[name]['coco'])
    times=[];proposals=[];outputs=[]
    # Deterministic sample spaced throughout the entire validation roster.
    keys=list(files.values())
    ids=np.linspace(0,len(keys)-1,72).astype(int)
    for i,j in enumerate(ids):
        im=db.image(keys[j])
        torch.cuda.synchronize()
        start=time.perf_counter()
        n,k=once(im)
        torch.cuda.synchronize()
        duration=time.perf_counter()-start
        if i>=8:
            times.append(duration);proposals.append(n);outputs.append(k)
    db.close()
    data=dict(system=a.name,primary=name,parameters=counts,total_parameters=sum(counts.values()),
              gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),warmup=8,images=64,split='val',batch=1,
              excludes='JPEG decode, checkpoint load, persistence, other ablation arms',
              includes='decoded image through detections, prompts and refinement, ranking, NMS and COCO RLE',
              fps=float(1./np.mean(times)),mean_ms=float(np.mean(times)*1000),
              median_ms=float(np.median(times)*1000),p95_ms=float(np.percentile(times,95)*1000),
              proposals=sum(proposals),outputs=sum(outputs),peak_mib=torch.cuda.max_memory_reserved()//2**20)
    save(a.out,data)
    print(data)

@torch.inference_mode()
def detect(a):
    keys=list(dict.fromkeys(n for row in read(a.config)['systems'].values() for n in row['sources']))
    models,counts=prepare(a.work,keys)
    images=roster(a.root,a.work,a.split,a.manifest)
    db=Archive(a.root)
    out=a.out
    out.mkdir()
    result={k:{} for k in keys}
    start=time.perf_counter()
    for i,(iid,f)in enumerate(images.items(),1):
        gray=db.image(f)
        for k,model in models.items():
            b=model(gray)
            assert len(b)<=100 and all(len(x)==5 and np.isfinite(x).all() for x in b)
            result[k][str(iid)]=b
        if i%100==0:print(i,round(time.perf_counter()-start,2),flush=True)
    db.close()
    elapsed=time.perf_counter()-start
    receipts={}
    for k in result:
        f=out/(k+'.json')
        save(f,result[k])
        receipts[k]=dict(sha256=digest(f),count=sum(map(len,result[k].values())))
    save(out/'detected.json',dict(split=a.split,roster=NAMES[a.split],images=len(images),settings=digest(a.config),
         seconds=elapsed,params=counts,results=receipts))
    print('completed',elapsed,len(images))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['detect','bench'])
    for k in ('work','root','out','config'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--name')
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--manifest',type=Path)
    a=p.parse_args()
    (bench if a.mode=='bench'else detect)(a)
