"""Time HRSID validation on fully decoded single images, without test input.

Use the same 72 validation indices as sar_design_20261222/deploy.py. Run with
the GPU interpreter. --scratch must be new. Only the final --out is public.
Model loading, validation replay comparisons and image decoding are untimed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
os.environ.update(HF_HUB_OFFLINE='1',RFDETR_TELEMETRY_ENABLED='false',NO_ALBUMENTATIONS_UPDATE='1')
HERE=Path(__file__).resolve().parent
DOCS=HERE.parent
GAIN=DOCS/'sar_gain_20261223'
OLD=DOCS/'sar_design_20261222'
PLAN=GAIN/'results/locked_plan.json'
PIN='3391da2062bd564d816d20343cb9bc8275c80a6423048493e7a263a898fc0a15'
RF_PIN='ad261f3f9439af72cb1cb6fbe45b5952bf3709e79bb898777761043d4acd320f'
sys.path.insert(0,str(GAIN))
import detect_locked as dl
from detect_locked import digest, read, require

def check(a):
    p=read(PLAN,PIN)
    for path,sha in p['sources'].items():
        require(digest(DOCS/path)==sha,'Wrong source '+path)
    for tag,sha in p['weights'].items():
        model=(a.bank if tag.startswith('deep') else a.night)/tag/'ema.pt'
        require(digest(model)==sha,'Wrong model '+tag)
    require(digest(a.work/'rf/ema.pt')==RF_PIN,'Wrong RF model')
    for name,sha in p['image_zip'].items():
        require(digest(a.root/name)==sha,'Wrong images')
    return p

def save(path,obj):
    with path.open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n')

def worker(a,plan,s):
    data,modules=dl.import_models()
    import torch,cv2
    import numpy as np
    from pycocotools import mask
    import raster,assemble,refined as h
    from raster import ship,fields,boundary
    key=s['name']
    arm=plan['primary']
    require(list(h.NEW[arm])==plan['arms'][arm] and s['variant']=='baseline' and s['shift']==0,'Scoring')
    require(s['grid']==['box' if k=='rf' else 'mask' for k in s['detectors']],'Grids')
    require(len(s['edges'])==1 and s['tta']==4 and s['zoom']==.93,'Recipe')
    if 'rf' in s['detectors']:
        import det_rf_eval as rf
        rf.configure(7231)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.48)
    cv2.setNumThreads(1)
    detectors={}
    counts={}
    def ready(k,m):
        counts[k]=sum(t.numel() for t in m.parameters())
        return m.eval().to('cuda',memory_format=torch.channels_last)
    for tag in s['detectors']:
        if tag=='rf':
            net=rf.RFDetector(a.work/'rf')
            require(net.spec==rf.views('rot4_tile4'),'Wrong RF views')
            counts[tag]=sum(t.numel() for t in net.net.parameters())
            detectors[tag]=lambda im, model=net:model(im).tolist()
        else:
            module=modules[dl.model_info(a,tag)[0]]
            net=ready(tag,dl.load_model(a,tag,module))
            def forward(im,m=net,inf=module.inference):
                views=inf.detect_views(m,im,dl.SIZES,dl.ROTATIONS)
                return inf.fuse(list(views.values()))
            detectors[tag]=forward
    heads=[ready(k,ship.load(a,k)) for k in s['heads']]
    tail=s['edges'][0]
    edge=ready(tail,boundary.load(a.night/tail))
    h.arms=[arm]
    # One full image per call. Prompt microbatches never span images.
    @torch.inference_mode()
    def process(iid,gray):
        views=[]
        for tag,forward in detectors.items():
            rows=forward(gray)
            if tag!='rf':
                for b in rows:
                    b[2]=min(800.,b[2]+1.)
                    b[3]=min(800.,b[3]+1.)
            views.append(rows)
        boxes=assemble.merge(views,s['weights'],s['cut'])
        if not boxes:return boxes,[]
        n=len(boxes)
        h.fields=np.empty((n,2,160,160),np.float16)
        h.geo=np.empty((n,3),np.float32)
        h.quality=np.empty((n,11),np.float32)
        h.native=np.empty((n,2,128,128),np.float16)
        h.orig=np.empty((n,2),np.int64)
        examples=list(fields.examples(gray,boxes,160,s['zoom']))
        for i in range(0,n,32):
            end=min(n,i+32)
            batch=[fields.apply(m,examples[i:end],160,s['tta']) for m in heads]
            h.fields[i:end]=np.mean([t[0] for t in batch],axis=0,dtype=np.float32)
            h.quality[i:end]=np.mean([t[1] for t in batch],axis=0,dtype=np.float32)
            h.geo[i:end]=batch[0][2]
            items=[]
            for j in range(i,end):
                b=boxes[j]
                pos=np.rint((np.asarray(b[:2])+b[2:4])*.5-64).astype(int)
                h.orig[j]=pos
                z=h.geo[j].copy()
                z[:2]-=pos
                items.append((boundary.native(gray,pos),boundary.sample_fields(h.fields[j],z)))
            h.native[i:end]=boundary.predict(edge,items)
        return boxes,h.one((iid,0,boxes))[arm]['coco']

    files=data.roster(a.root,a.work,'val')
    require(len(files)==552 and data.NAMES['val']==plan['validation_names'],'Roster')
    folder=a.bank/('cross' if key=='base_edge' else '')/key
    p=folder/'pred/main_quality.jsonl'
    require(digest(p)==s['validation_output'],'Archived prediction')
    receipt=read(folder/'pred/receipt.json')
    reference=read(folder/'boxes.json',receipt['proposal'])['data']
    with p.open('rb') as f:
        preds={r['image_id']:r['coco'] for r in map(json.loads,f)}
    require(set(files)==set(preds) and set(map(str,files))==set(reference),'Archive order')
    archive=data.Archive(a.root)
    indices=np.linspace(0,len(files)-1,72).astype(int)
    times=[]
    proposals=outputs=matches=identical=same_count=0
    top=[]
    print('READY',key,counts,flush=True)
    try:
        for i,j in enumerate(indices):
            iid,filename=list(files.items())[j]
            gray=archive.image(filename)
            torch.cuda.synchronize()
            start=time.perf_counter()
            boxes,rows=process(iid,gray)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            if i>=8:
                times.append(elapsed)
                proposals+=len(boxes)
                outputs+=len(rows)
                ref=preds[iid]
                matches+=int(boxes==reference[str(iid)])
                identical+=int(rows==ref)
                same_count+=int(len(rows)==len(ref))
                if rows and ref:
                    top.append(float(mask.iou([rows[0]['segmentation']],[ref[0]['segmentation']],[0])[0,0]))
                require(len(rows)<=100 and all(0<=r['score']<=1 for r in rows),'Invalid masks')
            if (i+1)%12==0:print(key,i+1,'of 72',matches,identical,flush=True)
    finally:
        archive.close()
    require(len(times)==64 and top and proposals and outputs,'Incomplete')
    result=dict(name=key,system=s['category'],parameters=counts,total_parameters=sum(counts.values()),
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),warmup=8,images=64,split='val',batch=1,
        primary=arm,proposals=proposals,outputs=outputs,peak_allocated_mib=torch.cuda.max_memory_allocated()//2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()//2**20,
        fps=float(1/np.mean(times)),mean_ms=float(np.mean(times)*1000),median_ms=float(np.median(times)*1000),
        p95_ms=float(np.percentile(times,95)*1000),measured_seconds=float(sum(times)),
        exact_proposals_images=matches,exact_output_images=identical,same_output_count_images=same_count,
        both_nonempty_images=len(top),mean_top_mask_iou_vs_archive=float(np.mean(top)),
        estimated_views_per_image=sum(8 if k=='rf' else 16 for k in detectors),
        head_rotations_per_box=4*len(heads),sample_sha256=hashlib.sha256(indices.astype('<i4').tobytes()).hexdigest())
    print('DONE',key,result,flush=True)
    save(a.scratch/(key+'.json'),result)

def run(a):
    require(__debug__,'Assertions required')
    source=digest(Path(__file__))
    plan=check(a)
    if a.system:
        s,=[s for s in plan['systems'] if s['name']==a.system]
        worker(a,plan,s)
        return
    require(not a.out.exists(),'New output required')
    a.scratch.mkdir(parents=True)
    rows={}
    for s in plan['systems']:
        name=s['name']
        subprocess.run([sys.executable,'-I','-B','-X','utf8','-u',str(Path(__file__).resolve()),
                        *sys.argv[1:],'--system',name],check=True)
        rows[name]=read(a.scratch/(name+'.json'))
    for k in ('sample_sha256','gpu','torch','images','warmup','batch'):
        require(len({v[k] for v in rows.values()})==1,'Benchmark mismatch')
    require(check(a)==plan and digest(Path(__file__))==source,'Changed inputs')
    doc=dict(plan_sha256=PIN,source_sha256=source,rf_weights_sha256=RF_PIN,systems=rows,
             split='val',primary='main_quality',batch=1,warmup=8,images=64,roster=plan['validation_names'],
             sample='Sorted HRSID validation roster, 72 equally spaced indices rounded down. Discard first 8.',
             timing='One serial run per model with CUDA synchronization before and after each decoded 800x800 image. FPS equals 64 divided by total measured seconds.',
             includes='All detectors online including RF when applicable, all views, box fusion, dual-grid heads, native refinement, ranking, mask NMS and COCO RLE.',
             excludes='Network loading, JPEG decoding, disk output, archive comparisons and evaluation.',
             scope='Prompt batches of at most 32 are confined to one image. Offline AP inference batched across images. Exact output agreement is checked separately. Peak reserved memory includes warmup and the model allocator cache.')
    save(a.out,doc)
    print('VERIFIED',digest(a.out),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('work','root','night','bank','scratch','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--system')
    run(p.parse_args())
