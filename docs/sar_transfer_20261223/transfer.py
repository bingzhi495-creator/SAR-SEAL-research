"""Frozen SAR network domain-transfer inference. Input rosters have no instance labels."""
from pathlib import Path
import sys, argparse, json, time, hashlib
from contextlib import ExitStack
import numpy as np, cv2
from pycocotools import mask
HERE=Path(__file__).resolve().parent
EFF=HERE.parent/'sar_efficiency_20261223'
sys.path[:0]=[str(HERE),str(EFF)]
import deploy
from deploy import torch,read,digest,query_data
MODES={'unit':(1.,False),'small':(.65,False),'zoom':(1.40,False),'contrast':(1.,True),'smallcon':(.65,True)}
PLAN='7e6fe8e9e1001aefae30929284564d92c7c0059b001cef930c38d2615b7ca0c7'

def transform(img,mode):
    scale,norm=MODES[mode]
    h,w=img.shape
    scale=min(scale,800/max(h,w))
    hh,ww=round(h*scale),round(w*scale)
    if norm:
        low,high=np.percentile(img,[5,99.85])
        img=np.rint((img.astype('f')-low)*(240./max(24.,high-low))+6).clip(0,255).astype('u1')
    x=cv2.resize(img,(ww,hh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR) if (hh,ww)!=(h,w) else img
    canvas=np.zeros((800,800),'u1')
    i,j=(800-hh)//2,(800-ww)//2
    canvas[i:i+hh,j:j+ww]=x
    return canvas,(i,j,hh,ww,h,w)

def restore(rows,info):
    i,j,hh,ww,h,w=info
    result=[];survived=[]
    for k,r in enumerate(rows):
        seg=mask.decode(r['segmentation'])[i:i+hh,j:j+ww]
        if (h,w)!=(hh,ww):
            seg=(cv2.resize(seg.astype('f'),(w,h),interpolation=cv2.INTER_LINEAR)>=.50).astype('u1')
        if not seg.any():continue
        m=mask.encode(np.asfortranarray(seg))
        m['counts']=m['counts'].decode('ascii')
        result.append(dict(r,segmentation=m));survived.append(k)
    return result,survived

def paths(a):
    folder=a.local/a.domain
    roster=folder/(a.split+'_images.json')
    return folder,roster

def main(a):
    deploy.setup()
    a.plan=EFF/'results/plan.json';a.pin=PLAN
    cfg=deploy.checks(a)['models'][a.profile]
    folder,roster=paths(a)
    files=read(roster)
    assert len(files)==len(set(r['id'] for r in files)) and all('segmentation' not in r for r in files)
    if a.split=='test':
        assert digest(a.lock)==a.lock_sha
        lock=read(a.lock)
        assert lock['sources']['transfer.py']==digest(Path(__file__)) and digest(roster)==lock['roster'][a.domain]
        assert sorted(a.modes)==sorted(lock['runs'][a.domain][a.profile])
    model=deploy.Inference(a,cfg,False)
    a.out.mkdir()
    keys=[m+'_'+post for m in a.modes for post in ['raw','cal']]
    times={m:[] for m in a.modes}
    pixels=hashlib.sha256()
    with ExitStack() as stack:
        streams={k:stack.enter_context((a.out/(k+'.jsonl')).open('x',encoding='utf8')) for k in keys}
        for index,r in enumerate(files):
            name=r['file_name']
            assert Path(name).name==name
            jpg=(folder/'images'/name).read_bytes()
            pixels.update(hashlib.sha256(jpg).digest())
            img=cv2.imdecode(np.frombuffer(jpg,'u1'),cv2.IMREAD_GRAYSCALE)
            assert img.shape==(r['height'],r['width'])
            for mode in a.modes:
                torch.cuda.synchronize();start=time.perf_counter()
                canvas,info=transform(img,mode)
                rows=model(canvas,r['id'])
                # Calibrate in the network coordinate frame, then map back to native pixels.
                mapped,keep=restore(rows,info)
                calibrated=deploy.calibrated(rows,cfg)
                cal_by_key={id(row['segmentation']):row['score'] for row in calibrated}
                assert len(cal_by_key)==len(rows)
                cal_mapped=[dict(v,score=float(cal_by_key[id(rows[k]['segmentation'])])) for k,v in zip(keep,mapped)]
                cal_mapped.sort(key=lambda v:-v['score'])
                torch.cuda.synchronize()
                times[mode].append(time.perf_counter()-start)
                for post,obs in [('raw',mapped),('cal',cal_mapped)]:
                    assert len(obs)<=100 and all(z['segmentation']['size']==list(img.shape) for z in obs)
                    streams[mode+'_'+post].write(json.dumps(dict(image_id=r['id'],coco=obs),allow_nan=False,separators=(',',':'))+'\n')
            if (index+1)%40==0:print(a.domain,a.profile,index+1,round(sum(map(sum,times.values())),1),flush=True)
    report=dict(profile=a.profile,domain=a.domain,split=a.split,images=len(files),source=digest(Path(__file__)),network=PLAN,
        roster=digest(roster),jpg=pixels.hexdigest(),params=model.model.npar,locked=a.lock_sha,
        seconds={k:sum(x) for k,x in times.items()},outputs={k:digest(a.out/(k+'.jsonl')) for k in keys})
    query_data.save(a.out/'receipt.json',report)
    print('DONE',a.domain,a.profile,report['seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('work','bank','night','model','local','root','out','lock'):p.add_argument('--'+name,type=Path,required=name!='lock')
    p.add_argument('--profile',choices=['pair','mono','dual2','native'],required=True)
    p.add_argument('--domain',choices=['ssdd','rsdd'],required=True)
    p.add_argument('--split',choices=['dev','test'],required=True)
    p.add_argument('--modes',nargs='+',choices=MODES,required=True)
    p.add_argument('--lock_sha')
    main(p.parse_args())
