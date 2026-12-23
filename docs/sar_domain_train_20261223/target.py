"""Swap the trainable SAR branches into a pinned network. Image-only inference."""
from pathlib import Path
import sys, argparse, json, time, hashlib
from contextlib import ExitStack
import numpy as np, cv2
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'sar_transfer_20261223')]
import transfer as t
from transfer import deploy, torch, read, digest, query_data

def run(a):
    deploy.setup()
    a.plan=t.EFF/'results/plan.json'
    a.pin=t.PLAN
    cfg=deploy.checks(a)['models'][a.profile]
    model=deploy.Inference(a,cfg,False)
    folder=a.local/a.domain
    roster=folder/(a.split+'_images.json')
    files=read(roster)
    assert len(files)==len({r['id'] for r in files}) and all('segmentation' not in r for r in files)
    supplied={}
    for branch,network,field in [('det',model.model.detectors[0],'sha256'),('mask',model.model.heads[0],'weights')]:
        if a.variant not in (branch,'both'):continue
        exp=a.local/('fit_'+a.domain+a.suffix+'_'+branch)
        train=read(exp/'train.json')
        weight=exp/'ema.pt'
        key=train[field]
        assert digest(weight)==key and key!=train['init']
        assert train.get('train',train.get('samples',{}).get('sha256'))==digest(folder/'train.json')
        state=torch.load(weight,map_location='cpu',weights_only=True)
        network.load_state_dict(state,strict=True)
        assert not network.training
        supplied[branch]=dict(receipt=digest(exp/'train.json'),weights=key,init=train['init'])
    a.out.mkdir()
    times=[];pixels=hashlib.sha256()
    with ExitStack() as stack:
        streams={k:stack.enter_context((a.out/(k+'.jsonl')).open('x',encoding='utf8')) for k in ['raw','cal']}
        for index,r in enumerate(files):
            name=r['file_name']
            assert Path(name).name==name
            jpg=(folder/'images'/name).read_bytes()
            pixels.update(hashlib.sha256(jpg).digest())
            img=cv2.imdecode(np.frombuffer(jpg,'u1'),cv2.IMREAD_GRAYSCALE)
            assert img.shape==(r['height'],r['width'])
            if index==0:
                for _ in range(4):model(t.transform(img,'unit')[0],r['id'])
            torch.cuda.synchronize()
            start=time.perf_counter()
            canvas,info=t.transform(img,'unit')
            rows=model(canvas,r['id'])
            mapped,keep=t.restore(rows,info)
            cal=deploy.calibrated(rows,cfg)
            by_key={id(x['segmentation']):x['score'] for x in cal}
            assert len(rows)==len(by_key)
            calibrated=[dict(v,score=float(by_key[id(rows[k]['segmentation'])])) for k,v in zip(keep,mapped)]
            calibrated.sort(key=lambda v:-v['score'])
            torch.cuda.synchronize()
            times.append(time.perf_counter()-start)
            for tag,obs in [('raw',mapped),('cal',calibrated)]:
                assert len(obs)<=100 and all(z['segmentation']['size']==list(img.shape) for z in obs)
                streams[tag].write(json.dumps(dict(image_id=r['id'],coco=obs),allow_nan=False,separators=(',',':'))+'\n')
            if (index+1)%100==0:print(a.domain,a.profile,a.variant,index+1,round(sum(times),1),flush=True)
    report=dict(profile=a.profile,domain=a.domain,split=a.split,images=len(files),source=digest(Path(__file__)),
        loader=digest(Path(t.__file__)),network=a.pin,roster=digest(roster),jpg=pixels.hexdigest(),
        params=model.model.npar,variant=a.variant,supplied=supplied,seconds=sum(times),fps=len(times)/sum(times),
        median_ms=float(np.median(times)*1000),p95_ms=float(np.quantile(times,.95)*1000),warmup=4,
        device=torch.cuda.get_device_name(),outputs={k:digest(a.out/(k+'.jsonl')) for k in streams})
    query_data.save(a.out/'receipt.json',report)
    print('DONE',a.domain,a.profile,a.variant,round(report['fps'],3),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('root','night','work','bank','model','out','local'):parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--domain',choices=['ssdd','rsdd'],required=True)
    parser.add_argument('--profile',choices=['native','mono'],default='native')
    parser.add_argument('--split',choices=['val','test'],required=True)
    parser.add_argument('--suffix',default='')
    parser.add_argument('--variant',choices=['det','mask','both','none'],required=True)
    run(parser.parse_args())
