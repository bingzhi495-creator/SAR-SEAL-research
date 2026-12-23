"""Factorial SSDD validation, consuming only the split image roster and trained weights."""
import sys,argparse,time,json,hashlib
from pathlib import Path
from contextlib import ExitStack
import cv2,torch,numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_transfer_20261223'))
import transfer as t
from transfer import deploy,read,digest,query_data
from network import fast_masks,fast_detector,query_net
from copy import deepcopy

def branch(a,key,name,module):
    prev=key=='base'
    folder=a.previous/('fit_ssdd_'+name) if prev else a.cache/key
    w=folder/'ema.pt'
    tr=read(folder/'train.json')
    assert tr['seed']==(9201 if name=='det' else 9513)
    assert tr['steps']==(2200 if name=='det' else 1800)
    assert (tr['train'] if name=='det' else tr['samples']['sha256'])==digest(a.dataset/'train.json')
    pin=digest(w)
    assert pin==tr.get('sha256',tr.get('weights'))
    if not prev:
        rep=read(folder/('completion.json' if name=='mask' else 'sampling.json'))
        assert rep['weights']==pin and rep['history']==digest(folder/'train.json')
    net=deepcopy(module)
    net.load_state_dict(torch.load(w,map_location='cpu',weights_only=True))
    return net.eval(),pin

@torch.inference_mode()
def run(a):
    deploy.setup()
    a.plan=t.EFF/'results/plan.json';a.pin=t.PLAN
    cfg=deploy.checks(a)['models']['native']
    model=deploy.Inference(a,cfg,False).model
    pin={};det={};head={}
    pairs=[tuple(x.split('_')) for x in a.methods]
    if a.split=='test':
        assert digest(a.lock)==a.sha
        assert read(a.lock)['ssdd']==a.methods
    for d,m in pairs:
        if d not in det:det[d],pin[d+'_det']=branch(a,d,'det',model.detectors[0])
        if m not in head:head[m],pin[m+'_mask']=branch(a,m,'mask',model.heads[0])
    roster=a.dataset/(a.split+'_images.json')
    files=read(roster)
    assert all('segmentation' not in r for r in files)
    assert len(files)==(160 if a.split=='val' else 232)
    a.out.mkdir()
    start=time.perf_counter();grays=hashlib.sha256();tally=[]
    with ExitStack() as ctx:
        fp={key:ctx.enter_context((a.out/(key+'.jsonl')).open('x')) for key in a.methods}
        for j,row in enumerate(files):
            iid=row['id']
            raw=(a.dataset/'images'/row['file_name']).read_bytes()
            grays.update(hashlib.sha256(raw).digest())
            gray=cv2.imdecode(np.frombuffer(raw,'u1'),0)
            assert gray.shape==(row['height'],row['width'])
            tic=time.perf_counter()
            canvas,info=t.transform(gray,'unit')
            for d,net in det.items():
                boxes=fast_detector.boxes_for([net],canvas,'native')
                if boxes:
                    x={k:torch.from_numpy(v).to('cuda') for k,v in zip(('image','geom','neighbors','relation','valid'),
                            query_data.features(canvas,np.array(boxes,'f')))}
                    p=np.mean([query_net.infer(q,x) for q in model.rank],axis=0)
                for m,segment in head.items():
                    if (d,m) not in pairs:continue
                    cal=[]
                    if boxes:
                        fast_masks.fields_for([segment],model.edge,canvas,boxes)
                        rows=deploy.assemble(iid,boxes,p,cfg['geometry'])
                        mapped,kept=t.restore(rows,info)
                        scores={id(v['segmentation']):v['score'] for v in deploy.calibrated(rows,cfg)}
                        cal=[dict(v,score=scores[id(rows[k]['segmentation'])]) for v,k in zip(mapped,kept)]
                        cal.sort(key=lambda v:-v['score'])
                    fp[d+'_'+m].write(json.dumps(dict(image_id=iid,coco=cal),allow_nan=False,separators=(',',':'))+'\n')
            torch.cuda.synchronize();tally.append(time.perf_counter()-tic)
            if (j+1)%40==0:print(j+1,round(sum(tally),1),flush=True)
    audit=read(HERE.parent/'sar_domain_train_20261223/results/split_ssdd.json')['splits'][a.split]
    assert digest(roster)==audit['roster'] and grays.hexdigest()==audit['jpg']
    outputs={k:digest(a.out/(k+'.jsonl')) for k in a.methods}
    rec=dict(split=a.split,parameters=model.npar,weights=pin,network=t.PLAN,outputs=outputs,
        roster=digest(roster),jpg=grays.hexdigest(),images=len(files),source=digest(Path(__file__)),
        elapsed=time.perf_counter()-start,combined_seconds_after_four=sum(tally[4:]),methods=a.methods)
    query_data.save(a.out/'receipt.json',rec)
    print('DONE',len(files),len(pairs),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','work','night','model','bank','dataset','cache','previous','out','lock'):
        p.add_argument('--'+k,type=Path,required=k!='lock')
    p.add_argument('--sha')
    p.add_argument('--methods',nargs='+',default=[x+'_'+y for x in ('base','weak','clutter','both') for y in ('base','fill')])
    p.add_argument('--split',choices=('val','test'),required=True)
    run(p.parse_args())
