"""Deployment and fixed test exports for the locked HRSID efficiency study."""
import sys, argparse, json, time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import network,outline
from network import Network,np,torch,digest,read,query_data,old,fast_masks
from pycocotools import mask
import cv2

def checks(a):
    assert __debug__ and digest(a.plan)==a.pin
    spec=read(a.plan)
    assert all(digest(HERE/k)==v for k,v in spec['sources'].items())
    return spec

def assemble(iid,boxes,p,kind):
    if not boxes:return []
    if kind in ('plain','adaptive'):
        return outline.ranking.generate(iid,boxes,p,0,[kind])[kind][0]['coco']
    return outline.sample(iid,boxes,p,0,kind)[0]['coco']

def calibrated(rows,cfg):
    return old.calibrate([dict(r) for r in rows],np.asarray(cfg['calibration']))

class Inference:
    def __init__(self,a,recipe,calibrate):
        self.model=Network(a,recipe['arm'])
        self.recipe=recipe
        self.calibrate=calibrate
        assert self.model.npar==recipe['parameters']
    def __call__(self,gray,iid=0):
        boxes,p=self.model.extract(gray,self.recipe['profile'])
        rows=assemble(iid,boxes,p,self.recipe['geometry'])
        return calibrated(rows,self.recipe) if self.calibrate else rows

def predict(a):
    plan=checks(a)
    cfg=plan['models'][a.name]
    model=Inference(a,cfg,False)
    if a.image:
        img=cv2.imdecode(np.fromfile(a.image,np.uint8),cv2.IMREAD_GRAYSCALE)
        rows=model(img)
        query_data.save(a.out,calibrated(rows,cfg) if a.calibrate else rows)
        return
    files=query_data.roster(a.root,a.work,'test',a.manifest)
    assert len(files)==1962
    data=query_data.Archive(a.root)
    replay=None
    if a.folder:
        import evidence
        assert cfg['profile']=='all'
        src=evidence.check(a.folder,'test',cfg['arm'])
        rec=read(a.query.with_suffix('.json'))
        assert rec['sha256']==digest(a.query) and rec['input']==digest(a.folder/'boxes.json')
        assert rec['source']==digest(HERE/'evidence.py') and rec['input']==cfg['detector_input']
        assert src['meta']['sources']==cfg['detector_sources']
        assert rec['arm']==cfg['arm'] and rec['split']=='test'
        assert list(map(str,files))==list(src['data'])
        replay=src['data'];scores=np.load(a.query)
    a.out.mkdir()
    elapsed=time.perf_counter()
    n=0;diff=[];counts=[];checks_done=0
    verify=set(np.linspace(0,len(files)-1,64).astype(int))
    with (a.out/'raw.jsonl').open('x') as fp,(a.out/'size.jsonl').open('x') as fs:
        for j,(iid,name) in enumerate(files.items()):
            gray=data.image(name)
            if replay is None:
                rows=model(gray,iid)
            else:
                boxes=replay[str(iid)]
                p=scores[n:n+len(boxes)]
                n+=len(boxes)
                if j in verify:
                    live,probs=model.model.extract(gray,'all')
                    assert np.array_equal(live,boxes),(iid,len(boxes),len(live))
                    diff.append(float(np.max(np.abs(probs-p),initial=0)))
                    checks_done+=1
                else:fast_masks.fields_for(model.model.heads,model.model.edge,gray,boxes)
                rows=assemble(iid,boxes,p,cfg['geometry'])
            pair=calibrated(rows,cfg)
            counts.append(len(rows))
            for f,r in ((fp,rows),(fs,pair)):
                assert len(r)<=100
                f.write(json.dumps(dict(image_id=iid,coco=r),allow_nan=False,separators=(',',':'))+'\n')
            if (j+1)%200==0:print(a.name,j+1,round(time.perf_counter()-elapsed,1),flush=True)
    data.close()
    if replay is not None:assert n==len(scores) and checks_done==64 and max(diff)<1e-4
    hashes={k:digest(a.out/(k+'.jsonl')) for k in ('raw','size')}
    query_data.save(a.out/'receipt.json',dict(name=a.name,plan=a.pin,images=len(files),n=sum(counts),
        detector_replay=rec if replay is not None else None,exact_online_box_checks=checks_done,
        max_query_discrepancy=max(diff,default=None),seconds=time.perf_counter()-elapsed,
        weights=model.model.npar,outputs=hashes))
    print('DONE',a.name,checks_done,max(diff,default=None),flush=True)

def setup():
    torch.set_num_threads(1);cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.56)

def parser():
    p=argparse.ArgumentParser()
    for k in ('root','work','bank','night','model','out','folder','query','manifest','plan','image'):
        p.add_argument('--'+k,type=Path,required=k not in ('folder','query','manifest','image'))
    p.add_argument('--calibrate',action='store_true')
    p.add_argument('--pin',required=True)
    p.add_argument('--name')
    return p
if __name__=='__main__':
    setup()
    predict(parser().parse_args())
