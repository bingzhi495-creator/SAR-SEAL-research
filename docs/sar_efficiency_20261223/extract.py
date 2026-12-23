"""Prepare inputs for calibration. Detector replay optional for full-view model; always recompute online segmentation."""
from pathlib import Path
import sys,argparse,time
import numpy as np
import cv2,torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import network, evidence, ranking
from network import old, read, digest, query_data, fast_masks

def main(a):
    torch.set_num_threads(1);cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.5)
    assert __debug__ and a.profile in ('all','native','dual2')
    if a.split=='test':
        assert digest(a.plan)==a.pin
        spec=read(a.plan)
        assert all(digest(HERE/k)==v for k,v in spec['sources'].items())
        assert a.name in spec['models']
        cfg=spec['models'][a.name]
        assert (a.arm,a.profile)==(cfg['arm'],cfg['profile'])
    assert not a.out.exists() and not a.out.with_suffix('.json').exists()
    model=network.Network(a,a.arm)
    files=query_data.roster(a.root,a.work,a.split,a.manifest)
    data=query_data.Archive(a.root)
    src=None
    if a.folder:
        assert a.profile=='all'
        src=evidence.check(a.folder,a.split,a.arm)
        rec=read(a.query.with_suffix('.json'))
        assert digest(a.query)==rec['sha256'] and digest(a.folder/'boxes.json')==rec['input']
        assert rec['source']==digest(HERE/'evidence.py') and rec['arm']==a.arm and rec['split']==a.split
        assert list(src['data'])==list(map(str,files))
        probs=np.load(a.query)
    start=time.perf_counter();n=0
    import pickle
    with a.out.open('xb') as stream:
        for j,(iid,file) in enumerate(files.items(),1):
            gray=data.image(file)
            if src:
                boxes=src['data'][str(iid)];p=probs[n:n+len(boxes)]
                fast_masks.fields_for(model.heads,model.edge,gray,boxes)
            else:boxes,p=model.extract(gray,a.profile)
            n+=len(boxes)
            geoms=ranking.GEOM if a.split=='val' else [cfg['geometry']]
            batch=ranking.generate(iid,boxes,p,0,geoms)
            pickle.dump(batch,stream,protocol=4)
            if j%100==0:print(a.name,j,n,round(time.perf_counter()-start,1),flush=True)
    data.close()
    if src:assert n==len(probs)
    receipt=dict(images=j,candidates=n,name=a.name,arm=a.arm,profile=a.profile,split=a.split,
        parameters=model.npar,source=digest(Path(__file__)),seconds=time.perf_counter()-start,sha256=digest(a.out),
        score=rec if src else None,plan=a.pin,version=str(torch.__version__))
    query_data.save(a.out.with_suffix('.json'),receipt)
    print('DONE',a.name,j,n,receipt['seconds'],flush=True)

def parse():
    p=argparse.ArgumentParser()
    for k in ('root','work','bank','night','model','out','folder','query','manifest','plan'):
        p.add_argument('--'+k,type=Path,required=k not in ('folder','query','manifest','plan'))
    for k in ('arm','name','split','profile','pin'):p.add_argument('--'+k,required=k!='pin')
    return p.parse_args()
if __name__=='__main__':main(parse())
