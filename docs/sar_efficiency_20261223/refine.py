"""Second round of contour sensitivity on closed full-view candidates only. Validation only."""
from pathlib import Path
import argparse,sys,numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import network,fit,outline,extract
from network import old, read, digest, query_data, fast_masks, torch
import cv2

def main(a):
    torch.set_num_threads(1);cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.50)
    assert a.split=='val' and a.profile=='all'
    record=fit.unpack(a.input)
    rec=record[0]['score']
    assert rec['sha256']==digest(a.query) and rec['input']==digest(a.folder/'boxes.json')
    files=query_data.roster(a.root,a.work,'val')
    det=read(a.folder/'boxes.json')['data']
    assert list(map(str,files))==list(det)
    query=np.load(a.query)
    model=network.Network(a,a.arm)
    data=query_data.Archive(a.root)
    a.out.mkdir()
    alts={kind:[] for kind in outline.KINDS}
    n=0
    for j,(iid,name) in enumerate(files.items(),1):
        boxes=det[str(iid)]
        fast_masks.fields_for(model.heads,model.edge,data.image(name),boxes)
        for k in alts:
            d,x=outline.sample(iid,boxes,query[n:n+len(boxes)],0,k)
            alts[k].append(d)
        n+=len(boxes)
        if j%150==0:print(a.arm,j,flush=True)
    data.close()
    assert n==len(query)
    db,groups=fit.ev.ground_truth(a.root/'annotations/train2017.json','val')
    recipes={}
    for kind,docs in alts.items():
        x=fit.scale_score.evidence(docs)
        y,fold=fit.scale_score.targets(docs,db,groups)
        s=np.zeros(len(x))
        raw=np.array([r['score'] for d in docs for r in d['coco']])
        for j in range(5):
            m=fold==j
            s[m]=fit.expit(x[m]@fit.scale_score.fit(x[~m],y[~m]))
        for post,score,params in [('raw',raw,dict(raw=True)),('prev',s,dict(previous=fit.scale_score.fit(x,y).tolist()))]:
            tag=kind+'_'+post
            pin=fit.scale_score.output(a.out/(tag+'.jsonl'),docs,score)
            recipes[tag]=dict(export=pin,params=params)
    query_data.save(a.out/'training.json',dict(input=record[0],source=digest(Path(__file__)),
        outline=digest(HERE/'outline.py'),methods=recipes))
    print('verified',a.name)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','work','bank','night','model','out','folder','query','input'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--arm',choices=['mono','pair'],required=True)
    a=p.parse_args()
    a.name=a.arm;a.profile='all';a.split='val'
    main(a)
