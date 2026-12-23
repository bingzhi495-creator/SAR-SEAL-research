"""Hold trained features fixed. Change only local edge mixing and query score."""
from pathlib import Path
from contextlib import ExitStack
import sys, argparse, json, hashlib
import cv2, numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import target
from target import deploy,t,torch,read,digest,query_data
CHOICES=('reference','no_query','no_edge','no_edge_query')

def main(a):
    deploy.setup()
    a.pin=t.PLAN
    a.plan=t.EFF/'results/plan.json'
    cfg=deploy.checks(a)['models']['native']
    net=deploy.Inference(a,cfg,False).model
    source=read(a.local/(a.domain+'_'+a.split+'_both')/'receipt.json')
    for k,module in [('det',net.detectors[0]),('mask',net.heads[0])]:
        f=a.local/('fit_'+a.domain+'_'+k)/'ema.pt'
        assert digest(f)==source['supplied'][k]['weights']
        module.load_state_dict(torch.load(f,map_location='cpu',weights_only=True),strict=True)
    names=CHOICES
    if a.split=='test':
        spec=read(HERE/'results'/('branches_'+a.domain+'_val.json'))
        assert spec['gpu']==digest(Path(__file__)) and spec['protocol']==digest(HERE/'ADDITIONAL.md')
        if not spec['confirm']:
            print('Below confirmation threshold')
            return
        names=('reference',spec['best'])
    h=deploy.outline.ranking.h
    original=h.GEOM['main']
    assert original==(.65,.7,.42,.55) and cfg['geometry']=='plain'
    folder=a.local/a.domain
    files=folder/(a.split+'_images.json')
    assert digest(files)==source['roster']
    a.out.mkdir()
    chain=hashlib.sha256()
    with ExitStack() as stack:
        fp={key:stack.enter_context((a.out/(key+'.jsonl')).open('x',encoding='utf8')) for key in names}
        for r in read(files):
            iid=r['id']
            blob=(folder/'images'/r['file_name']).read_bytes()
            chain.update(hashlib.sha256(blob).digest())
            image=cv2.imdecode(np.frombuffer(blob,'u1'),0)
            gray,info=t.transform(image,'unit')
            boxes,probs=net.extract(gray,cfg['profile'])
            for key in names:
                h.GEOM['main']=(0.,0.,.42,.55) if 'edge' in key else original
                p=np.array([v[4] for v in boxes]) if 'query' in key else probs
                try:rows=deploy.assemble(iid,boxes,p,cfg['geometry'])
                finally:h.GEOM['main']=original
                result,_=t.restore(deploy.calibrated(rows,cfg),info)
                fp[key].write(json.dumps(dict(image_id=iid,coco=result),allow_nan=False,separators=(',',':'))+'\n')
    assert chain.hexdigest()==source['jpg']
    outputs={k:digest(a.out/(k+'.jsonl')) for k in names}
    query_data.save(a.out/'receipt.json',dict(domain=a.domain,split=a.split,gpu=digest(Path(__file__)),
        jpg=source['jpg'],weights=source['supplied'],outputs=outputs))
    print('DONE',a.domain,a.split,names,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','night','work','bank','model','local','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--domain',choices=['ssdd','rsdd'],required=True)
    p.add_argument('--split',choices=['val','test'],required=True)
    main(p.parse_args())
