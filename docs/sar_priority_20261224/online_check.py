"""Compare online to archived inference on a small output-stratified test sample."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from predictor import RES,F,digest,read,save,Predictor,v,verify,parser
from study import ev
from pycocotools import mask as mu
def run(a):
    v.deploy.setup()
    orig=verify(RES/'selection.json',a.pin)
    lock=read(RES/'followup.json');sr=read(RES/'second0.json')
    assert digest(RES/'followup.json')==sr['selection'] and lock['previous']==a.pin
    a.pin=orig['plan'];a.plan=F/'results/plan.json'
    plan=v.deploy.checks(a)
    names=v.roster(a.root,a.work,'test',a.manifest)
    archive=v.Archive(a.root)
    def cached(k):
        path=a.run/'additional0'/(k+'.jsonl')
        assert digest(path)==sr['hashes'][k]
        return ev.document(path)
    prior=cached('ref');updated=cached('extra')
    chosen=[next(iter(names)),max(prior,key=lambda i:len(prior[i])),
        max(updated,key=lambda i:sum(int(mu.area(r['segmentation'])) for r in updated[i] if r['score']>=.30)),
        max(updated,key=lambda i:len(updated[i])-len(prior[i]))]
    keys=list(dict.fromkeys(chosen))
    report={}
    for k in ['ref','extra','full','speed','native']:
        cfg=lock['runs'][k]
        net=Predictor(a,cfg,plan['models'][cfg['arm']])
        dest=cached(k);matches=0;max_error=0.;tot=0
        for i in keys:
            rows=net(archive.image(names[i]),i)
            old=dest[i]
            assert len(old)==len(rows)
            tot+=len(rows)
            for x,y in zip(old,rows):
                matches+=int(x['segmentation']==y['segmentation'])
                max_error=max(max_error,abs(x['score']-y['score']))
        report[k]=dict(masks=tot,matched=matches,largest_score_delta=max_error)
        print(k,report[k],flush=True)
    archive.close()
    save(a.out,dict(source=digest(Path(__file__)),predictor=digest(HERE/'predictor.py'),
        selection=sr['selection'],images=len(keys),results=report))
if __name__=='__main__':
    p=parser();p.add_argument('--pin',required=True);p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
