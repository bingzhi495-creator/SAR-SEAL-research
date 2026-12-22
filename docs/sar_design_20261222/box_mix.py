"""Rank detector mixes on VAL552 bbox AP only, with the final score floor fixed."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from assemble import read,save,digest,collect
from freeze_own import PROFILES
import box_eval

def run(a):
    out=a.work/a.name
    out.mkdir()
    fits=[]
    for idx,w in enumerate(a.ratios):
        weights=list(map(float,w.split(',')))
        assert len(weights)==len(a.sources)
        q=argparse.Namespace(split='val',manifest=None,oracle=False,root=a.root,work=a.work,cut=a.cut,
                    inputs=[a.work/(PROFILES[n][0]+'.json')for n in a.sources],
                    weights=weights,grid=['box'if n=='rf'else 'mask'for n in a.sources])
        proposals,hashes=collect(q)
        f=out/('%d.json'%idx)
        save(f,proposals)
        report=out/('%d_result.json'%idx)
        box_eval.run(argparse.Namespace(gt=a.root/'annotations/train2017.json',boxes=f,out=report))
        m=read(report)
        fits.append(dict(sources=a.sources,ratio=w,cut=a.cut,boxes=sum(map(len,proposals.values())),
                 scores=m['metrics'],inputs=hashes,digest=digest(f)))
    best=max(fits,key=lambda x:x['scores']['AP'])
    save(a.report,dict(split='val',selection='maximum bbox AP on original COCO annotation boxes',
                       candidates=fits,best=best))
    print('chosen',best['ratio'],best['scores'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','root','report'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--cut',type=float,default=.028)
    p.add_argument('--name',required=True)
    p.add_argument('--ratios',nargs='+',required=True)
    p.add_argument('--sources',nargs='+',required=True)
    run(p.parse_args())
