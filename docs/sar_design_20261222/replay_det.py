"""Before freezing, compare joint detection to independently run validation pipelines."""
from pathlib import Path
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from deploy import prepare,combine,torch,np,roster,read,save,Archive

@torch.inference_mode()
def run(a):
    keys=list(roster(a.root,a.work,'val').items())
    db=Archive(a.root)
    models,_=prepare(a.work,['scale','rf'])
    stored={'scale':read(a.work/'scale/multi.json'),'rf':read(a.work/'rf/val.json')}
    grouped=[read(a.work/n/'boxes.json') for n in ('val_scale','val_hybrid')]
    stats={k:0. for k in ['scale','rf','val_scale','val_hybrid']}
    def compare(name,x,y):
        assert len(x)==len(y),(name,len(x),len(y))
        if x:stats[name]=max(stats[name],float(np.abs(np.asarray(x)-np.asarray(y)).max()))
    for i in np.linspace(0,len(keys)-1,10).astype(int):
        iid,fn=keys[i]
        img=db.image(fn)
        fresh={k:m(img) for k,m in models.items()}
        for k in fresh:compare(k,fresh[k],stored[k][str(iid)])
        for n,row,s in zip(('val_scale','val_hybrid'),grouped,[['scale'],['scale','rf']]):
            spec={**row['meta'],'sources':s}
            compare(n,combine(spec,fresh),row['data'][str(iid)])
    db.close()
    print(stats)
    assert max(stats.values())<1e-4
    save(a.out,dict(split='val',images=10,max_abs_xyxy_score=stats,matching_counts=True))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','root','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
