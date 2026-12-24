"""Check the two deployment conversions on all 552 validation images before interpreting timing."""
import sys,json,hashlib,contextlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
R=HERE/'results'
KEYS=('bucket','diagonal')

def generate():
    from deployment import Deploy,torch,v,read,digest,save
    from timing_base import args
    a=args().parse_args()
    dep=Deploy(a,list(KEYS))
    doc=read(R/'val_pred.json')
    ref=a.private/'val/dw.jsonl'
    assert digest(ref)==doc['hashes']['dw']
    assert digest(HERE/'deployment.py')==read(R/'compare.json')['source']
    arc=v.Archive(a.root);names=v.roster(a.root,a.work,'val',a.manifest)
    assert len(names)==doc['images']
    sha=hashlib.sha256();p={k:a.private/(k+'_val.jsonl') for k in KEYS}
    with torch.inference_mode(),contextlib.ExitStack() as s:
        dep.prime()
        sinks={k:s.enter_context(f.open('x')) for k,f in p.items()}
        net=dep.net
        for j,(i,name) in enumerate(names.items()):
            g=arc.image(name);sha.update(g.tobytes())
            boxes,q=net.candidates(g,'dual2')
            for k in KEYS:
                prev=net.graphs['dw']
                try:
                    net.graphs['dw']=dep.alt[k]
                    import copy
                    rows,_=net.segment(g,i,copy.deepcopy(boxes),q.copy(),'dw')
                finally:net.graphs['dw']=prev
                sinks[k].write(json.dumps(dict(image_id=i,coco=rows),allow_nan=False)+'\n')
            if (j+1)%100==0:print(j+1,flush=True)
    arc.close()
    assert sha.hexdigest()==doc['gray']
    save(a.out,dict(source=digest(Path(__file__)),compare=digest(R/'compare.json'),val=digest(R/'val_pred.json'),
          hashes={k:digest(f) for k,f in p.items()},images=len(names)))
    print('DONE',flush=True)
def score():
    from assess_runs import args,read,digest,save,ev,sources,route,summarize,display,audit
    cli=args();cli.add_argument('--private',type=Path,required=True);a=cli.parse_args()
    assert a.split=='val' and a.data=='hrs'
    _,doc=audit('val')
    receipt=read(R/'kernel_pred.json')
    assert receipt['source']==digest(Path(__file__)) and receipt['val']==digest(R/'val_pred.json')
    assert receipt['compare']==digest(R/'compare.json')
    db,_,gray,shore,pin=ev.get(a)
    base,low,stamp=sources(a,0,True)
    assert pin==read(R/'val.json')['labels'] and stamp['gray']==doc['gray']
    ref=a.private/'val/dw.jsonl'
    assert digest(ref)==doc['hashes']['dw']
    original=ev.document(ref);r={};same={}
    for k in KEYS:
        path=a.private/(k+'_val.jsonl')
        assert digest(path)==receipt['hashes'][k]
        new=ev.document(path)
        assert set(new)==set(original)==set(low)
        same[k]=sum(new[i]==original[i] for i in new)
        pred={i:route.merge(i,z,base[i],low[i],'extra') for i,z in new.items()}
        m,_=ev.quality(db,pred,gray,shore);r[k]=summarize(m);display(k,r[k])
    save(a.out,dict(source=digest(Path(__file__)),pin=pin,pred=digest(R/'kernel_pred.json'),rep=0,
         identical_primary_images=same,results=r))
if __name__=='__main__':
    if sys.argv[1]=='score':sys.argv.pop(1);score()
    else:generate()
