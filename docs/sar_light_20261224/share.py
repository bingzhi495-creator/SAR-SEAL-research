"""Forward the two large-ship scale groups again, sharing the general mask weights."""
from pathlib import Path
import hashlib,json,sys,time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
R=HERE/'results'

def generate():
    from engine import Engine,v,read,digest,save,p,torch
    from timing_base import args
    a=args().parse_args()
    net=Engine(a,['half_trim'])
    count=lambda m:sum(t.numel() for t in m.parameters())
    branch=net.ref.scale
    assert count(branch.mask)==count(net.heads['teacher'])
    params=net.params('half_trim')-count(branch.mask)
    branch.mask=net.heads['teacher']
    record={}
    for split in ['val','test']:
        q=read(R/(split+'_pred.json'))
        hist=a.private/split/'half_trim.jsonl'
        assert q['hashes']['half_trim']==digest(hist) and q['engine']==digest(HERE/'engine.py')
        main={r['image_id']:r['coco'] for r in map(json.loads,hist.read_bytes().splitlines())}
        tbl=v.roster(a.root,a.work,split,a.manifest)
        assert main.keys()==tbl.keys()
        arc=v.Archive(a.root);sha=hashlib.sha256()
        sink=a.private/('shared_'+split+'.jsonl')
        tic=time.perf_counter()
        with torch.inference_mode(),sink.open('x') as f:
            for j,(i,name) in enumerate(tbl.items()):
                g=arc.image(name);sha.update(g.tobytes())
                old,low=net.large(g,i)
                out=p.route.merge(i,main[i],old,low,'extra')
                f.write(json.dumps(dict(image_id=i,coco=out),allow_nan=False)+'\n')
                if (j+1)%250==0:print(split,j+1,round(time.perf_counter()-tic,2),flush=True)
        arc.close()
        assert sha.hexdigest()==q['gray'] and len(tbl)==q['images']
        record[split]=dict(images=len(tbl),gray=q['gray'],primary=digest(hist),pred=digest(sink))
    save(a.out,dict(source=digest(Path(__file__)),engine=digest(HERE/'engine.py'),
          params=params,rep=0,record=record))
    print('DONE',params,flush=True)

def score():
    from assess_runs import args,ev,read,save,digest,summarize,display,audit
    cli=args();cli.add_argument('--private',type=Path,required=True)
    a=cli.parse_args()
    assert a.data=='hrs'
    f=R/'sharing.json';inputs=read(f)
    assert inputs['source']==digest(Path(__file__)) and inputs['rep']==0
    item=inputs['record'][a.split];_,q=audit(a.split)
    pred=a.private/('shared_'+a.split+'.jsonl')
    assert digest(pred)==item['pred'] and item['primary']==q['hashes']['half_trim']
    db,_,load,shore,pin=ev.get(a)
    assert len(db['images'])==item['images']
    metrics,_=ev.quality(db,ev.document(pred),load,shore)
    row=summarize(metrics);display('shared',row)
    save(a.out,dict(stage=a.split,rep=0,labels=pin,source=digest(Path(__file__)),
         input=digest(f),results=dict(shared=row)))
if __name__=='__main__':
    if sys.argv[1]=='score':sys.argv.pop(1);score()
    else:generate()
