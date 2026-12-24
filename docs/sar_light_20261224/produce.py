"""Image-only generation of primary masks for controlled replay of the fixed large branch."""
import sys,hashlib,time,json,contextlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from engine import Engine,SPECS,torch,np,sync,v,read,digest,save
from timing_base import args,PR

R=HERE/'results'
def validate_speed():
    m=read(R/'speed.json')
    assert m['engine']==digest(HERE/'engine.py') and m['source']==digest(HERE/'bench.py')
    assert m['timing']==digest(HERE/'timing_base.py') and m['train']==digest(R/'training.json')
    assert m['specs']=={k:list(v) for k,v in SPECS.items()}
    return m

@torch.inference_mode()
def run(a):
    info=validate_speed()
    if a.split=='val':
        keys=list(SPECS)
    else:
        assert a.pin==digest(R/'decision.json')
        d=read(R/'decision.json')
        assert d['speed']==digest(R/'speed.json') and d['predict']==digest(Path(__file__))
        keys=d['runs']
    print('starts',a.split,keys,flush=True)
    net=Engine(a,keys)
    roster=v.roster(a.root,a.work,a.split,a.manifest)
    arc=v.Archive(a.root)
    st=sync()
    net.prime(keys)
    print('captured',sync()-st,flush=True)
    folder=a.private/a.split
    folder.mkdir()
    t0=time.perf_counter()
    stats={k:0 for k in keys};ih=hashlib.sha256()
    with contextlib.ExitStack() as stack:
        sinks={k:stack.enter_context((folder/(k+'.jsonl')).open('x')) for k in keys}
        for j,(i,name) in enumerate(roster.items()):
            gray=arc.image(name);ih.update(gray.tobytes())
            proposals={}
            for k in keys:
                arm,head,turns,gate,graph=SPECS[k]
                if graph:
                    if arm not in proposals:proposals[arm]=net.candidates(gray,arm)
                    base,n=net.segment(gray,i,*proposals[arm],k)
                    stats[k]+=n
                else:
                    net.ref.net.recipe=net.plans[arm]
                    base=net.ref.net(gray,i)
                sinks[k].write(json.dumps(dict(image_id=i,coco=base),allow_nan=False,separators=(',',':'))+'\n')
            if (j+1)%100==0:print(j+1,round(time.perf_counter()-t0,2),flush=True)
    arc.close()
    # The reference whole-frame outputs were produced on exactly these gray images.
    original=read(a.cache/('v'+a.split)/'receipt.json')
    assert original['gray']==ih.hexdigest() and len(roster)==original['images']
    hashes={k:digest(folder/(k+'.jsonl')) for k in keys}
    save(a.out,dict(source=digest(Path(__file__)),engine=info['engine'],speed=digest(R/'speed.json'),
        split=a.split,images=len(roster),gray=ih.hexdigest(),decision=a.pin,
        primary_boxes={k:stats[k] for k in keys if SPECS[k][-1]},seconds=time.perf_counter()-t0,hashes=hashes))
    print('DONE',len(roster),stats,flush=True)
if __name__=='__main__':
    p=args();p.add_argument('--split',required=True,choices=['val','test']);p.add_argument('--pin')
    run(p.parse_args())
