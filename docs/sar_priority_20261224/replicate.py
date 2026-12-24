"""Exploratory second evaluation using fixed weights and extra scales."""
from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from followup import pinned
from study import read,digest,save,sources,primary,apply,args,ev,RES,H,display,summarize
def run(a):
    assert a.split=='test' and a.data=='hrs'
    lock=pinned(a.pin)
    i=a.rep
    orig=RES/('test%d.json'%i)
    prev=read(orig)
    assert prev['selection']==lock['previous'] and prev['source']==digest(HERE/'score.py')
    extra,low,meta=sources(a,i,True)
    db,_,load,shore,pin=ev.get(a)
    assert pin==prev['ground_truth']
    gray={r['id']:load(r['id']) for r in db['images']}
    bases={};stats={};hashes={}
    folder=a.run/('additional%d'%i)
    folder.mkdir()
    for k,c in lock['runs'].items():
        if c['arm'] not in bases:bases[c['arm']]=primary(a,c['arm'])
        obs=apply(bases[c['arm']],extra,low,gray.get,c)
        f=folder/(k+'.jsonl')
        with f.open('x') as fp:
            for iid,rows in obs.items():
                fp.write(json.dumps(dict(image_id=iid,coco=rows),allow_nan=False,separators=(',',':'))+'\n')
        hashes[k]=digest(f)
        assert ev.document(f)==obs
        if k in ('ref','extra') and k in prev['hashes']:
            assert hashes[k]==prev['hashes'][k]
        if k=='ref':stats[k]=prev['results'][k]
        else:
            q,_=ev.quality(db,obs,gray.get,shore)
            stats[k]=summarize(q)
        if k in ('ref','extra') and k in prev['results']:assert stats[k]==prev['results'][k]
        display(k,stats[k])
    save(a.out,dict(selection=a.pin,source=digest(Path(__file__)),original=digest(orig),rep=i,
         split=pin,inputs=meta,hashes=hashes,results=stats))
if __name__=='__main__':
    p=args();p.add_argument('--pin',required=True);p.add_argument('--rep',type=int,choices=[0,1,2],required=True)
    run(p.parse_args())
