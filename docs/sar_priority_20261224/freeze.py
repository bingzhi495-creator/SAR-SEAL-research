"""Pin validation decisions and the complete list of evaluation arms."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import study as st
from study import RES,read,digest,save,H,F

def verify(path,pin):
    assert digest(path)==pin
    lock=read(path)
    for f,sha in lock['sources'].items():assert digest(HERE/f)==sha
    return lock

def run():
    results={}
    sources={f:digest(HERE/f) for f in ('freeze.py','study.py','route.py','views.py','shore.py','complete.py')}
    for k in range(1,5):
        p=RES/('s%d.json'%k)
        x=read(p);results[k]=x
        assert x['stage']==k and x['route']==sources['route.py'] and x['source']==sources['study.py']
        assert st.pick(k,x['results'])==x['selected'] and x['config']==x['configs'][x['selected']]
        if k>1:assert x['prev']==digest(RES/('s%d.json'%(k-1)))
        if k in (2,3):assert x['transform']==sources['shore.py' if k==2 else 'complete.py']
        sources['results/'+p.name]=digest(p)
    for src,pin in read(H/'results/lock.json')['sources'].items():
        assert digest(H/src)==pin
        sources['../'+H.name+'/'+src]=pin
    runs=dict(ref=st.REF,rank=results[1]['config'],shore=results[2]['config'],
              full=results[3]['config'],speed=results[4]['config'],native=results[4]['configs']['native'])
    assert runs['speed']['arm']=='mono'
    addition=dict(extra=results[1]['configs']['extra'],suppression=results[2]['configs']['combined'])
    lock=dict(sources=sources,runs=runs,first_only=addition,timing=['ref','full','speed','native'],
              prior=digest(H/'results/repeat_hrs.json'),plan=digest(F/'results/plan.json'),
              aim='Historical test, fixed ranking, clutter suppression, completion and compute tradeoff. No test selection.')
    save(RES/'selection.json',lock)
    print(digest(RES/'selection.json'),runs)

if __name__=='__main__':run()
