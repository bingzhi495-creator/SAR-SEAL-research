"""Run validation trials from existing or new local detector families."""
import sys, argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import trials
from trials import read,save,digest,NAMES,HERE,NIGHT,PREV,invoke

def inputs(a,spec,out):
    src=[]
    for name in spec['detectors']:
        if name=='rf':
            p=a.work/'rf/val.json'
            assert digest(p)==read(PREV/'results/det_rf_val.json')['boxes_sha256']
        else:
            assert name.isidentifier()
            parent=a.night if name.startswith('d_') else a.bank
            p=parent/name/'multi.json'
            meta=read(p.parent/'infer.json')
            assert meta['results']['multi']['sha256']==digest(p) and meta['roster']==NAMES['val']
        src.append(p)
    invoke(sys.executable,HERE/'proposals.py','--work',a.work,'--root',a.root,'--out',out,
           '--split','val','--inputs',*src,'--weights',*spec['weights'],'--grid',*spec['grid'],
           '--families',*spec.get('families',spec['grid']),
           '--cut',spec['cut'],'--variant',spec['variant'],'--mask-shift',spec['shift'])
    save(out/'config.json',spec)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('root','work','night','bank','gpu','matrix'):
        p.add_argument('--'+name,type=Path,required=True)
    trials.inputs=inputs
    trials.run(p.parse_args())
