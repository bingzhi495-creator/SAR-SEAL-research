"""Run post-completion paired tests and error breakdowns using the project's pinned COCO scorers."""
from pathlib import Path
import sys,argparse,subprocess
import json,hashlib
HERE=Path(__file__).resolve().parent
PRE=HERE.parent/'sar_rebuild_20261223'
sys.path.insert(0,str(HERE))
from score import read,digest,save
def run(program,*args):
    subprocess.run([sys.executable,'-B','-X','utf8',str(program),*map(str,args)],check=True)
def main(a):
    plan=read(a.plan)
    assert __debug__ and digest(a.plan)==a.pin
    private=a.local/'coco';private.mkdir(exist_ok=True)
    cache=a.local/'per_image';cache.mkdir(exist_ok=True)
    a.out.mkdir(exist_ok=True)
    profiles=list(plan['models'])
    for name in profiles:
        assert read(a.local/('test_'+name)/'receipt.json')['plan']==a.pin
    args=['--local',a.local,'--prior',a.prior,'--root',a.root,'--pin',a.pin,'--profiles',*profiles]
    scores=a.out/'test.json'
    run(HERE/'score.py',*args,'--plan',a.plan,'--private_coco',private,'--out',scores,'--workers',2,'--draws',1500)
    run(HERE/'support.py',*args,'--score',scores,'--out',a.local/'cutoff','--report',a.out/'cutoff.json')
    extra=[];strata=[];shore=[];comp=[]
    for name,rec in read(scores)['results'].items():
        path=private/(name+'.json')
        if name in ('query','old','joint'):
            source=a.prior/({'query':'query','old':'query_size','joint':'joint_size'}[name]+'.jsonl')
        else:
            tag,method=name.rsplit('_',1)
            source=a.local/('test_'+tag)/(method+'.jsonl')
        assert digest(source)==rec['sha256']
        assert read(path)==[r for d in source.read_bytes().splitlines() for r in json.loads(d)['coco']]
        sha=digest(path)
        extra.extend(['--extra',name,name,path,sha]);strata.extend(['--extra',name,path,sha])
        shore.extend(['--model',name,path,sha])
        if name!='old':comp.extend(['--pair',name,'old'])
    base=['--root',a.root,'--private',cache]
    report=a.out/'errors.json'
    run(PRE/'diagnostics.py',*base,*extra,'--out',report)
    run(PRE/'error_intervals.py',*base,*comp,'--report',report,'--out',a.out/'intervals.json')
    run(PRE/'error_strata.py',*base,*strata,'--report',report,'--out',a.out/'strata.json')
    run(PRE/'shore_score.py','--root',a.root,'--metadata',a.shore,*shore,'--output',a.out/'shore.json')
    errors=read(report)['systems']
    grouped=read(a.out/'shore.json')['systems']
    for k in errors:
        a0=errors[k]['rows'][2]
        assert a0['score']==.30
        for m in ['tp','fp','fn']:
            assert a0[m]==sum(grouped[k][field][m.upper()] for field in ['inshore','offshore'])
    print('Verified all',len(errors),'configurations',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','prior','local','plan','out','shore'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--pin',required=True)
    main(p.parse_args())
