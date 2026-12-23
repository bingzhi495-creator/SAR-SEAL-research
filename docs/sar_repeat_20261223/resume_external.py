"""Recovery driver. Retain same timed protocol on a busy workstation."""
from pathlib import Path
import argparse,subprocess,sys,time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from external_run import run,own,tag,report,read,digest,D

def execute(a,d,i):
    key='cat_'+tag(d,i)
    fit=a.local/(key+'_fit')
    p=fit/'train.json'
    if not p.exists():
        # Require a successful CPU equivalence probe before selecting this backend.
        stamp=read(a.proof)
        assert stamp['source']==digest(HERE/'activation_budget.py') and stamp['base']==digest(HERE/'cat_train.py')
        assert stamp['identical']
        _,record=own(a,d,i)
        src=HERE/'results'/('ours_'+d+'_'+str(i)+'.json')
        assert record==read(src)['run']
        args=[sys.executable,'-I','-B','-X','utf8',HERE/'activation_budget.py','--local',a.local,
              '--repo',a.repo,'--weights',a.weights,'--model','cat','--domain',d,'--out',fit,
              '--batch',2,'--seed',9201+101*i,'--max-seconds',record['seconds']]
        print('BEGIN',time.strftime('%Y-%m-%d %H:%M:%S'),key,'activation checkpointing',flush=True)
        with (a.local/'logs'/(key+'_fit.log')).open('xb') as f:
            rc=subprocess.run(list(map(str,args)),stdout=f,stderr=subprocess.STDOUT).returncode
        if rc:raise RuntimeError(key+' training exited '+str(rc))
    meta=read(p)
    assert meta['activation_checkpointing']['source']==digest(HERE/'activation_budget.py')
    run(a,d,i,'cat')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('local','base','reference','mm','weights','repo','proof'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--jobs',nargs='+',required=True)
    a=p.parse_args()
    for job in a.jobs:
        m,d,j=job.split('-')
        assert d in D and j in ('0','1','2')
        if m=='cat':execute(a,d,int(j))
        else:
            assert m=='maskrcnn'
            run(a,d,int(j),m)
