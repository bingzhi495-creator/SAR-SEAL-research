"""Repeat the experiment groups sequentially. Use a new private work directory.

Run using the existing environment with RF-DETR 1.12.0. CPU metrics may use
a separate Python. No downloads, source modifications or publication steps.
"""
from pathlib import Path
import argparse
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent
SAMPLES=('a2-plain a2-lie a2-ps a2-shuffle a4-plain a4-lie a4-ps a2-psO a2-psW '
         'a2-lie+a4-ps neck-cbam+q4-grid neck-cbam+q4-grid+post-lie '
         'neck-conv+q4-grid+post-gray neck-cbam+a4-ps post-gray').split()
OFFSETS='a2-plainO a2-lieO a2-psO a2-shuffleO a2-psO+a4-psO'.split()


def run(a):
    os.environ.update(HF_HUB_OFFLINE='1',RFDETR_TELEMETRY_ENABLED='false',
                      OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    def execute(script,*args,cpu=False):
        py=[a.cpu] if cpu else [sys.executable,'-I']
        cmd=[*py,'-B','-X','utf8',HERE/(script+'.py'),*args]
        subprocess.run(list(map(str,cmd)),check=True)
    def score(folder,out):
        execute('score','--root',a.root,'--directory',folder,'--out',out,'--workers',a.workers,cpu=True)
    shared=['--root',a.root,'--work',a.work]
    det=[*shared,'--source',a.source,'--archive',a.archive]
    results=a.work/'results'
    results.mkdir(parents=True,exist_ok=False)
    checks=[*shared,'--out',results,'--workers',a.workers]
    plan={'main':('experiment',[]),
          'sample':('deform',['--arms',*SAMPLES]),
          'offset':('deform',['--limit',2937,'--init',5218,'--arms',*OFFSETS]),
          'fine':('heads_inside',[])}
    for group,(script,extra) in plan.items():
        for s in [5202,5203]:
            case=a.work/str(s)/group
            execute(script,*det,'--seed',s,'--group',group,*extra)
            score(case/'dev',case/'scores.json')
        execute('summarize',*checks,'--group',group,cpu=True)
    def extra_scores(group):
        for s in (5202,5203):
            case=a.work/str(s)/group
            score(case/'dev',case/'scores.json')
        execute('compare_extra',*checks,'--group',group,cpu=True)
    for s in (5202,5203):
        opts=[*det,'--seed',s]
        execute('stack',*opts,'--group','cal','--upstream','none','--alpha',.5,.65,
                '--detail','gray','lie','ps','shuffle')
        execute('stack',*opts,'--group','stack','--from-group','offset','--upstream','a2-psO',
                '--detail','base','last','lie','shuffle','ps','--alpha',.5)
        execute('integrate',*opts,'--name','lie_plain50','--detail','lie','--quality','plain',
                '--alpha',.5,'--expect','fine/dev/lie_plain50')
        for script,group in [('heads_inside','fine'),('deform','offset')]:
            execute(script,*opts,'--group',group,'--task','eval','--split','rsdd')
        execute('cross',*opts)
    for group in ('cal','stack','cross'):
        extra_scores(group)
    if a.old:
        execute('audit_heads',*shared,'--old',a.old,'--out',results/'audit_heads.json',cpu=True)
    execute('reserve',*shared,'--groups','fine','offset','cross','--out',results/'reserve.json',cpu=True)
    execute('reserve_sensitivity',*shared,'--out',results,cpu=True)
    if a.prior and a.extra:
        for group in ('transfer','consensus','joint'):
            dest=a.work/group
            execute(group,'--prior',a.prior,'--extra',a.extra,'--work',a.work,'--out',dest)
            score(dest,dest/'scores.json')
            option=['--transfer'] if group=='transfer' else ['--group',group]
            execute('compare_extra',*checks,*option,cpu=True)
        execute('single','--extra',a.extra,'--work',a.work)
        extra_scores('single')
        pairs=[]
        for s in ('5202','5203'):
            old=a.extra/'stack'/('single'+s[-1])/(s+'_native_meanF')/'both25'/'RERANKED_PREDICTIONS_PRIVATE.jsonl'
            new=a.work/s/'cross/dev/plain_plain65/STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl'
            pairs+=['--compare',s,old,new]
        execute('../rfdetr_ops_20261222/paired','--root',a.root,*pairs,'--out',results/'prior.json',cpu=True)
        execute('validate','--work',a.work,'--results',results,cpu=True)
    execute('browse','--results',results,'--out',a.work/'index.html',cpu=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['root','source','archive','work','cpu','prior','extra']:
        p.add_argument('--'+k,type=Path,required=k not in ('prior','extra'))
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--old',type=Path,help='Optional frozen baseline exports for audit_heads')
    a=p.parse_args()
    if bool(a.prior)!=bool(a.extra):
        p.error('Supply both --prior and --extra for transfer')
    run(a)
