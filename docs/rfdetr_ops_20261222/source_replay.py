"""Reproduce all post-detector source trials in a new local working directory."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def run(name,*args):
    script=Path(__file__).resolve().with_name('source_'+name+'.py')
    command=[sys.executable,'-B','-X','utf8',str(script),*map(str,args)]
    subprocess.run(command,check=True)


def replay(a):
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    w=a.work
    w.mkdir(parents=True,exist_ok=False)
    common=['--work',w]
    source=['--source',a.source]
    root=['--root',a.root]
    tags=['share','raw5202','raw5203']
    for tag in tags:
        src=a.base if tag=='share' else a.old/tag[3:]/'dev/base'
        run('data',*common,*root,'--archive',a.archive,'--fit',a.fit,'--base',src,'--tag',tag)
    for seed,threads in [(5217,4),(5218,3)]:
        run('heads',*common,*source,'--seed',seed,'--threads',threads)
    for tag in tags:
        base=a.base if tag=='share' else w/(tag+'.json')
        opt=[*common,'--base',base]
        scores={'a':'conv lie','b':'gauss shuffle cbam','c':'former snake combo --pool'}
        if tag!='share':
            scores.update(d='conv gauss cbam --alphas 1 1.25 1.5 --betas 0.4 0.6 --pool',
                          e='conv gauss snake combo --individual --alphas 1 --betas .25')
        else:
            scores.update(stability='',cal='',joint='--joint --groups conv lie gauss shuffle cbam former '
                          'snake combo lie+gauss+shuffle+cbam+former+snake+combo')
        for group,config in scores.items():
            label=group+'_'+tag
            changes=w/(label+'.jsonl')
            inputs=[*opt,'--changes',changes]
            if group in ('cal','joint'):
                run('calibrate',*inputs,*config.split())
            elif group=='stability':
                run('stability',*inputs)
            else:
                run('apply',*inputs,*source,'--tag',tag,'--arms',*config.split())
            run('score',*root,'--base',base,'--changes',changes,'--out',w/(label+'.json'),
                '--workers',a.workers)
        original=[] if tag=='share' else ['--original',a.old/tag[3:]/'dev/base']
        run('audit',*opt,*source,*root,'--tag',tag,*original)
    run('verify',*common,*root,'--out',w/'ci_raw.json','--compare','a:conv_m1_q0.25',
        'b:gauss_m1_q0.25','b:cbam_m1_q0.25','c:snake_m1_q0.25','e:gauss5218_m1_q0.25',
        '--control','conv_m1_q0.25','cbam_m1_q0.25')
    run('verify',*common,*root,'--base',a.base,'--tags','share','--out',w/'ci_share.json',
        '--compare','joint:conv_b0.025_n0.075','joint:combo_b0.025_n0.075','joint:lie_b0.025_n0.15',
        '--control','conv_b0.025_n0.075')
    run('report',*common,*root,'--base',a.base,'--out',w)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['root','source','archive','fit','old','base','work']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    replay(p.parse_args())
