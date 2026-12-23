"""Pipelined validation. Each specification writes to a fresh directory."""
import argparse,sys,shutil,json,subprocess,concurrent.futures as futures
from pathlib import Path
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'sar_design_20261222'
NIGHT=HERE.parent/'sar_night_20261223'
METRIC=HERE.parent/'rfdetr_prompt_20261222'
sys.path.insert(0,str(PREV))
from crops import read,digest,save,NAMES

def invoke(exe,source,*args):
    subprocess.run([str(exe),'-I','-B','-X','utf8','-u',str(source),*map(str,args)],check=True)

def inputs(a,spec,out):
    names=spec['detectors']
    src=[a.work/'rf/val.json' if k=='rf' else a.night/k/'multi.json' for k in names]
    for name,p in zip(names,src):
        if name!='rf':
            meta=read(p.parent/'infer.json')
            assert meta['results']['multi']['sha256']==digest(p) and meta['roster']==NAMES['val']
    invoke(sys.executable,HERE/'proposals.py','--work',a.work,'--root',a.root,'--out',out,
           '--split','val','--inputs',*src,'--weights',*spec['weights'],'--grid',*spec['grid'],
           '--cut',spec['cut'],'--variant',spec['variant'],'--mask-shift',spec['shift'])
    save(out/'config.json',spec)

def score(a,out):
    pred=out/'pred'
    invoke(sys.executable,PREV/'refined.py','--folder',out,'--out',pred,'--names',
           'main_quality','main_one','--workers',3)
    gt=a.root/'annotations/train2017.json'
    invoke(sys.executable,METRIC/'evaluate.py','--directory',pred,'--gt',gt,
           '--split','val','--base','main_quality','--workers',2,'--draws',0,'--out',out/'scores.json')
    row=read(out/'scores.json')
    assert (row['images'],row['annotations'],row['groups'],row['split'])==(552,1912,20,'val')
    assert row['gt_sha256']==digest(gt) and row['sorted_names_sha256']==NAMES['val']
    print('VALIDATED',out.name,row['results']['main_quality']['metrics'],flush=True)

def run(a):
    jobs=[]
    with futures.ThreadPoolExecutor(max_workers=1) as cpu:
        for spec in read(a.matrix):
            name=spec['name']
            assert name.isidentifier()
            out=a.bank/name
            if out.exists(): raise FileExistsError(out)
            if shutil.disk_usage(a.bank).free<14*1024**3:raise OSError('Disk reserve')
            print('VALIDATING',name,flush=True)
            inputs(a,spec,out)
            invoke(a.gpu,HERE/'raster.py','--work',a.work,'--root',a.root,'--folder',out,
                   '--night',a.night,'--bank',a.bank,'--split','val','--heads',*spec['heads'],
                   '--edges',*spec['edges'],'--tta',spec['tta'],'--zoom',spec['zoom'])
            jobs.append(cpu.submit(score,a,out))
            for j in jobs:
                if j.done():j.result()
        for j in jobs:j.result()
    print('COMPLETE',len(jobs),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('root','work','night','bank','gpu','matrix'):
        p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
