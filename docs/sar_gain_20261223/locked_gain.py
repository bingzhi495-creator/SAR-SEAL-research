"""Generate and seal all selected predictions using only test image inputs.

Run with the CPU interpreter and supply the GPU interpreter via --gpu.
Reruns accept fully qualified intermediate stages only. Never overwrite any
completed or incomplete prediction products.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import detect_locked as detector
from lock_recipe import (DOCS, OLD, ARMS, NAMES, checkpoint, digest, read,
                         require, files, roster)


def validate(a):
    require(__debug__, 'Assertions disabled')
    plan=read(a.plan,a.pin)
    require(plan['arms']==ARMS and plan['primary']=='main_quality'
            and plan['images']==1962 and plan['split']=='test' and plan['roster']==NAMES['test'],
            'Wrong plan')
    for p in (a.root,a.work,a.night,a.bank):
        require(p.resolve() not in [a.out.resolve(),*a.out.resolve().parents], 'Inputs are read only')
    deep=any(t.startswith('deep') for t in plan['test_detectors'])
    require({p.relative_to(DOCS).as_posix():digest(p) for p in files(deep)}==plan['sources'],
            'Source changed')
    require(digest(a.manifest)==plan['manifest'] and len(roster(a.root,a.work,'test',a.manifest))==1962,
            'Roster changed')
    for tag,pin in plan['weights'].items():
        require(digest(checkpoint(a,tag))==pin, 'Weight changed '+tag)
    for k,pin in plan['image_zip'].items():
        require(digest(a.root/k)==pin,'Image archive changed')
    require(digest(a.work/'heldout_det/rf.json')==plan['rf'], 'RF proposal change')
    return plan


def invoke(exe,source,*args):
    subprocess.run([str(exe),'-I','-B','-X','utf8','-u',str(source),*map(str,args)],check=True)


def check_det(a,plan):
    ids=roster(a.root,a.work,'test',a.manifest)
    result={'rf':plan['rf']}
    for tag in plan['test_detectors']:
        folder=a.out/'det'/tag
        expected=dict(tag=tag,pin=a.pin,weights=plan['weights'][tag],split='test',
                      images=1962,roster=NAMES['test'],manifest_sha256=plan['manifest'],
                      driver_sha256=digest(HERE/'detect_locked.py'),sizes=list(detector.SIZES),
                      rotations=4,views=16,grid='mask')
        result[tag]=detector.verify_export(folder,expected,ids)['sha256']
    return result


def check_boxes(a,s,dets):
    folder=a.out/s['name']
    rec=read(folder/'boxes.json')
    m=rec['meta']
    require(m['sources']==[dets[k] for k in s['detectors']] and m['oracle'] is False
            and (m['images'],m['roster'],m['split'])==(1962,NAMES['test'],'test')
            and m['generator']==digest(HERE/'proposals.py') and m['original']==digest(OLD/'assemble.py')
            and all(m[k]==s[k] for k in ('weights','grid','cut','variant'))
            and m['mask_shift']==s['shift']
            and list(rec['data'])==list(map(str,roster(a.root,a.work,'test',a.manifest)))
            and 0<m['boxes']==sum(map(len,rec['data'].values()))<=196200,'Wrong proposals')
    return m


def rasterize(a,plan):
    s,=[k for k in plan['systems'] if k['name']==a.raster]
    check_boxes(a,s,check_det(a,plan))
    import raster
    raster.torch.set_num_threads(1)
    raster.cv2.setNumThreads(1)
    raster.torch.cuda.set_per_process_memory_fraction(.4)
    ns=argparse.Namespace(root=a.root,work=a.work,night=a.night,bank=a.bank,split='test',
                          folder=a.out/s['name'],manifest=a.manifest,heads=s['heads'],
                          edges=s['edges'],zoom=s['zoom'],tta=s['tta'])
    raster.generate(ns)


def check_fields(a,s,plan,m):
    root=a.out/s['name']
    coarse=root/'main'
    fine=root/'main_native'
    x=read(coarse/'fields.json')
    y=read(fine/'native.json')
    require((x['size'],x['batch'],x['tta'],x['zoom'])==(160,32,s['tta'],s['zoom'])
            and x['meta']==m and x['proposals']==digest(root/'boxes.json')
            and x['weights']=={k:plan['weights'][k] for k in s['heads']}
            and y['weights']=={k:plan['weights'][k] for k in s['edges']}
            and x['source']==y['source']==digest(HERE/'raster.py')
            and y['fields']==digest(coarse/'fields.json') and y['images']==1962
            and y['boxes']==m['boxes'] and y['sha256']==digest(fine/'x.npy')
            and y['origin']==digest(fine/'origin.npy')
            and x['cache']=={k:digest(coarse/k) for k in ('p.npy','geometry.npy','q.npy')},
            'Wrong mask fields')


def check_output(a,s,m):
    root=a.out/s['name']
    dest=root/'pred'
    receipt=read(dest/'receipt.json')
    require(receipt['meta']==m and receipt['proposal']==digest(root/'boxes.json')
            and receipt['native']==digest(root/'main_native/native.json')
            and receipt['source']==digest(OLD/'refined.py')
            and set(receipt['results'])==set(ARMS),'Invalid receipt')
    hashes={}
    for k,config in ARMS.items():
        info=receipt['results'][k]
        p=dest/(k+'.jsonl')
        require(info['config']==config and digest(p)==info['sha256'],'Wrong output')
        with p.open('rb') as f:
            order=[json.loads(line,object_pairs_hook=detector.unique)['image_id'] for line in f]
        require(order==list(roster(a.root,a.work,'test',a.manifest)), 'Invalid roster order')
        hashes[k]=info['sha256']
    return hashes


def finalize(a,s,m):
    root=a.out/s['name']
    dest=root/'pred'
    if not dest.exists():
        invoke(sys.executable,OLD/'refined.py','--folder',root,'--out',dest,
               '--names',*ARMS,'--workers',4)
    result=check_output(a,s,m)
    print('COMPLETED',s['name'],result,flush=True)


def predict(a,plan):
    seal=a.out/'sealed.json'
    require(not seal.exists(), 'Prediction set already sealed')
    args=['--root',a.root,'--work',a.work,'--night',a.night,'--bank',a.bank,'--manifest',a.manifest,
          '--plan',a.plan,'--pin',a.pin]
    invoke(a.gpu,HERE/'detect_locked.py',*args,'--out',a.out/'det','--names',*plan['test_detectors'])
    dets=check_det(a,plan)
    jobs=[]
    with ThreadPoolExecutor(max_workers=1) as cpu:
        for s in plan['systems']:
            folder=a.out/s['name']
            print('SYSTEM',s['name'],flush=True)
            if not folder.exists():
                src=[a.work/'heldout_det/rf.json' if k=='rf' else a.out/'det'/k/'multi.json'
                     for k in s['detectors']]
                invoke(sys.executable,HERE/'proposals.py','--root',a.root,'--work',a.work,
                       '--split','test','--manifest',a.manifest,'--out',folder,'--inputs',*src,
                       '--weights',*s['weights'],'--grid',*s['grid'],'--variant',s['variant'],
                       '--cut',s['cut'],'--mask-shift',s['shift'])
            m=check_boxes(a,s,dets)
            if not (folder/'main').exists():
                require(shutil.disk_usage(folder).free>m['boxes']*170000+4*1024**3,
                        'Disk reserve')
                invoke(a.gpu,Path(__file__),*args,'--out',a.out,'--gpu',a.gpu,'--raster',s['name'])
            check_fields(a,s,plan,m)
            jobs.append(cpu.submit(finalize,a,s,m))
        for job in jobs:job.result()
    require(validate(a)==plan and check_det(a,plan)==dets,'Changed inputs')
    results={}
    for s in plan['systems']:
        m=check_boxes(a,s,dets)
        check_fields(a,s,plan,m)
        results[s['name']]=check_output(a,s,m)
    with seal.open('x',encoding='utf8',newline='\n') as f:
        json.dump(dict(pin=a.pin,systems=results,detectors=dets),f,indent=2)
        f.write('\n')
    print('SEALED',digest(seal),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('plan','manifest','work','root','bank','night','out','gpu'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--pin',required=True)
    p.add_argument('--raster')
    ns=p.parse_args()
    cfg=validate(ns)
    if ns.raster:
        rasterize(ns,cfg)
    else:
        predict(ns,cfg)
