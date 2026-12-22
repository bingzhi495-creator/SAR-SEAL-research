"""Separate label-free prediction from scoring for the locked historical comparison."""
import argparse,sys,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from freeze_own import HERE,PUBLIC,check,read,digest,save

def run(a):
    cfg=check(a.work,a.manifest,a.plan,a.pin)
    def invoke(exe,name,*args):
        print(name.name,flush=True)
        subprocess.run([str(exe),'-I','-B','-X','utf8','-u',str(name),*map(str,args)],check=True)
    src=a.work/'heldout_det'
    private=a.work
    out=HERE/'results'
    common=['--root',a.root,'--work',private,'--manifest',a.manifest]
    if a.task=='detect':
        invoke(a.gpu,HERE/'deploy.py','detect',*common,'--split','test','--out',src,'--config',a.plan)
        return
    info=read(src/'detected.json')
    assert info['settings']==a.pin and info['images']==1962 and info['split']=='test'
    for k,item in info['results'].items():assert item['sha256']==digest(src/(k+'.json'))
    if a.task=='infer':
        spec=cfg['systems'][a.system]
        dst=private/('official_'+a.system)
        folder=private/('heldout_'+a.system)
        files=[src/(k+'.json') for k in spec['sources']]
        invoke(a.cpu,HERE/'assemble.py',*common,'--out',folder,'--split','test','--inputs',*files,
               '--grid',*spec['grid'],'--weights',*spec['weights'],'--cut',spec['cut'])
        invoke(a.gpu,HERE/'fields.py',*common,'--size',spec['size'],'--tta',spec['tta'],'--zoom',spec['zoom'],
               '--batch',spec['batch'],'--folder',folder)
        invoke(a.gpu,HERE/'native.py','eval',*common,'--folder',folder)
        invoke(a.cpu,HERE/'refined.py','--folder',folder,'--names',*spec['arms'],'--workers',4,'--out',dst)
        return
    seal=out/'test_predictions.json'
    report={}
    for key,spec in cfg['systems'].items():
        dst=private/('official_'+key)
        folder=private/('heldout_'+key)
        boxes=read(folder/'boxes.json')['meta']
        head=read(folder/'main'/'fields.json')
        tail=read(folder/'main_native'/'native.json')
        receipt=read(dst/'receipt.json')
        assert boxes==receipt['meta']==head['meta'] and boxes['images']==1962
        assert boxes['sources']==[info['results'][k]['sha256']for k in spec['sources']]
        for f in ('weights','grid','cut'):assert spec[f]==boxes[f]
        for f in ('size','zoom','batch','tta'):assert spec[f]==head[f]
        assert head['proposals']==receipt['proposal']==digest(folder/'boxes.json')
        assert head['weights']==cfg['weights']['dual1/ema.pt'] and tail['weight']==cfg['weights']['polish/ema.pt']
        assert tail['fields']==digest(folder/'main'/'fields.json')
        assert receipt['native']==digest(folder/'main_native'/'native.json')
        assert receipt['source']==cfg['source']['refined.py']
        assert list(receipt['results'])==spec['arms']
        for arm,r in receipt['results'].items():
            assert r['config']==spec['validation'][arm]['config']
            assert digest(dst/(arm+'.jsonl'))==r['sha256']
        report[key]=dict(boxes=boxes['boxes'],outputs=receipt['results'],head_seconds=head['elapsed'],native_seconds=tail['elapsed'])
    data=dict(pin=a.pin,detector=info,systems=report)
    if a.task=='seal':
        save(seal,data)
        print('sealed',digest(seal))
    elif a.task=='score':
        assert a.prediction_pin and digest(seal)==a.prediction_pin and read(seal)==data
        gt=a.root/'annotations/test2017.json'
        for key,spec in cfg['systems'].items():
            dst=private/('official_'+key)
            invoke(a.cpu,PUBLIC/'evaluate.py','--split','test','--gt',gt,'--directory',dst,'--base','coarse',
                      '--draws',cfg['draws'],'--workers',3,'--out',out/('test_'+key+'.json'))
            invoke(a.cpu,PUBLIC/'independent.py','--split','test','--gt',gt,'--directory',dst,'--name',spec['primary'],
                      '--export',private/('HRSID_'+key+'_PRIVATE.coco.json'),'--out',out/('verify_'+key+'.json'))
    else:raise ValueError(a.task)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['detect','infer','seal','score'])
    for k in ('gpu','cpu','work','root','manifest','plan'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--pin',required=True)
    p.add_argument('--prediction-pin')
    p.add_argument('--system')
    run(p.parse_args())
