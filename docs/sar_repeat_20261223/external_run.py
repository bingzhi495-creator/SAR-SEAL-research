"""Execute a matched-budget external model on the same device, one job at a time."""
from pathlib import Path
import argparse,subprocess,sys,time,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from records import own,tag,read,digest,inventory,truth,loadpred,rawstats,save,version,protocol,D

def report(a,domain,i,model,qualified,pred):
    t=tag(domain,i)
    src=HERE/'results'/('ours_'+domain+'_'+str(i)+'.json')
    q=read(src)
    assert (q['run']['domain'],q['run']['run'])==(domain,i)
    expected=q['run']['seconds']
    x=read(qualified/'train.json')
    y=read(pred/'receipt.json')
    assert x['domain']==y['domain']==domain and x['model']==y['model']==model
    assert x['source']==y['loader']==digest(HERE/'cat_train.py') and y['source']==digest(HERE/'cat_predict.py')
    assert digest(qualified/'train.json')==y['fit']
    assert digest(qualified/'model.pt')==y['weights']==x['weights'] and x['weights']!=x['init']==y['init']
    assert y['seed']==x['seed']==9201+101*i and x['steps']==y['steps'] and len(x['rates'])==x['steps']
    assert x['batch']==2 and x['size']==y['size']==800
    meta=inventory(domain)
    for k in ('images','instances','jpg'):assert x[k]==meta['train'][k]
    for k in ('images','roster','jpg'):assert y[k]==meta['test'][k]
    assert x['train']==y['train']==meta['train']['sha256']
    seconds=(x['elapsed']-x['first_seconds'])*x['steps']/(x['steps']-1)
    assert abs(seconds-x['equivalent_seconds'])<1e-6 and x['max_seconds']==expected
    assert seconds<=expected+.001 and x['reason']=='max_seconds'
    assert set(y['outputs'])=={model,model+'4'}
    db=truth(a,domain)
    views={}
    for k in (model,model+'4'):
        data=loadpred(pred,db,k)
        views[k]=rawstats(a,domain,db,data,None)[0]
    budget=dict(target=expected,actual=seconds,fraction=seconds/expected,source=digest(src))
    fields=['seed','model','domain','source','init','weights','parameters','trainable','frozen_stages','norm_eval','precision',
            'steps','batch','samples','sampling','optimizer','momentum','lr','weight_decay','grad_clip','schedule','last_loss',
            'mean_loss','last50_loss','peak_allocated','setup_seconds','first_seconds','elapsed','equivalent_seconds','train','images','instances','jpg']
    data=dict(budget=budget,training={f:x[f] for f in fields},prediction=y,views=views,
        script=digest(Path(__file__)),split=digest(protocol(domain)),version=version('pycocotools'),run=i,domain=domain,model=model)
    path=HERE/'results'/(model+'_'+domain+'_'+str(i)+'.json')
    if path.exists():assert read(path)==data
    else:save(path,data)
    print('SCORED',model,t,x['steps'],round(seconds,3),round(expected,3),[(k,v['metrics']['AP']) for k,v in views.items()],flush=True)

def run(a,domain,i,model):
    stem=model+'_'+tag(domain,i)
    fit=a.local/(stem+'_fit')
    test=a.local/(stem+'_test')
    _,account=own(a,domain,i)
    assert account==read(HERE/'results'/('ours_'+domain+'_'+str(i)+'.json'))['run']
    commands=['--model',model,'--local',a.local,'--domain',domain,'--mm',a.mm,'--repo',a.repo,'--weights',a.weights]
    def launch(source,extra):
        dst=fit if source=='cat_train.py' else test
        log=a.local/'logs'/(dst.name+'.log')
        if dst.exists() or log.exists():raise FileExistsError(str(dst))
        args=[sys.executable,'-I','-B','-X','utf8',HERE/source,*commands,*extra,'--out',dst]
        print('BEGIN',time.strftime('%Y-%m-%d %H:%M:%S'),dst.name,flush=True)
        with log.open('xb') as f:
            rc=subprocess.run(list(map(str,args)),stdout=f,stderr=subprocess.STDOUT).returncode
        if rc:raise RuntimeError(dst.name+' exited '+str(rc))
    if not (fit/'train.json').exists():
        launch('cat_train.py',['--seed',9201+101*i,'--batch',2,'--max-seconds',account['seconds']])
    x=read(fit/'train.json')
    assert x['seed']==9201+101*i and x['max_seconds']==account['seconds'] and x['source']==digest(HERE/'cat_train.py')
    if not (test/'receipt.json').exists():launch('cat_predict.py',['--fit',fit])
    report(a,domain,i,model,fit,test)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('local','base','reference','mm','weights','repo'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--jobs',nargs='+',required=True,help='e.g. cat-ssdd-0 cat-rsdd-1 maskrcnn-scene-0')
    args=p.parse_args()
    for job in args.jobs:
        m,d,i=job.split('-')
        assert m in ('cat','maskrcnn') and d in D and i in ('0','1','2')
        run(args,d,int(i),m)
