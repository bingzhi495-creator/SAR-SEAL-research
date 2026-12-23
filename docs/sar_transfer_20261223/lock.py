"""Pin the highest development AP per dataset and budget, plus unchanged source-domain controls."""
import sys, argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from assess import read,save,digest
from fusion import methods
R=HERE/'results'

def main(a):
    domain=a.domain
    res={}
    lists={}
    for profile in ('native','pair'):
        one=R/('dev_'+domain+'_'+profile+'.json')
        study=R/('fuse_'+domain+'_'+profile+'.json')
        base=read(one);votes=read(study)
        assert digest(one)==votes['single'] and digest(HERE/'fusion.py')==votes['source']
        assert digest(HERE/'assess.py')==base['score'] and digest(HERE/'transfer.py')==base['record']['source']
        candidates={**base['results'],**votes['results']}
        selected=max(candidates,key=lambda k:candidates[k]['AP'])
        assert votes['best']==selected
        views,kind=methods(domain,profile).get(selected,([selected],None))
        lists[profile]=sorted(set(['unit']+[k.rsplit('_',1)[0] for k in views]))
        res[profile]=dict(profile=profile,selected=selected,views=views,combine=kind,
            baseline=candidates['unit_cal']['AP'],best=candidates[selected]['AP'],
            count=len(candidates),development=base['data'],singles=digest(one),fusion=digest(study))
        print(domain,profile,selected,res[profile]['baseline'],res[profile]['best'],lists[profile])
    roster=digest(a.local/domain/'test_images.json')
    cat=read(a.local/('test_'+domain+'_cat')/'receipt.json')
    assert cat['roster']==roster and cat['source']==digest(HERE/'cat_external.py')
    specs=dict(domain=domain,roster={domain:roster},runs={domain:lists},selection=res,
        controls=['CAT HRSID checkpoint','unit_cal per profile'],cat=cat['outputs']['cat'],
        protocol='Freeze weights and keep domain-neutral inputs as separate controls. Adapted branch chosen by AP on development images only. No test-score optimization.',
        sources={k+'.py':digest(HERE/(k+'.py')) for k in ('lock','assess','transfer','fusion','cat_external')})
    save(a.out,specs)
    print('Locked',digest(a.out),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--local',type=Path,required=True)
    p.add_argument('--domain',required=True)
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
