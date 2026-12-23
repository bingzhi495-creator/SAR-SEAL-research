"""Select each compute profile by out-of-fold mask AP; retain the paired score-control."""
from pathlib import Path
import argparse,json,hashlib
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(a):
    models={}
    sealed=read(a.det/'sealed.json')
    assert sha(HERE.parent/'sar_gain_20261223/results/locked_plan.json')==sealed['pin']
    for k in ['pair','mono','dual2','native']:
        choices=[];count=0
        arm='pair' if k=='pair' else 'mono'
        profile='all' if k in ('pair','mono') else k
        for root,pre in [('grid','val')]+([('outline','outline')] if profile=='all' else []):
            src=a.local/(root+'_'+k)
            train=read(src/'training.json')
            scores=read(HERE/'results'/(pre+'_'+k+'.json'))
            assert scores['split']=='val' and scores['images']==552
            assert scores['results'].keys()==train['methods'].keys()
            for tag,m in scores['results'].items():
                assert m['sha256']==train['methods'][tag]['export']
                choices.append((m['metrics']['AP'],root,tag))
                count+=1
        ap,stage,tag=max(choices)
        geom,method=tag.rsplit('_',1)
        assert method in ('raw','prev'),tag
        src=a.local/(stage+'_'+k)
        train=read(src/'training.json')
        assert train['input']['split']=='val' and train['input']['name']==k
        calibration=train['methods'][geom+'_prev']['params']['previous']
        table=read(HERE/'results'/((stage if stage=='outline' else 'val')+'_'+k+'.json'))['results']
        metrics={z:table[geom+'_'+z]['metrics'] for z in ('raw','prev')}
        plan=dict(arm=arm,profile=profile,geometry=geom,primary='raw' if method=='raw' else 'size',
            comparison_count=count,validation=metrics,calibration=calibration,
            parameters=train['input']['parameters'],selected=tag,training=sha(src/'training.json'))
        if profile=='all':
            inp=a.det/('deep_pair' if arm=='pair' else 'base_edge')/'boxes.json'
            src=[sealed['detectors'][t] for t in (['d_base_8201','deep8201'] if arm=='pair' else ['d_base_8201'])]
            assert read(inp)['meta']['sources']==src
            plan.update(detector_input=sha(inp),detector_sources=src)
        models[k]=plan
        print(k,tag,ap,flush=True)
    scripts='network fast_detector fast_masks fit ranking outline evidence extract refine select deploy'.split()
    info=dict(goal='COCO Mask AP, followed by parameters and timed throughput. Compare both score policies per selected geometry.',
        reuse='Previously used HRSID JPG test. Full-view models replay closed detection and query intermediates; check 64 online. Reduced views run directly.',
        sources={f+'.py':sha(HERE/(f+'.py')) for f in scripts},models=models)
    with a.out.open('x',encoding='utf8',newline='\n') as f:json.dump(info,f,indent=2,allow_nan=False)
    print(sha(a.out))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('local','det','out'):p.add_argument('--'+name,required=True,type=Path)
    main(p.parse_args())
