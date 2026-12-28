"""Blind evaluation. Official Test is opened only after the protocol and code lock.
Per-item logs stay local. Report exports aggregate numbers only.
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from segment import Net, predict, PAIRS, SEEDS, meta
from policy import histograms,fit_policy,decide,LOOKUP

def confusion(hist,t):
    pp,tp=np.moveaxis(hist[:,:,:,t:].sum(-1),2,0)
    g=hist[:,0,1].sum(-1)
    d=2*tp/(g[:,None]+pp).clip(1)
    return g,pp,tp,d

def pixel_ap(counts):
    # Interpolated nowhere. Each quantized value is a single tied score.
    c=counts[:,::-1]
    n,h=c.cumsum(-1)
    return float(np.dot(h/n.clip(1),c[1])/max(c[1].sum(),1))

def refit(train,dest,seed):
    op=np.load(dest/'oof.npy',mmap_mode='r')
    groups,fold,w=meta(train)
    return fit_policy(train,op,w,seed)

def offline(z,pred,policy,seed):
    gdata=z['x'][:,0].copy()
    first_pred=pred[:,0].copy()
    # All model decisions are computed before any held-out annotation is consulted.
    actions,priority,uncertainty=decide(gdata,first_pred,policy)
    n=len(gdata);rows=np.arange(n)
    for a in [4,5,6,7,8,9]:
        actions['pair'+str(a)]=np.full(n,a)
    assert np.isin(actions['local'],[4,5,6]).all()
    perm=np.random.default_rng(92021).permutation(n)
    again=decide(gdata[perm],first_pred[perm],policy)
    for k in again[0]:assert np.array_equal(actions[k][perm],again[0][k])
    t,area=policy['t'],policy['area']
    hist=histograms(pred,z['y'])
    g,pp,tp,d=confusion(hist,t)
    pos=g>0
    assert len(np.unique(z['sig']))==n, 'Group duplicate test windows before measuring uncertainty'
    # Oracle maximizes Dice on positives and minimizes predicted area on clean objects.
    utility=np.where(pos[:,None],d,-pp/(512*512))
    actions['oracle']=4+np.argmax(utility[:,4:7],1)
    # Random expectation and shuffled-action expectation for additive object metrics.
    actions['random']=np.tile(np.eye(10)[4:7].mean(0),(n,1))
    actions['shuffle']=np.tile(np.eye(10)[actions['local']].mean(0),(n,1))
    sched={}
    for tag,key in [('gain',priority),('entropy_proxy',uncertainty)]:
        # Fixed pseudorandom ties, unrelated to object ID, ground truth and scores.
        ix=np.lexsort((np.random.default_rng(572).random(n),-key))
        visit=np.zeros(n,dtype=bool);visit[ix[:n//2]]=True
        for policy_name in ('fixed','local'):
            acts=np.where(visit,actions[policy_name],0)
            sched[tag+'_'+policy_name]=acts
    for policy_name in ('fixed','local'):
        sched['random_'+policy_name]=.5*(np.eye(10)[actions[policy_name]]+np.eye(10)[np.zeros(n,int)])
    # Half-budget oracle for mean positive Dice, including the possibility that extra light hurts.
    inc=d[rows,actions['oracle']]-d[:,0]
    order=np.argsort(-inc)
    best=np.zeros(n,int);best[order[:n//2]]=actions['oracle'][order[:n//2]]
    sched['oracle']=best
    def stats(action):
        probs=np.eye(10)[action] if action.ndim==1 else action
        def expect(x):return (probs*x).sum(1)
        alarm=pp>=area
        hit=(tp>0)&alarm
        counts=np.einsum('na,nach->ch',probs,hist,optimize=True)
        return {'dice':expect(d),'alarm':expect(alarm),'hit':expect(hit),
                'gated_dice':expect(d*alarm),'ap':pixel_ap(counts),
                'counts':probs.sum(0),'p':probs}
    return dict(positive=pos,seed=seed,threshold=t,alarm_area=area,oof=policy['val'],
                actions={k:stats(a) for k,a in actions.items()},
                schedules={k:stats(a) for k,a in sched.items()})

def bootstrap(diff):
    rng=np.random.default_rng(88192)
    draws=rng.choice(diff,(10000,len(diff)),replace=True).mean(1)
    return [float(x) for x in np.quantile(draws,[.025,.975])]

def report(runs):
    pos=runs[0]['positive']
    assert all(np.array_equal(a['positive'],pos) for a in runs)
    info=dict(test_instances=len(pos),positive=int(pos.sum()),clean=int((~pos).sum()),
              seeds=[r['seed'] for r in runs],
              levels=[dict(segment_u8=r['threshold'],alarm_pixels=r['alarm_area']) for r in runs],
              oof_positive_dice=[r['oof'].tolist() for r in runs],
              pairs=[list(p) for p in PAIRS])
    for part in ['actions','schedules']:
        details={}
        for name in runs[0][part]:
            a=[r[part][name] for r in runs]
            m=np.stack([v['dice'][pos] for v in a]).mean(1)
            details[name]={'positive_dice':float(m.mean()),'sd':float(m.std(ddof=1)) if len(m)>1 else None,
                'per_seed':m.tolist(),'pixel_ap_256':None if name.startswith('random') or name=='shuffle' else float(np.mean([v['ap'] for v in a])),
                'mean_action_counts':np.stack([v['counts'] for v in a]).mean(0).tolist(),
                'gated_dice':float(np.mean([v['gated_dice'][pos].mean() for v in a])),
                'alarm_recall':float(np.mean([v['alarm'][pos].mean() for v in a])),
                'localized_hit':float(np.mean([v['hit'][pos].mean() for v in a])),
                'clean_false_alarms':[float(v['alarm'][~pos].sum()) for v in a] if (~pos).any() else None}
        info[part]=details
    info['paired_dice']={}
    for a,b in [('local','fixed'),('local','free_pair'),('local','first'),('fixed','first'),
                ('free_pair','free_single'),('oracle','fixed'),('local','whole'),('local','no_axis'),
                ('local','no_mask'),('local','unpaired'),('local','shuffle'),('local','random'),
                ('local','ridge'),('local','orientation'),('local','direct'),('local','fpfn')]:
        diff=np.mean([r['actions'][a]['dice'][pos]-r['actions'][b]['dice'][pos] for r in runs],0)
        info['paired_dice'][a+'-'+b]={'delta':float(diff.mean()),'ci95':bootstrap(diff),
                        'win_tie_loss':[int((diff>1e-9).sum()),int((np.abs(diff)<=1e-9).sum()),int((diff< -1e-9).sum())]}
    return info

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    torch.set_num_threads(3)
    assert not args.out.exists(), 'choose a fresh results path'
    import hashlib
    sign=json.loads((args.folder/'train_lock.json').read_text())
    assert len(sign)==10
    for name,expected in sign.items():
        assert hashlib.sha256((args.folder/name).read_bytes()).hexdigest()==expected
    train=dict(np.load(args.folder/'Train.npz'))
    plans=[]
    for seed in SEEDS:
        dest=args.folder/str(seed)
        plans.append(refit(train,dest,seed))
    test=dict(np.load(args.folder/'Test.npz'))
    assert not set(train['sig'])&set(test['sig'])
    runs=[]
    for seed,pol in zip(SEEDS,plans):
        dest=args.folder/str(seed)
        net=Net().to(args.device,memory_format=torch.channels_last)
        net.load_state_dict(torch.load(dest/'final.pt',weights_only=True,map_location=args.device))
        maps=predict(net,test['x'],args.device)
        np.save(dest/'test_predictions.npy',maps)
        result=offline(test,maps,pol,seed)
        runs.append(result)
        print('evaluated',seed,flush=True)
        (dest/'item_scores.json').write_text(json.dumps(result,default=lambda a:a.tolist(),allow_nan=False))
    info=report(runs)
    args.out.write_text(json.dumps(info,indent=2,allow_nan=False))
    print(info['paired_dice'])
if __name__=='__main__':main()
