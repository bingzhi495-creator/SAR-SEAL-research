"""Independent recomputation from held-out arrays. Run after evaluate.py and controls.py."""
import json,argparse,itertools
import numpy as np
from pathlib import Path
from sklearn.metrics import average_precision_score

def ci(diff):
    r=np.random.default_rng(88192)
    values=diff[r.integers(0,len(diff),(10000,len(diff)))].mean(1)
    return np.quantile(values,[.025,.975]).tolist()

def check(path,summary,control):
    z=dict(np.load(path/'Test.npz'))
    train=dict(np.load(path/'Train.npz'))
    for j in range(4):
        seen={image.tobytes() for image in train['x'][:,j]}
        new={image.tobytes() for image in z['x'][:,j]}
        assert not seen & new and len(new)==len(z['x'])
    ground=z['y']
    pos=ground.any((1,2));n=len(ground)
    masks=ground.sum((1,2))
    checks=0;all_d=[];all_actions=[];aps=[];all_alarm=[]
    for k,s in enumerate(summary['seeds']):
        dest=path/str(s)
        row=json.loads((dest/'item_scores.json').read_text())
        arrays=np.load(dest/'test_predictions.npy',mmap_mode='r')
        plain=np.load(dest/'plain_predictions.npy',mmap_mode='r')
        t=summary['levels'][k]['segment_u8'];limit=summary['levels'][k]['alarm_pixels']
        d=np.zeros((n,10));alarm=np.zeros_like(d);ap=np.zeros_like(d)
        for i,y in enumerate(ground):
            for a,m in enumerate(arrays[i]):
                p=m>=t
                d[i,a]=2*(p & y).sum()/max(1,masks[i]+p.sum())
                alarm[i,a]=p.sum()>=limit
                if a in [0,4,5,6] and pos[i]:
                    ap[i,a]=average_precision_score(y.ravel(),m.ravel())
        all_d.append(d);all_alarm.append(alarm)
        for name,item in row['actions'].items():
            act=np.array(item['p'])
            assert np.allclose(act.sum(1),1) and (act>=0).all()
            if name=='local':assert (act[:,4:7].sum(1)==1).all()
            score=(act*d).sum(1)
            assert np.allclose(score,item['dice'])
            assert np.allclose((act*alarm).sum(1),item['alarm'])
            assert np.isclose(score[pos].mean(),summary['actions'][name]['per_seed'][k])
            checks+=1
        acts={tag:np.array(row['actions'][tag]['p']) for tag in ['first','fixed','local','oracle','shuffle']}
        all_actions.append(acts)
        aps.append({tag:(ap[pos]*a[pos]).sum(1) for tag,a in acts.items()})
        assert np.isclose(summary['actions']['oracle']['per_seed'][k],d[pos,4:7].max(1).mean())
        oof=summary['oof_positive_dice'][k]
        assert (acts['fixed'][:,4+np.argmax(oof[4:7])]==1).all()
        # Verify primary input ablation against independent sklearn ranks.
        macro=np.mean([average_precision_score(y.ravel(),m.ravel()) for y,m in zip(ground[pos],plain[pos,5])])
        assert np.isclose(macro,control['metrics']['plain_501_507']['macro_seeds'][k])
    stats={}
    for a,b in [('local','fixed'),('fixed','first'),('local','shuffle'),('oracle','fixed')]:
        diff=np.mean([((ac[a]-ac[b])*d).sum(1)[pos] for ac,d in zip(all_actions,all_d)],0)
        ref=summary['paired_dice'][a+'-'+b]
        assert np.isclose(diff.mean(),ref['delta']) and np.allclose(ci(diff),ref['ci95'])
        apdiff=np.mean([v[a]-v[b] for v in aps],0)
        stats[a+'-'+b]={'delta_macro_ap':float(apdiff.mean()),'ci95':ci(apdiff)}
    # Descriptive diagnostics, never used to fit a policy.
    nswitched=[];regrets=[];correct=[];newfalse=[];repaired=[]
    for ac,d,alarm in zip(all_actions,all_d,all_alarm):
        chosen=ac['local'].argmax(1);fixed=ac['fixed'].argmax(1)
        nswitched.append(int((chosen[pos]!=fixed[pos]).sum()))
        best=d[:,4:7].max(1);top=d[np.arange(n),chosen]
        regrets.append(float((best-top)[pos].mean()))
        correct.append(int((top[pos]>=best[pos]-1e-9).sum()))
        nf=alarm[np.arange(n),chosen][~pos];of=alarm[np.arange(n),fixed][~pos]
        newfalse.append(int(((of==0)&(nf==1)).sum()))
        repaired.append(int(((of==1)&(nf==0)).sum()))
    return dict(checked_actions=checks,distinct_test_inputs=n,positive=int(pos.sum()),switched=nswitched,
                oracle_hits_with_ties=correct,oracle_regret=regrets,paired_ap=stats,
                new_false_alarms=newfalse if (~pos).any() else None,
                removed_false_alarms=repaired if (~pos).any() else None)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('prefix')
    a=p.parse_args()
    r=check(a.folder,json.loads(Path(a.prefix+'_result.json').read_text()),
            json.loads(Path(a.prefix+'_controls.json').read_text()))
    Path(a.prefix+'_audit.json').write_text(json.dumps(r,indent=2))
    print(r)
