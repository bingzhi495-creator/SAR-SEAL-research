"""Aggregate the completed, immutable replay results. Needs only the Python standard library."""
from pathlib import Path
import argparse,csv,hashlib,json,statistics as stats
HERE=Path(__file__).resolve().parent
R=HERE/'results'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load(name):return json.loads((R/(name+'.json')).read_bytes())
def pin(name):return sha(R/(name+'.json'))
def dump_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader();writer.writerows(rows)
def compare(r,ref):
    return dict(fps_gain_pct=100*(r['fps']/ref['fps']-1),
                ms_saved_pct=100*(1-r['mean_ms']/ref['mean_ms']),
                p95_saved_pct=100*(1-r['p95_ms']/ref['p95_ms']))
def main(c):
    s,t=load('speed'),load('compare')
    d,g=load('decision'),load('gate')
    val=load('val');v=val['results']
    assert s['source']==sha(HERE/'bench.py') and t['source']==sha(HERE/'deployment.py')
    assert t['engine']==s['engine']==sha(HERE/'engine.py')
    assert s['validation']==t['sample'] and s['images']==t['images']==64
    assert s['train']==pin('training') and s['timing']==sha(HERE/'timing_base.py')
    assert pin('gate')==t['gate'] and pin('speed')==d['speed']
    assert pin('val')==d['validation'] and val['predictions']==pin('val_pred')==g['input']
    assert d['source']==val['source']==sha(HERE/'assess_runs.py')
    assert d['choice']=='half_trim' and g['selected']=='quiet25'
    assert sha(HERE/'switch.py')==g['switch'] and g['source']==sha(HERE/'routing_score.py')
    assert val['check']=={'same':552,'images':552} and v['graph']==v['base']
    assert load('val_pred')['hashes']['base']==load('val_pred')['hashes']['graph']
    assert load('test_pred')['decision']==load('profile')['plan']
    assert d['runs']==list(load('test_pred')['hashes'])
    assert load('sharing')['params']==t['results']['shared']['params']
    assert load('sharing')['source']==sha(HERE/'share.py')
    v['adaptive']=g['results']['quiet25']
    scores=[];files=['speed','compare','decision','gate','val','val_pred','test_pred','sharing','shared_val','shared_test','training','kernel','profile']
    labels=None
    for j in range(3):
        f,u='test%d'%j,'route%d'%j
        files.extend([f,u]);a,b=load(f),load(u)
        assert a['source']==d['source'] and b['source']==g['source']
        assert a['rep']==b['rep']==j and a['predictions']==b['input']==pin('test_pred')
        assert a['replay']==b['replay']==sha(HERE/'score_replay.py')
        assert a['decision_lock']==b['decision_lock']==pin('decision')
        assert b['selected']=='quiet25' and b['gate']==pin('gate')
        assert a['labels']==b['labels'] and labels in (None,a['labels'])
        labels=a['labels']
        assert b['quick']['quiet25']==319 and a['results']['graph']==a['results']['base']
        rows=a['results'];rows['adaptive']=b['results']['quiet25']
        scores.append(rows)
    keys=list(scores[0])
    assert all(set(keys)==set(r) for r in scores)
    for split,ref in [('val',v),('test',scores[0])]:
        doc=load('shared_'+split)
        assert doc['stage']==split and doc['rep']==0 and doc['input']==pin('sharing')
        assert doc['labels']==(val['labels'] if split=='val' else labels)
        assert doc['replay']==sha(HERE/'score_replay.py') and doc['decision_lock']==pin('decision')
        ref['shared']=doc['results']['shared']
    mu={};dev={}
    for k in keys:
        mu[k]={m:stats.mean([r[k][m] for r in scores]) for m in scores[0][k]}
        dev[k]={m:stats.stdev([r[k][m] for r in scores]) for m in scores[0][k]}
    raw=[dict(split=sp,rep=rep,variant=k,**r) for sp,rep,x in [('val',0,v)]+[('test',j,r) for j,r in enumerate(scores)] for k,r in x.items()]
    timing=[]
    for n,data in enumerate((s,t),1):
        ref=data['results']['base']
        for k,r in data['results'].items():
            if k in s['results']:assert r['params']==s['results'][k]['params']
            assert abs(1000/r['mean_ms']-r['fps'])<1.e-6
            acc=mu.get(k,{});sd=dev.get(k,{});reps=3 if acc else 0
            if k=='shared':acc=scores[0][k];reps=1
            timing.append(dict(round=n,variant=k,**r,**compare(r,ref),val_AP=v.get(k,{}).get('AP'),
                     historical_repeats=reps,AP_sd=sd.get('AP'),**acc))
    result=dict(source=sha(Path(__file__)),files={k:pin(k) for k in files},
        dataset='HRSID JPG',n_val=552,n_test=1962,n_test_instances=5922,large_gt=76,
        repeats='Three large-ship specialists on one common primary. Shared is first weights only.',
        mean=mu,sample_sd=dev,shared_s0=scores[0]['shared'],
        delta_shared_vs_half_trim_s0={m:z-scores[0]['half_trim'][m] for m,z in scores[0]['shared'].items()},
        runtime_delta={str(i):{r['variant']:{k:r[k] for k in ('fps_gain_pct','ms_saved_pct','p95_saved_pct')}
                      for r in timing if r['round']==i} for i in (1,2)})
    if c.csv:
        c.csv.mkdir(parents=True,exist_ok=True)
        dump_csv(c.csv/'speed.csv',timing)
        dump_csv(c.csv/'runs.csv',raw)
    data=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if c.out.exists():assert c.out.read_bytes()==data.encode('utf-8')
    else:c.out.write_bytes(data.encode('utf-8'))
    print('checked',len(files),'inputs,',len(raw),'quality rows,',len(timing),'timing rows')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--csv',type=Path)
    p.add_argument('--out',type=Path,default=R/'summary.json')
    main(p.parse_args())
