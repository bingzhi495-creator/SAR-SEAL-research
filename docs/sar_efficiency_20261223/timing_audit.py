"""Verify mirrored single-image timings. Intervals describe only this validation sample."""
from pathlib import Path
import json, argparse, hashlib
import numpy as np

def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(a):
    benchmark=read(a.source)
    assert benchmark['images_per_pass']==64 and benchmark['warmup']==8 and benchmark['batch']==1
    assert benchmark['order'][0]==benchmark['order'][1][::-1]
    models=benchmark['systems']
    assert set(benchmark['order'][0])==set(models)
    rnd=np.random.default_rng(20261223)
    weights=np.vstack([np.ones(64),rnd.multinomial(64,np.ones(64)/64,size=4000)])
    rates={};report={}
    for k,m in models.items():
        times=np.array([row['ms'] for row in m['passes']])
        assert times.shape==(2,64) and np.all(times>0)
        assert abs(1000/times.mean()-m['fps'])<1e-10
        assert abs(np.percentile(times,95)-m['p95_ms'])<1e-10
        rates[k]=64000/(weights@times.mean(axis=0))
        report[k]=dict(individual_fps=[1000/t.mean() for t in times],p95_ms=m['p95_ms'],
            fps=m['fps'],network_parameters=m['network'],fitted_coefficients=m['coefficients'],
            peak_allocated_mib=m['max_mib'],identical_counts=m['same_counts'])
    for k in models:
        ratios=rates[k]/rates['old']
        report[k]['vs_old']=dict(ratio=ratios[0],lo=np.quantile(ratios[1:],.025),hi=np.quantile(ratios[1:],.975),
            parameters_removed=models['old']['network']-models[k]['network'])
        print(k,round(report[k]['fps'],4),round(ratios[0],4),models[k]['same_counts'])
    with a.out.open('x',encoding='utf8',newline='\n') as f:
        json.dump(dict(input=digest(a.source),code=digest(Path(__file__)),seed=20261223,draws=4000,
            method='Average two latencies per image and resample the same 64 image positions across all models. 95 percent percentile ratios, conditional on two timed runs. Excludes device variation and correlations between images.',
            results=report),f,allow_nan=False,indent=2)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
