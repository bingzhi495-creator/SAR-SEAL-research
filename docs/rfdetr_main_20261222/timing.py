"""Single-image FP32 inference timings, preprocessed FIT inputs, no file IO in timings."""
from pathlib import Path
import sys
import json
import time
import gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from integrate import IntegratedRFDETR, torch, load, parser, modules, sha, encode
from train import fit_rows, sample


@torch.no_grad()
def run(a):
    db,rows=fit_rows(a.root)
    chosen=rows[:32]
    ops=modules(a.source)
    model,prep=load(a)
    batches=[prep(sample(a.root,db,r)[0]) for r in chosen]
    assert len(batches)==32
    cfg={'base':(None,'base','none'),'direct_plain65':(None,'lie','plain'),
         'plain_plain65':('offset/a2-plainO','lie','plain'),'ps_plain65':('offset/a2-psO','lie','plain')}
    report=dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),seed=a.seed,
                inputs=len(batches),order=sha(encode([r['image_id'] for r in chosen])),
                warmup=8,passes=2,precision='fp32',batch_size=1,
                scope='Synchronized wall time for forward including finite checks. No preprocessing, top-k, resize or export.',
                metrics={})
    order=list(cfg)
    if a.seed==5203:
        order.reverse()
    for tag in order:
        net=IntegratedRFDETR(model,ops,a.work/str(a.seed),*cfg[tag],alpha=.65)
        gc.collect()
        for j in range(8):
            net(batches[j])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        steady=torch.cuda.memory_allocated()
        times=[]
        for seq in [batches,list(reversed(batches))]:
            for b in seq:
                start=time.perf_counter()
                y=net(b)
                torch.cuda.synchronize()
                times.append(1000*(time.perf_counter()-start))
                del y
        peak=torch.cuda.max_memory_allocated()
        result=dict(median_ms=float(np.median(times)),p90_ms=float(np.percentile(times,90)),
                    mean_ms=float(np.mean(times)),resident_mib=steady/2**20,
                    peak_mib=peak/2**20,increment_mib=(peak-steady)/2**20,raw_ms=times)
        report['metrics'][tag]=result
        print(tag,result['median_ms'],result['peak_mib'],flush=True)
        net.close()
        del net
    with a.out.open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    p=parser()
    for name in ('source','out'):
        p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
