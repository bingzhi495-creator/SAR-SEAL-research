"""Use the same 72-image validation sample as benchmark.py, including RLE."""
from pathlib import Path
import sys,hashlib,argparse,time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import replay as model

def run(a):
    torch.set_num_threads(1)
    model.cv2.setNumThreads(1)
    files=list(model.roster(a.root,a.work,'val').items())
    images=model.Images(a.root)
    idx=np.linspace(0,len(files)-1,72).astype(int)
    pin=hashlib.sha256(idx.astype('<i4').tobytes()).hexdigest()
    assert pin==model.json.loads((model.HERE/'results/speed.json').read_bytes())['systems']['base_edge']['sample_sha256']
    results={}
    for name in model.TAGS:
        net,item=model.setup(a,name)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times=[]
        for j,k in enumerate(idx):
            i,n=files[k]
            pix=images(n)
            torch.cuda.synchronize()
            t=time.perf_counter()
            model.segment(net,pix,i)
            torch.cuda.synchronize()
            if j>=8:times.append(1000*(time.perf_counter()-t))
        results[name]=dict(weights_sha256=item['weights_sha256'],parameters=item['parameters'],
            fps=1000/np.mean(times),mean_ms=np.mean(times),median_ms=np.median(times),
            p95_ms=np.percentile(times,95),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        print(name,results[name]['fps'],flush=True)
        del net
        torch.cuda.empty_cache()
    model.save(a.out,dict(split='val',warmup=8,images=64,sample_sha256=pin,device=torch.cuda.get_device_name(),
        versions=item['versions'],source_sha256=model.digest(Path(__file__)),results=results))
    print('DONE',flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('root','work','mm','out'):cli.add_argument('--'+k,type=Path,required=True)
    run(cli.parse_args())
