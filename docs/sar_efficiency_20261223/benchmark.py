"""Two mirrored passes with warm-up per profile. Image decoding and checkpoint loading are excluded."""
from pathlib import Path
import sys,gc,time,hashlib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import deploy
from deploy import torch,cv2,read,old,query_data,digest,np
import copy

def timed(model,data,ids):
    sec=[];counts=[]
    for i,(iid,name) in enumerate(ids):
        gray=data.image(name)
        torch.cuda.synchronize()
        begin=time.perf_counter()
        rows=model(gray,iid)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-begin
        assert len(rows)<=100 and all(0<=r['score']<=1 for r in rows)
        if i>=8:sec.append(elapsed);counts.append(len(rows))
    assert len(sec)==64
    return dict(ms=(np.array(sec)*1e3).tolist(),detections=counts,
                fps=1/np.mean(sec),peak_mib=torch.cuda.max_memory_allocated()/2**20)

def run(a):
    deploy.setup()
    plan=deploy.checks(a)
    roster=list(query_data.roster(a.root,a.work,'val').items())
    indices=np.linspace(0,len(roster)-1,72).astype(int)
    sha=hashlib.sha256(indices.astype('<i4').tobytes()).hexdigest()
    assert sha==read(old.RES/'speed_query.json')['sample_sha256']
    images=[roster[i] for i in indices]
    data=query_data.Archive(a.root)
    passes={}
    order=['old','pair_raw','mono_raw','dual2_raw','native_raw','joint','pair_size','mono_size','dual2_size','native_size']
    for turn in (order,order[::-1]):
        for name in turn:
            gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            if name in ('old','joint'):
                opt=copy.copy(a);opt.mode='query' if name=='old' else 'joint'
                net=old.Online(opt)
                n=net.parameters
            else:
                key,method=name.rsplit('_',1)
                net=deploy.Inference(a,plan['models'][key],method=='size')
                n=net.model.parameters
            result=timed(net,data,images)
            del net
            stats=passes.setdefault(name,dict(network=n,coefficients=7 if name in ('old','joint') or name.endswith('size') else 0,passes=[]))
            assert n==stats['network']
            stats['passes'].append(result)
            print(name,len(stats['passes']),round(result['fps'],4),round(result['peak_mib'],1),flush=True)
    data.close()
    for k,v in passes.items():
        a1,a2=v['passes']
        t=np.array(a1['ms']+a2['ms'])
        v.update(fps=1000/np.mean(t),mean_ms=np.mean(t),p95_ms=np.percentile(t,95),median_ms=np.median(t),
                 max_mib=max(a1['peak_mib'],a2['peak_mib']),same_counts=sum(x==y for x,y in zip(a1['detections'],a2['detections'])))
    query_data.save(a.out,dict(plan=a.pin,benchmark=digest(Path(__file__)),sample_sha256=sha,
        device=torch.cuda.get_device_name(),torch=str(torch.__version__),batch=1,images_per_pass=64,warmup=8,
        order=[order,order[::-1]],scope='Native 800x800 gray uint8 through scored COCO RLE. Synchronized. Excludes JPEG decode, weight loading and evaluation.',
        systems=passes))
if __name__=='__main__':
    p=deploy.parser()
    p.add_argument('--disco',type=Path,required=True)
    run(p.parse_args())
