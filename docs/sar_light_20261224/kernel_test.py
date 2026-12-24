"""Paired runtime test of equivalent weights on a real train chip batch."""
from pathlib import Path
import sys,argparse,time,copy
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from engine import torch,read,save,digest,load_student,sync,np,Graph
from student import nn
from distill import phase
def expand(net):
    # Same input/output channels and nonlinearities. Embed the spatial filters
    # in otherwise zero dense weights; this is a deployment conversion only.
    pairs=[]
    for parent in net.modules():
        for key,layer in parent.named_children():
            if isinstance(layer,nn.Conv2d) and layer.groups==layer.in_channels==layer.out_channels:
                pairs.append((parent,key,layer))
    for parent,key,l in pairs:
        assert l.bias is None and l.kernel_size==(3,3)
        m=nn.Conv2d(l.in_channels,l.out_channels,3,padding=1,bias=False,device='cuda')
        m.weight.zero_()
        ix=torch.arange(l.in_channels,device='cuda')
        m.weight[ix,ix]=l.weight[:,0]
        setattr(parent,key,m.eval())
    assert len(pairs)==9
    return net.to(memory_format=torch.channels_last)
@torch.inference_mode()
def run(a):
    torch.manual_seed(10401);torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.52)
    cache=phase.table(argparse.Namespace(work=a.night))
    x=phase.batch(cache,argparse.Namespace(size=160,batch=32),2)[0].contiguous(memory_format=torch.channels_last)
    nets={k:load_student(a,k) for k in ['dense','partial','dw']}
    nets['dw_as_dense']=expand(copy.deepcopy(nets['dw']))
    out={}
    for count in (2,16,32):
        item=x[:count]
        pool=torch.cuda.graph_pool_handle()
        def make(net):
            def op(x):
                with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                    return net(x)
            return Graph(item,op,pool)
        graphs={k:make(net) for k,net in nets.items()}
        keys=list(nets)
        def logits(key):return tuple(y.clone().float().sigmoid() for y in graphs[key](item))
        d0,q0=logits('dw');d1,q1=logits('dw_as_dense')
        error=dict(mask_max_abs=float((d0-d1).abs().max()),mask_mae=float((d0-d1).abs().mean()),
                   quality_max_abs=float((q0-q1).abs().max()),flip_05=int(((d0>=.5)!=(d1>=.5)).sum()))
        times={k:[] for k in nets}
        for j in range(30):
            for k in keys[j%4:]+keys[:j%4]:
                start=sync()
                for _ in range(8):graphs[k](item)
                t=(sync()-start)*1000/8
                if j>=6:times[k].append(t)
        result={k:dict(median_ms=float(np.median(t)),mean_ms=float(np.mean(t)),
                       p95_ms=float(np.percentile(t,95))) for k,t in times.items()}
        out[count]=dict(results=result,agreement=error)
        print(count,result,error,flush=True)
    save(a.out,dict(source=digest(Path(__file__)),train=digest(HERE/'results/training.json'),engine=digest(HERE/'engine.py'),
        samples=digest(a.night/'chips/index.json'),batches=out,params={k:sum(p.numel() for p in net.parameters()) for k,net in nets.items()}))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('private','night','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
