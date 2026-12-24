"""Inference with fixed and adaptive costs, optional mask sharing and kernel controls."""
from pathlib import Path
import sys,argparse,contextlib
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from engine import Engine,GraphHead,torch,np,read,save,digest,SPECS,sync,p,v
from timing_base import inputs,args,cv2
from switch import dispatch
from kernel_test import expand
import copy,hashlib
R=HERE/'results'
EXTRA=('adaptive','shared','bucket','diagonal')
def check():
    decision=read(R/'decision.json');gate=read(R/'gate.json')
    assert decision['choice']=='half_trim' and gate['selected']=='quiet25'
    assert digest(HERE/'switch.py')==gate['switch']
    assert digest(HERE/'engine.py')==read(R/'speed.json')['engine']
    assert decision['speed']==digest(R/'speed.json')
    return gate['options'][gate['selected']]
class Pad(torch.nn.Module):
    def __init__(self,graph):
        super().__init__();self.graph=graph;self.eval()
    def forward(self,x):
        n=len(x);cap=max(2,1<<(n-1).bit_length())
        if n==cap:return self.graph(x)
        padded=x.new_zeros((cap,*x.shape[1:])).contiguous(memory_format=torch.channels_last)
        padded[:n].copy_(x)
        return tuple(y[:n] for y in self.graph(padded))
class Deploy:
    def __init__(self,a,keys):
        self.spec=check()
        self.required=set(keys)
        self.keys=set(k for k in keys if k in SPECS)
        if 'shared' in keys or 'adaptive' in keys:self.keys.add('half_trim')
        if 'adaptive' in keys:self.keys.add('quick')
        if 'bucket' in keys or 'diagonal' in keys:self.keys.add('dw')
        self.net=Engine(a,sorted(self.keys))
        self.alt={}
        if 'bucket' in keys:self.alt['bucket']=Pad(self.net.graphs['dw'])
        if 'diagonal' in keys:
            with torch.no_grad():self.alt['diagonal']=GraphHead(expand(copy.deepcopy(self.net.heads['dw'])),self.net.pool)
        if keys==['shared']:
            self.net.ref.scale.mask=self.net.heads['teacher']
    def params(self,k):
        if k in SPECS:return self.net.params(k)
        count=lambda net:sum(t.numel() for t in net.parameters())
        if k=='adaptive':return self.net.params('half_trim')
        if k=='shared':return self.net.params('half_trim')-count(self.net.heads['teacher'])
        return self.net.params('dw')-count(self.net.heads['dw'])+count(self.alt[k])
    @torch.inference_mode()
    def prime(self):
        self.net.prime(sorted(self.keys))
        if 'diagonal' in self.alt:
            for n in [2,4,8,16,32,64]:
                x=torch.zeros((n,5,160,160),device='cuda').contiguous(memory_format=torch.channels_last)
                self.alt['diagonal'](x)
        sync()
    @torch.inference_mode()
    def predict(self,g,i,k):
        if k in SPECS:return self.net.infer(g,i,k)
        if k=='adaptive':return self.net.infer(g,i,dispatch(g,self.spec))
        if k=='shared':
            prev=self.net.ref.scale.mask
            try:
                self.net.ref.scale.mask=self.net.heads['teacher']
                return self.net.infer(g,i,'half_trim')
            finally:self.net.ref.scale.mask=prev
        prev=self.net.graphs['dw']
        try:
            self.net.graphs['dw']=self.alt[k]
            return self.net.infer(g,i,'dw')
        finally:self.net.graphs['dw']=prev

def compare(a):
    keys=['base','graph','half_trim','quick','adaptive','shared','dw','bucket','diagonal']
    net=Deploy(a,keys)
    imgs,h=inputs(a);net.prime()
    seconds={k:[] for k in keys}
    checks={k:[0,0,0,0.] for k in ('graph','bucket','diagonal')}
    count=0
    for j,(i,g) in enumerate(imgs):
        out={}
        for k in keys[j%len(keys):]+keys[:j%len(keys)]:
            t=sync();out[k]=net.predict(g,i,k);dt=sync()-t
            assert all(x['image_id']==i and 0<=x['score']<=1 for x in out[k])
            if j>=8:seconds[k].append(dt)
        arm=dispatch(g,net.spec)
        assert out['adaptive']==out[arm]
        if j>=8:count+=int(arm=='quick')
        for k,r in checks.items():
            ref=out['base' if k=='graph' else 'dw'];rows=out[k]
            r[0]+=len(ref);r[1]+=len(rows)
            for x,y in zip(ref,rows):
                r[2]+=int(x['segmentation']==y['segmentation'])
                r[3]=max(r[3],abs(x['score']-y['score']))
        if j%12==11:print(j+1,{k:round(1000*float(np.mean(t)),1) for k,t in seconds.items()},flush=True)
    result={k:dict(params=net.params(k),fps=64/sum(t),mean_ms=1000*sum(t)/64,
                 median_ms=1000*float(np.median(t)),p95_ms=1000*float(np.percentile(t,95))) for k,t in seconds.items()}
    save(a.out,dict(source=digest(Path(__file__)),gate=digest(R/'gate.json'),engine=digest(HERE/'engine.py'),
          check_72=checks,sample=h,images=64,warmup=8,order='cyclic',n_quick=count,results=result))

def cli():
    c=argparse.ArgumentParser()
    for k in ('night','model','bank','cache','private','out','image','root','work'):
        c.add_argument('--'+k,type=Path,required=k not in ('root','work','image','private'))
    c.add_argument('--variant',choices=list(SPECS)+list(EXTRA),default='half_trim')
    return c
if __name__=='__main__':
    a=cli().parse_args()
    if a.image:
        g=cv2.imdecode(np.fromfile(a.image,'u1'),0)
        assert g is not None and g.shape==(800,800)
        net=Deploy(a,[a.variant])
        out=net.predict(g,0,a.variant)
        save(a.out,out)
        print(a.variant,net.params(a.variant),len(out))
    else:compare(a)
