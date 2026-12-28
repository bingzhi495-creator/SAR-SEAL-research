"""Secondary pre-Test controls on input features and exposure count.
Full-Train matched seeds. No per-ablation threshold selection. Only ranks are compared.
"""
import argparse, time, json
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
import segment
from policy import histograms
from evaluate import pixel_ap,bootstrap
from segment import SEEDS,STEPS,meta,PAIRS

class Plain(segment.Net):
    def forward(self,x):
        # Symmetric 4-channel control, with the last two channels containing no extra local information.
        z=x.sqrt()
        s=z.sum(1)*2-1
        d=(z[:,0]-z[:,1]).abs()*4
        inp=torch.stack((s,d,(s+d)*.5,(s-d)*.5),1)
        a=self.a(inp.contiguous(memory_format=torch.channels_last))
        b=self.b(F.max_pool2d(a,2));c=self.c(F.max_pool2d(b,2));d=self.d(F.max_pool2d(c,2))
        def up(t,u):return torch.cat((F.interpolate(t,scale_factor=2,mode='nearest'),u),1)
        return self.out(self.upa(up(self.upb(up(self.upc(up(d,c)),b)),a)))[:,0].float()

def train(path,device):
    z=dict(np.load(path/'Train.npz'))
    _,fold,w=meta(z)
    original=segment.Net
    try:
        segment.Net=Plain
        for seed in SEEDS:
            tick=time.perf_counter()
            dest=path/str(seed)
            hist=json.loads((dest/'history.json').read_text())
            assert hist['steps']==STEPS and hist['seed']==seed
            if (dest/'plain.json').exists():
                raise FileExistsError('Use fresh output for a new trial')
            net,loss=segment.fit(z,np.arange(len(fold)),w,seed,device,STEPS)
            assert sum(p.numel() for p in net.parameters())==hist['parameters']
            torch.save(net.state_dict(),dest/'plain.pt')
            rec=dict(seed=seed,steps=STEPS,loss=loss,seconds=round(time.perf_counter()-tick,2))
            print(rec,flush=True)
            (dest/'plain.json').write_text(json.dumps(rec,indent=2))
    finally:
        segment.Net=original

def compare(path,device,out):
    assert not out.exists()
    test=dict(np.load(path/'Test.npz'))
    y=test['y'];pos=y.any((1,2))
    scores={};pooled={};history=[]
    for seed in SEEDS:
        dest=path/str(seed)
        history.append(json.loads((dest/'plain.json').read_text()))
        full=np.load(dest/'test_predictions.npy',mmap_mode='r')
        net=Plain().to(device,memory_format=torch.channels_last)
        net.load_state_dict(torch.load(dest/'plain.pt',map_location=device,weights_only=True))
        raw=segment.predict(net,test['x'],device)
        np.save(dest/'plain_predictions.npy',raw)
        for group,q in [('plain',raw),('contrast',full)]:
            h=histograms(q,y)
            stacked=np.rint(q[:,4:].mean(1)).astype('uint8')
            # Four real illuminations, six pair forwards. Retain only this ensemble's histograms.
            ensemble=np.array([[np.bincount(u.ravel(),minlength=256),
                                 np.bincount(u[t],minlength=256)] for u,t in zip(stacked,y)])
            for name,columns in [('501',h[:,:1]),('501_507',h[:,5:6]),
                                  ('mean_pairs',h[:,4:]),('four_ensemble',ensemble[:,None])]:
                tag=group+'_'+name
                per=np.array([[pixel_ap(bin_counts) for bin_counts in row] for row in columns[pos]])
                pooled.setdefault(tag,[]).append(float(np.mean([pixel_ap(c) for c in columns.sum(0)])))
                scores.setdefault(tag,[]).append(per.mean(1))
    results={'training':history,'metrics':{},'paired_macro_ap':{}}
    for tag,values in scores.items():
        a=np.array(values)
        results['metrics'][tag]=dict(positive_macro_ap=float(a.mean()),macro_seeds=a.mean(1).tolist(),
                       pooled_pixel_ap=float(np.mean(pooled[tag])),pooled_seeds=pooled[tag])
    for a,b in [('contrast_501_507','plain_501_507'),('contrast_mean_pairs','plain_mean_pairs'),
                ('contrast_501','plain_501'),('contrast_four_ensemble','contrast_mean_pairs'),
                ('contrast_501_507','contrast_501'),('contrast_four_ensemble','contrast_501_507')]:
        delta=np.mean(scores[a],0)-np.mean(scores[b],0)
        results['paired_macro_ap'][a+'-minus-'+b]=dict(delta=float(delta.mean()),ci95=bootstrap(delta))
    out.write_text(json.dumps(results,indent=2,allow_nan=False))
    print(results['paired_macro_ap'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--compare',type=Path)
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    torch.set_num_threads(3)
    if args.compare: compare(args.folder,args.device,args.compare)
    else: train(args.folder,args.device)
