"""Audit completed training outputs and run a Test-free policy interface check."""
from pathlib import Path
import hashlib,json,argparse
import numpy as np
import torch
from segment import SEEDS,STEPS,Net,meta,predict,PAIRS
from policy import LOOKUP,histograms,contribution,fit_policy,decide
from evaluate import confusion,pixel_ap
from sklearn.metrics import average_precision_score

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def verify(folder,seeds):
    z=dict(np.load(folder/'Train.npz'))
    groups,fold,w=meta(z)
    assert np.array_equal(z['ids'],np.sort(z['ids']))
    assert all(hashlib.sha256(im.tobytes()).hexdigest()==s for im,s in zip(z['x'],z['sig']))
    assert all(len(set(fold[g]))==1 and abs(w[g].sum()-1)<1e-9 for g in groups)
    history=[]
    sign={'Train.npz':digest(folder/'Train.npz')}
    for seed in seeds:
        dest=folder/str(seed)
        for name in ['history.json','oof.npy','final.pt']:
            sign[str(seed)+'/'+name]=digest(dest/name)
        h=json.loads((dest/'history.json').read_text())
        assert h['steps']==STEPS and h['seed']==seed and h['fold_sizes']==np.bincount(fold).tolist()
        assert [r['fold'] for r in h['runs']]==[0,1,2,3,-1]
        assert all(len(r['loss'])==STEPS//100 and np.isfinite(r['loss']).all() for r in h['runs'])
        op=np.load(dest/'oof.npy',mmap_mode='r')
        assert op.shape==(len(fold),10,512,512) and op.dtype==np.uint8
        assert (op.max((2,3))>0).all()
        for g in groups:
            if len(g)>1:
                assert np.max(abs(op[g[0]].astype(int)-op[g[1]].astype(int)))<=1
        net=Net()
        net.load_state_dict(torch.load(dest/'final.pt',map_location='cpu',weights_only=True))
        net.eval()
        with torch.no_grad():
            for a,b in PAIRS:
                v=torch.from_numpy(z['x'][:1,[a,b],:64,:64].copy()).float()/255
                assert torch.allclose(net(v),net(v.flip(1)),atol=1e-5)
        pol=fit_policy(z,op,w,seed)
        t=pol['t'];area=pol['area']
        hist=histograms(op,z['y'])
        g,pp,tp,d=confusion(hist,t)
        assert abs(average_precision_score(z['y'][g>0][0].ravel(),op[np.flatnonzero(g)[0],0].ravel())-
                   pixel_ap(hist[np.flatnonzero(g)[0],0]))<1e-7
        for i in range(len(fold)):
            if g[i]==0: continue
            for a in range(4):
                k=LOOKUP[a]
                change,raw,err=contribution(z['y'][i],op[i,k],t,area)
                np.testing.assert_allclose(change.sum(1),d[i,k[1:]]-d[i,a],atol=1e-7)
        # Future lamps, post-shot predictions and labels are not accepted at this interface.
        def choose(xx,yy,maps): return decide(xx[:,0],maps[:,0],pol)[0]
        original=choose(z['x'],z['y'],op)
        xx=z['x'].copy();xx[:,1:]=0
        mm=np.zeros_like(op);mm[:,0]=op[:,0]
        altered=choose(xx,~z['y'],mm)
        assert all(np.array_equal(original[k],altered[k]) for k in original)
        pos=g>0
        bound=float(np.average(d[pos,4:7].max(1),weights=w[pos]))
        history.append(dict(training=h,threshold=t,alarm_pixels=area,oof_positive_dice=pol['val'].tolist(),
                            oof_oracle_501=bound))
        print(seed,'OOF',pol['val'].round(4),'oracle',round(bound,4),'checks OK',flush=True)
    if tuple(seeds)==SEEDS:
        p=folder/'train_lock.json'
        if p.exists():assert json.loads(p.read_text())==sign
        else:p.write_text(json.dumps(sign,indent=2))
    return dict(n=len(fold),unique=len(groups),positive=int(z['y'].any((1,2)).sum()),runs=history)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    parser.add_argument('--out',type=Path)
    a=parser.parse_args()
    torch.set_num_threads(2)
    r=verify(a.folder,a.seeds)
    if a.out:a.out.write_text(json.dumps(r,indent=2))
