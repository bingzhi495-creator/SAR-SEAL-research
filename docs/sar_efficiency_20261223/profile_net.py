"""Compare online detector and shape extraction with offline caches on validation images."""
from pathlib import Path
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from network import Network,old,query_data,torch,h,np,read
import cv2

def main(a):
    torch.set_num_threads(1);cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.60)
    model=Network(a,a.arm)
    print(model.npar,model.parameters,flush=True)
    t=read(a.folder/'boxes.json')['data']
    files=query_data.roster(a.root,a.work,'val')
    reader=query_data.Archive(a.root)
    stats=[]
    ref=np.load(a.folder/'main/p.npy',mmap_mode='r')
    p=np.load(a.query)
    offsets=dict(zip(t,np.cumsum([0]+[len(row) for row in t.values()])))
    for mode in ('all','dual2','native'):
        err=[]
        for j,i in enumerate(np.linspace(0,len(files)-1,20).astype(int)):
            iid=list(files)[i];key=str(iid)
            x=reader.image(files[iid])
            boxes,q=model.extract(x,mode,stats)
            if mode=='all':
                k=offsets[key];n=len(q)
                if len(t[key])!=n:print('count mismatch',iid,len(t[key]),n,flush=True)
                elif n:err.append([np.max(np.abs(np.array(t[key])-boxes)),np.max(abs(q-p[k:k+n])),
                     np.mean(abs(h.fields.astype(float)-ref[k:k+n]))])
        print(mode,'stage ms',np.round(np.mean(stats[4:],0)*1000,2),'max error boxes/query/mean masks',
            np.max(err,0) if err else None,flush=True)
        stats.clear()
    reader.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('night','work','bank','root','model','query','folder'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--arm',required=True)
    main(p.parse_args())
