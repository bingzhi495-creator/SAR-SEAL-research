"""Frozen in-sample detector proposals, exclusively on the training split."""
from pathlib import Path
import sys,time,argparse
DOCS=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(DOCS/'sar_night_20261223'))
import det_experiment as det
import torch,numpy as np
from crops import roster,NAMES,read,digest,save

@torch.inference_mode()
def main(a):
    assert not a.out.exists()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.52)
    cache=a.work/'cnn/train'
    m=read(cache/'train.json')
    ids=roster(a.root,a.work,'train')
    assert m['names']==NAMES['train'] and len(m['ids'])==len(ids)==3090 and set(m['ids'])==set(ids)
    assert m['source']==det.TRAIN and m['instances']==9127
    assert digest(cache/'images.npy')==m['files']['images.npy']
    gray=np.load(cache/'images.npy',mmap_mode='r')
    folder=a.night/'d_base_8201'
    net=det.load(folder).to('cuda',memory_format=torch.channels_last)
    start=time.perf_counter()
    data={}
    for idx,i in enumerate(m['ids']):
        x=np.array(gray[idx],copy=True)
        views=det.inference.detect_views(net,x,(800,),4)
        data[str(i)]=det.inference.fuse(list(views.values()))
        if idx%250==0:print(idx,round(time.perf_counter()-start,2),flush=True)
    assert len(data)==3090
    n=sum(map(len,data.values()))
    save(a.out,dict(data=data,meta=dict(split='train',roster=NAMES['train'],cache=digest(cache/'train.json'),
        detector='d_base_8201',views=4,count=n,source=digest(Path(__file__)),weights=digest(folder/'ema.pt'))))
    print('VERIFIED',n,digest(a.out),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','night','root','out'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
