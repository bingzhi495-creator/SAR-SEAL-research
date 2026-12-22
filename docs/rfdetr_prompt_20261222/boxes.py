"""Read JPG image-only roster, cache unlabelled continuous box predictions for fixed views."""
from pathlib import Path
import time,sys,json,argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from data import digest,read,save,Archive,roster,NAMES

def extract(args):
    import torch
    from detector import Detector
    torch.set_num_threads(1)
    images=roster(args.root,args.work,args.split,args.manifest)
    db=Archive(args.root)
    store=args.work/'boxes'/args.split
    store.mkdir(exist_ok=True,parents=True)
    for name in args.models:
        if name.startswith(('dino','sat')):
            from det_dino import Detector as Arch
        else:Arch=Detector
        net=Arch(args.work,name)
        p=args.work/(name+'.pth')
        h=digest(p)
        assert any(f.get('lfs',{}).get('oid')==h and name==f['path'].split('/')[-2] for f in read(args.work/'hf.json'))
        for view in args.views:
            size,rot=map(int,view.split('_'))
            out=store/(name+'_'+view+'.json')
            if out.exists():
                old=read(out)
                assert old['weights']==h and len(old['boxes'])==len(images) and old['roster']==NAMES[args.split]
                print('existing',out.name,flush=True)
                continue
            start=time.perf_counter()
            boxes={}
            for i,(iid,f) in enumerate(images.items(),1):
                img=db.image(f)
                b,s=net(img,size,rot)
                assert len(b)==len(s) and np.isfinite(s).all() and np.isfinite(b).all()
                assert ((0<=s)&(s<=1)).all() and ((b>=-.1)&(b<=800.1)).all()
                boxes[str(iid)]=np.column_stack((b,s)).tolist()
                if i in (8,50) or i%200==0:
                    print(name,view,i,round(time.perf_counter()-start,2),round(float(max(s,default=0)),3),flush=True)
            sec=time.perf_counter()-start
            save(out,dict(name=name,size=size,rotation=rot,weights=h,roster=NAMES[args.split],
                          images=len(images),seconds=sec,boxes=boxes))
            print('done',name,view,round(sec,3),flush=True)
        del net
        torch.cuda.empty_cache()
    db.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','work'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--models',nargs='+',required=True)
    p.add_argument('--views',nargs='+',required=True)
    extract(p.parse_args())
