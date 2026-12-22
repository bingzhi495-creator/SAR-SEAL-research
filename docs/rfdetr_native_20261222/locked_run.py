"""Label-free native inference. Preverify current files against a frozen selection."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import sys
import time
import json
import argparse
import numpy as np
from copy import deepcopy
from contextlib import ExitStack
sys.path.insert(0,str(Path(__file__).resolve().parent))
from native_cache import capture,windows,model_for,torch,images,STOCK
from engine import decode_pil_image_bytes,PINS
from boundary import Boundary,modules,digest,read,setup,write
from export import predict,encode_batch
from combine import encode,SETS

MANIFEST='dd42cbf5ef415dc152bab9160c5eb385ea33255d697fba2dddf49917eda3ee1b'


def inputs_for(a):
    if a.split=='dev':
        yield from images(a,'dev')
        return
    assert digest(a.manifest)==MANIFEST
    roster=read(a.manifest)
    assert len(roster)==len(set(row['image_id'] for row in roster))==1962
    with ZipFile(a.archive) as z:
        for row in roster:
            name=row['member']
            assert name.startswith('images/') and name.endswith('.png')
            raw=z.read(name)
            assert sha256(raw).hexdigest()==row['encoded_sha256']
            im,_=decode_pil_image_bytes(raw,draft_size=None)
            assert im.size==(800,800) and sha256(np.asarray(im).tobytes()).hexdigest()==row['decoded_rgb_sha256']
            yield row,im


def verify(a,plan):
    assert digest(a.plan)==a.pin
    if a.split=='test':
        assert a.dev_lock and digest(a.dev_lock)==a.dev_pin
        proof=read(a.dev_lock)
        assert proof['split']=='dev' and proof['plan']==a.pin
        assert proof['arms']['fusion']['sha256']==plan['fusion']['reference']
        for s in ('5202','5203'):
            for key in plan['single']:
                assert proof['arms'][key+'_'+s]['sha256']==plan['dev'][s]['id'][key]
    for name,h in plan['programs'].items():
        assert digest(Path(__file__).resolve().parent/name)==h,name
    base,head=a.work/str(a.seed),a.dest/str(a.seed)/'heads'
    check=plan['models'][str(a.seed)]
    assert check['ema']==PINS[a.seed][1]
    assert digest(base/'sarfit/train.json')==check['training']
    assert digest(base/'sarfit/updates.pt')==check['updates']
    for name in ('image','shuffle'):
        assert digest(head/name/'net.pt')==check[name]
    assert plan['fusion']['policy'] in ('none','half','full','wider','focus','plain','extra','balanced','axes')


def targets(plan,view):
    selected=plan['fusion']['arm']
    return list(dict.fromkeys((plan['single'] if view=='id' else [])+[selected]))


def row(iid,code,rles):
    ids,ranks,scores=code
    return dict(image_id=iid,raw_query_count=164,native_count=100,unmapped_slot1_count=100-len(ids),
                native_ranks=ranks,coco=[dict(image_id=iid,category_id=1,score=s,segmentation=rles[q])
                for q,s in zip(ids,scores,strict=True)])


def flush(rows,patches,locations,nets,arms,streams,counts):
    updates={name:{} for name in arms}
    if patches:
        for i in range(0,len(patches),96):
            data=torch.stack(patches[i:i+96]).contiguous()
            ids=locations[i:i+96]
            xy=np.asarray(ids,dtype=np.int64)[:,2:]
            active={k:v for k,v in nets.items() if any(t.startswith(k) for t in arms)}
            mode='screen' if all(t in ('stock','shuffle','image') for t in arms) else 'augment'
            pred=predict(active,data,mode)
            for name in set(arms)|{'stock'}:
                masks=encode_batch(pred[name][:,0].cpu().numpy(),xy,800)
                for (iid,r,_,_),new in zip(ids,masks,strict=True):
                    if name=='stock':
                        assert new==rows[iid]['coco'][r]['segmentation'],(iid,r)
                    else:
                        updates[name][iid,r]=new
    for name in arms:
        for iid,base in rows.items():
            obj=deepcopy(base)
            for r,d in enumerate(obj['coco']):
                if (iid,r) in updates[name]:d['segmentation']=updates[name][iid,r]
            counts[name]+=len(obj['coco'])
            streams[name].write(encode(obj))
    rows.clear()
    patches.clear()
    locations.clear()


@torch.no_grad()
def run(a):
    plan=read(a.plan)
    verify(a,plan)
    net,prep=model_for(a)
    ops=modules(a.source)
    nets={}
    for name in ('shuffle','image'):
        net2=Boundary(name,ops)
        f=a.dest/str(a.seed)/'heads'/name/'net.pt'
        net2.load_state_dict(torch.load(f,map_location='cpu',weights_only=True),strict=True)
        nets[name]=net2.cuda().eval()
    torch.backends.cuda.matmul.allow_tf32=False
    root=a.out/str(a.seed)
    for view in SETS[plan['fusion']['views']]:
        start=time.perf_counter()
        path=root/view
        path.mkdir(parents=True)
        arms=targets(plan,view)
        count={k:0 for k in arms}
        rows,patches,loc={},[],[]
        total=0
        with ExitStack() as stack:
            streams={}
            for key in arms:
                (path/key).mkdir()
                streams[key]=stack.enter_context((path/key/STOCK).open('xb'))
            for i,(item,image) in enumerate(inputs_for(a),1):
                iid=item['image_id']
                code,rles,full,low=capture(net,prep,image,view,800,True)
                rows[iid]=row(iid,code,rles)
                for (r,y,x),data in windows(image,full,low):
                    patches.append(data)
                    loc.append([iid,r,y,x])
                    total+=1
                if len(loc)>=512:flush(rows,patches,loc,nets,arms,streams,count)
                if i%500==0:print(view,i,total,round(time.perf_counter()-start,1),flush=True)
            if rows:flush(rows,patches,loc,nets,arms,streams,count)
        assert i==(705 if a.split=='dev' else 1962)
        meta=dict(images=i,view=view,seed=a.seed,split=a.split,windows=total,arms={},
                  plan=a.pin,seconds=time.perf_counter()-start)
        for name in arms:
            h=digest(path/name/STOCK)
            if a.split=='dev':
                assert h==plan['dev'][str(a.seed)][view][name],(a.seed,view,name,h)
            meta['arms'][name]=dict(detections=count[name],sha256=h)
        write(path/'verified.json',meta)
        print('verified',view,total,round(meta['seconds'],2),flush=True)
    net.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','work','archive','source','prior','dest','out','plan','manifest'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--pin',required=True)
    p.add_argument('--dev-lock',type=Path)
    p.add_argument('--dev-pin')
    p.add_argument('--seed',type=int,choices=[5202,5203],required=True)
    p.add_argument('--split',choices=['dev','test'],required=True)
    p.set_defaults(size=624,rate=.15,checkpoint='sarfit')
    run(p.parse_args())
