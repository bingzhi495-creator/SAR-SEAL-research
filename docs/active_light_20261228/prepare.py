"""Extract only the predeclared images from a local CSEM-MISD v0.2.0 tar.gz.
Use --stage Train before development. Test is only decoded after freezing.
"""
import argparse, hashlib, json, tarfile, re
from pathlib import Path
import numpy as np
import cv2

SOURCES = {"washer":"fb7149e17d4a7f723bc34858fef683bc","screw":"3c2c97d986be8475877ecff1b43ddc0d",
           "gear":"9a896591ff69fc0d64ee93458e6ad924"}
LIGHTS = ['501','504','507','510']

def run(path, out, stage):
    name = path.name.split('.')[0]
    digest = hashlib.md5()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(2**20),b''): digest.update(b)
    assert digest.hexdigest()==SOURCES[name], 'Check official archive version and integrity'
    samples = {}
    with tarfile.open(path,'r|gz',bufsize=2**20) as tar:
        for obj in tar:
            p = Path(obj.name)
            if not obj.isfile(): continue
            if p.name in ('light_vectors.csv','light_intensities.csv'):
                lines=tar.extractfile(obj).read().decode().splitlines()
                print(p.name,[lines[(int(k[0])-1)*12+int(k[1:])] for k in LIGHTS])
            if p.parts[-3:-2] != (stage,) or p.suffix!='.png': continue
            key=p.stem.rsplit('_',1)[-1]
            if key not in LIGHTS+['mask']: continue
            pid=p.parent.name
            record=samples.setdefault(pid,{})
            assert key not in record
            im=cv2.imdecode(np.frombuffer(tar.extractfile(obj).read(),np.uint8),0)
            assert im.shape==(512,512)
            record[key]=im
    ids=sorted(samples)
    # v0.2.0 archives can differ from the counts on the landing page.
    # Retain the complete released split, never fill missing IDs with unlabeled data.
    assert len(ids) in ([32] if stage=='Train' else [18,38]),(name,stage,len(ids))
    x=np.array([[samples[i][k] for k in LIGHTS] for i in ids])
    # The annotation is *_mask.png, not the automatic object outline *_segmentation.png.
    y=np.array([samples[i]['mask']>=128 if 'mask' in samples[i] else np.zeros((512,512),bool) for i in ids])
    missing=sum('mask' not in samples[i] for i in ids)
    assert y.any((1,2)).sum()==(len(y) if name=='washer' else len(y)//2)
    assert not missing, 'Absent masks need to be checked against official annotations'
    sig=np.array([hashlib.sha256(a.tobytes()).hexdigest() for a in x])
    from collections import defaultdict
    groups=defaultdict(list)
    for i,h in enumerate(sig): groups[h].append((ids[i],int(y[i].sum())))
    print('same_views', [g for g in groups.values() if len(g)>1])
    print('data',x.shape,x.dtype,x.mean(),x.std())
    out.mkdir(exist_ok=True,parents=True)
    if stage=='Test':
        train=np.load(out/'Train.npz')
        assert not set(ids)&set(train['ids'])
        assert not set(sig)&set(train['sig'])
    np.savez(out/(stage+'.npz'),ids=np.array(ids),x=x,y=y,sig=sig)
    print(name,stage,'n',len(ids),'positive',int(y.any((1,2)).sum()),'mean fraction',y.mean())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--stage',choices=['Train','Test'],default='Train')
    a=p.parse_args()
    run(a.archive,a.out,a.stage)
