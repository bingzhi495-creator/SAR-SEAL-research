"""Create private train/validation/test assignments with no exact pixel crossover."""
from pathlib import Path
import argparse,json,hashlib,cv2,numpy as np
import shutil

def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
    with p.open('x',encoding='utf8',newline='\n') as f:json.dump(d,f,ensure_ascii=False,allow_nan=False,indent=2)
def subset(db,names):
    imgs=[r for r in db['images'] if r['file_name'] in names]
    ids={r['id'] for r in imgs}
    return dict(db,images=imgs,annotations=[r for r in db['annotations'] if r['image_id'] in ids])

def main(a):
    ssdd=a.name=='ssdd'
    src=a.root/('ssdd' if ssdd else 'rsdd')
    dest=a.out/a.name
    dest.mkdir()
    images=dest/'images';images.mkdir()
    full=read(src/('train.json' if ssdd else 'dev.json'))
    test=read(src/'test.json')
    hash_by_file={}
    for db in (test,full):
        for r in db['images']:
            name=r['file_name']
            assert Path(name).name==name and name not in hash_by_file
            p=src/'images'/name
            gray=cv2.imdecode(np.frombuffer(p.read_bytes(),'u1'),0)
            assert gray.shape==(r['height'],r['width'])
            hash_by_file[name]=hashlib.sha256(str(gray.shape).encode()+gray.tobytes()).hexdigest()
    avoid={hash_by_file[r['file_name']] for r in test['images']}
    if ssdd:
        val=read(src/'development.json')
    else:
        assert a.name=='rsdd74'
        # Hold out two GF-3 groups (5+3) and one TerraSAR-X group (7).
        val=subset(full,{r['file_name'] for r in full['images'] if r['acquisition_group'] in (12,107,46)})
    avoid.update(hash_by_file[r['file_name']] for r in val['images'])
    selected=set()
    for r in sorted(full['images'],key=lambda v:v['id']):
        name=r['file_name'];key=hash_by_file[name]
        if key in avoid:continue
        selected.add(name);avoid.add(key)
    train=subset(full,selected)
    meta={};seen=set();used=set()
    for split,db in [('train',train),('val',val),('test',test)]:
        file=dest/(split+'.json')
        save(file,db)
        save(dest/(split+'_images.json'),db['images'])
        n=len(db['images'])
        assert min(t['id'] for t in db['annotations'])>0
        hashes={hash_by_file[r['file_name']] for r in db['images']}
        assert len(hashes)==n and not seen&hashes
        seen.update(hashes)
        pins=hashlib.sha256()
        for r in db['images']:
            name=r['file_name']
            f=images/name
            shutil.copyfile(src/'images'/name,f)
            pins.update(hashlib.sha256(f.read_bytes()).digest())
        meta[split]=dict(images=n,instances=len(db['annotations']),sha256=digest(file),jpg=pins.hexdigest(),
            roster=digest(dest/(split+'_images.json')))
        if not ssdd:
            groups={r['acquisition_group'] for r in db['images']}
            assert not groups&used
            used.update(groups);meta[split]['acquisition_groups']=len(groups)
        print(a.name,split,n,len(db['annotations']))
    assert len(selected)==(742 if ssdd else 59)
    save(a.report,dict(name=a.name,splits=meta,source=digest(Path(__file__)),no_shared_gray=True,
       source_total=len(full['images']),deduplicated=len(full['images'])-len(val['images'])-len(train['images'])))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','out','report'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--name',choices=['ssdd','rsdd74'],required=True)
    main(p.parse_args())
