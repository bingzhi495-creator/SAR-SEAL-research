"""Validate the project's PSeg-SSDD polygons and export embedded original JPEG bytes privately."""
from pathlib import Path
import argparse,hashlib,base64,json,cv2
import numpy as np
from collections import Counter,defaultdict

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,x):
    with p.open('x',encoding='utf8',newline='\n') as fp:json.dump(x,fp,ensure_ascii=False,allow_nan=False)

def main(a):
    hash_by_name={};seen={};images=a.out/'images';images.mkdir(exist_ok=True)
    sets={};summaries={};stats=Counter()
    for group in ('train','test','test_inshore','test_offshore'):
        src=a.annotations/(group+'.json')
        db=read(src)
        items={r['file_name']:r for r in db['images']}
        gt=defaultdict(list)
        for r in db['annotations']:
            assert r['id']>0 and r['category_id']==1 and not r['iscrowd']
            gt[r['image_id']].append(r)
        assert len(items)==len(db['images'])
        sets[group]=set(items)
        if group in ('train','test'):
            for name,r in sorted(items.items()):
                assert name==Path(name).name and (name[-5] in '19')==(group=='test')
                srcjson=a.labels/(Path(name).stem+'.json')
                raw=read(srcjson)
                assert Path(raw['imagePath']).stem==Path(name).stem
                blob=base64.b64decode(raw['imageData'])
                image=cv2.imdecode(np.frombuffer(blob,'u1'),cv2.IMREAD_GRAYSCALE)
                assert image.shape==(r['height'],r['width']) and blob[:2]==b'\xff\xd8'
                if len(raw['shapes'])!=len(gt[r['id']]):stats['count_mismatch']+=1
                for g in gt[r['id']]:
                    pts=np.array(g['segmentation'][0]).reshape(-1,2)
                    candidates=[np.array(t['points']) for t in raw['shapes'] if len(t['points'])==len(pts)]
                    if any(np.max(np.abs(v-pts))<=1.001 for v in candidates):stats['aligned_polygons']+=1
                    else:stats['check_polygon']+=1
                target=images/name
                if not target.exists():target.write_bytes(blob)
                assert target.read_bytes()==blob
                code=hashlib.sha256(image.tobytes()).hexdigest()
                if code in seen:stats['duplicates']+=1
                seen[code]=group;hash_by_name[name]=code
        dest=a.out/(group+'.json')
        if not dest.exists():dest.write_bytes(src.read_bytes())
        assert sha(dest)==sha(src)
        summaries[group]=dict(images=len(items),instances=len(db['annotations']),sha256=sha(src))
    assert not sets['train']&sets['test'] and not sets['test_inshore']&sets['test_offshore']
    assert sets['test_inshore']|sets['test_offshore']==sets['test']
    train=read(a.out/'train.json')
    # Draw a development subset before running any models. Do not read test masks in inference.
    test_hashes={hash_by_name[n] for n in sets['test']}
    train_hashes={hash_by_name[n] for n in sets['train']}
    stats['shared_train_test_images']=len(test_hashes&train_hashes)
    stats['unique_test_images']=len(test_hashes)
    eligible={}
    for r in sorted(train['images'],key=lambda t:t['id']):
        code=hash_by_name[r['file_name']]
        if code not in test_hashes:eligible.setdefault(code,r['id'])
    ids=np.array(sorted(eligible.values()))
    stats['eligible_dev_images']=len(ids)
    ids=set(np.random.default_rng(20261223).choice(ids,160,replace=False))
    dev=dict(train,images=[r for r in train['images'] if r['id'] in ids],annotations=[r for r in train['annotations'] if r['image_id'] in ids])
    write(a.out/'development.json',dev)
    pin=hashlib.sha256()
    for f in sorted(images.glob('*.jpg')):pin.update((f.name+sha(f)).encode())
    result=dict(splits=summaries,dev=dict(seed=20261223,images=len(ids),instances=len(dev['annotations']),sha256=sha(a.out/'development.json')),
        check=dict(stats),jpg=pin.hexdigest(),source=sha(Path(__file__)))
    write(a.report,result)
    print(result)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('annotations','labels','out','report'):p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
