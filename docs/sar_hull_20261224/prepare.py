"""Rebuild only HRSID train and validation inputs. Never unpack a test file here."""
import sys,argparse,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rfdetr_prompt_20261222'))
from data import read,save,roster,Archive,digest,NAMES,TRAIN
def prepare(a):
    data=read(a.root/'annotations/train2017.json')
    z=Archive(a.root)
    path=a.cache/'hrs'
    (path/'images').mkdir(parents=True)
    seen=set()
    report=dict(source=digest(Path(__file__)),training=TRAIN)
    for split in ('train','val'):
        files=roster(a.root,a.work,split)
        subset=dict(data,images=[r for r in data['images'] if r['id'] in files],
                    annotations=[t for t in data['annotations'] if t['image_id'] in files])
        assert len(files)==len(subset['images']) and not set(files)&seen
        seen.update(files)
        pin=hashlib.sha256()
        for r in subset['images']:
            name=r['file_name']
            assert name==files[r['id']]==Path(name).name
            archive,key=z.db[name]
            raw=archive.read(key)
            with (path/'images'/name).open('xb') as fp:fp.write(raw)
            pin.update(hashlib.sha256(raw).digest())
        labels=subset['annotations'];big=[t for t in labels if t['area']>=96**2]
        save(path/(split+'.json'),subset)
        save(path/(split+'_images.json'),subset['images'])
        report[split]=dict(roster=NAMES[split],sha256=digest(path/(split+'.json')),jpg=pin.hexdigest(),
            images=len(files),instances=len(labels),large=len(big),large_images=len(set(t['image_id'] for t in big)),
            long_boxes=sum(max(t['bbox'][2:])>=110 for t in labels))
        print(split,report[split],flush=True)
    z.close()
    save(a.out,report)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['cache','root','work','out']:p.add_argument('--'+k,required=True,type=Path)
    prepare(p.parse_args())
