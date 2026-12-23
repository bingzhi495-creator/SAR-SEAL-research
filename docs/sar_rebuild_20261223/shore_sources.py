"""Acquire only the classification metadata of the official HRSID JPG update.
No image bytes, annotations or file lists belong in a public result.
"""
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
from io import BytesIO
from hashlib import sha256
import argparse,json,struct,zlib

SOURCE='https://drive.google.com/file/d/1NY3ovgc-woDlNoQdyqzRB3t9McOBH5Ms/view'
DOWNLOAD='https://drive.usercontent.google.com/download?id=1NY3ovgc-woDlNoQdyqzRB3t9McOBH5Ms&export=download&confirm=t'
PINS={
 'directory.bin':'080340248b26564282e70515054b8ea8cb069de4f5847d995b882da6c29b05c7',
 'test2017.json':'ca2ec30f30e377aa1667892d0fd69ccb912c09446484478d938525393ea1de7e',
 'inshore.json':'4deff21b5c2785e10cb84f1d73dfc5e287982c816f5d0b406b185f3f7bd719cb',
 'offshore.json':'0990177d9ff9ded17451604a0592e500e93432670b859c3572272290fbc9a831',
}
ZIP_SIZE=614069765
DIR_OFFSET=613334643
def part(a,b):
    import requests
    with requests.get(DOWNLOAD,headers={'Range':f'bytes={a}-{b-1}','Accept-Encoding':'identity'},
                      timeout=60,stream=True) as r:
        assert r.status_code==206 and r.headers['Content-Range']==f'bytes {a}-{b-1}/{ZIP_SIZE}'
        blob=r.content
        assert len(blob)==b-a
        return blob

def fetch(folder):
    folder.mkdir(exist_ok=True,parents=True)
    def store(key,blob):
        assert sha256(blob).hexdigest()==PINS[key]
        p=folder/key
        if p.exists():assert p.read_bytes()==blob
        else:
            with p.open('xb') as f:f.write(blob)
    directory=part(DIR_OFFSET,ZIP_SIZE)
    store('directory.bin',directory)
    with ZipFile(BytesIO(directory)) as src:
        for member in ('annotations/test2017.json','inshore_offshore/inshore.json','inshore_offshore/offshore.json'):
            info=src.getinfo('HRSID_JPG/'+member)
            start=info.header_offset+DIR_OFFSET
            block=part(start,start+30+len(info.filename)+info.compress_size)
            header=30+sum(struct.unpack('<HH',block[26:30]))
            assert block[:4]==b'PK\x03\x04' and header==30+len(info.filename) and info.compress_type==8
            assert block[30:header].decode('ascii')==info.filename
            data=zlib.decompress(block[header:],-15)
            assert (len(data),zlib.crc32(data))==(info.file_size,info.CRC)
            store(Path(member).name,data)

def counts(db):
    names={r['id']:r['file_name'] for r in db['images']}
    assert len(names)==len(set(names.values()))==len(db['images'])
    assert all(t['height']==t['width']==800 for t in db['images'])
    objs={name:Counter() for name in names.values()}
    for ann in db['annotations']:
        # Exact per-image multiset, after removing only the two index fields.
        row=json.dumps({k:v for k,v in ann.items() if k not in ('image_id','id')},sort_keys=True)
        objs[names[ann['image_id']]][row]+=1
    return objs

def groups(root,folder):
    assert __debug__
    for key,pin in PINS.items():assert sha256((folder/key).read_bytes()).hexdigest()==pin
    test=(root/'annotations/test2017.json').read_bytes()
    assert test==(folder/'test2017.json').read_bytes()
    db=json.loads(test)
    index={r['file_name']:r['id'] for r in db['images']}
    orig=counts(db)
    observed={}
    for z in (root/'JPEGImages1.zip',root/'JPEGImages2.zip'):
        with ZipFile(z) as src:
            for t in src.infolist():
                if t.filename.lower().endswith('.jpg'):
                    name=Path(t.filename).name
                    assert name not in observed
                    observed[name]=(t.file_size,t.CRC)
    with ZipFile(folder/'directory.bin') as src:
        expected={Path(r.filename).name:(r.file_size,r.CRC) for r in src.infolist() if r.filename.lower().endswith('.jpg')}
    assert len(expected)==5604 and observed==expected
    mapped={}
    audit={}
    covered=set()
    for key in ('inshore','offshore'):
        ref=counts(json.loads((folder/(key+'.json')).read_bytes()))
        assert not covered.intersection(ref)
        covered.update(ref)
        selected=sorted(set(index).intersection(ref))
        different=[n for n in selected if ref[n]!=orig[n]]
        mapped[key]=sorted(index[n] for n in selected)
        audit[key]=dict(images=len(selected),annotations=sum(sum(orig[n].values()) for n in selected),
                        classification_file_anns=sum(sum(ref[n].values()) for n in selected),
                        prefixes=len({x.split('_')[0] for x in selected}),mismatched_images=len(different),
                        original_only=sum(sum((orig[n]-ref[n]).values()) for n in selected),
                        scene_file_only=sum(sum((ref[n]-orig[n]).values()) for n in selected))
        if key=='offshore':
            mapped['offshore_consistent']=sorted(index[n] for n in selected if n not in different)
    assert covered==set(expected) and len(mapped['inshore'])==369 and len(mapped['offshore'])==1593
    assert audit['inshore']['mismatched_images']==0 and audit['offshore']['mismatched_images']==8
    assert len(mapped['offshore_consistent'])==1585
    return mapped,dict(url=SOURCE,metadata_sha256=PINS,test_annotation_bytes_identical=True,
                       jpg_name_size_crc32_matches=5604,checks=audit)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--metadata',type=Path,required=True)
    cli.add_argument('--fetch',action='store_true')
    a=cli.parse_args()
    if a.fetch:fetch(a.metadata)
    print(groups(a.root,a.metadata)[1])
