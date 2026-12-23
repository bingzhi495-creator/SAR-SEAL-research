"""Independent A0-only repeat, cross-checked with the joint run, on unmodified HRSID JPG archives.

Obtain the exact upstream files at REV, install its requirements in an isolated
environment. Only the archived JPEG I/O and COCO export differ from upstream.
No image labels are passed to the inference workers.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'

REV='9faf4726f751b16ac85de7497e9d1703a7a7fde0'
FILES={
    "__init__.py": "eef419cef6565a839cda41805fb0e0cfaff86655",
    "config.py": "d897f1f77b81337762066b64c83bf25a2f40d4cd",
    "pipeline.py": "329b9249dd26d42a31b2e306a60ddea43048820a",
    "instances.py": "c3c1a182b09c40cfa359e57b6921f1c39b3a58a9",
    "split.py": "ce7aa0e834fcaaff954a5e911be893b76d3d47e3",
    "spectral.py": "ce126156c71ff709d6d4b93e6204ae992b32c312",
    "edges.py": "9ce73e8e0782363dec2a17041f1e44d92a19c940",
    "cfar.py": "2595e44036c99013e841a4aa7c248a02f30fdf2d",
    "landsea.py": "13a6d845145e1cab023bed9791a0533b41bb78b9",
    "graphseg.py": "5226c6957bcfe37c7b1d7babb564401efe30003c",
    "multiscale.py": "13e0eb2b91ae69cb4a6e82083a505e915e6dafb7",
    "phase.py": "4a1e644ace847a1334b9492d7fd242ca32089f4c",
    "hessian.py": "743511e090d5c672b4348eab46838bdd7876dc12",
    "evaluate.py": "b84feb3e3923b7b68f59307e1a4c3fc954e4ffd5",
    "common.py": "1f47823e2febbd10a8b2b27cfa6289d983b3931a"
}
DATA={
    'JPEGImages1.zip':'312b2a1b46f8a507a5547a0593c129d6f800a22fa1412e79a28b6d95a84235b6',
    'JPEGImages2.zip':'45f3143cc6da857409a7f8976b0d34261c14d6b8052330885383f7624fd72914',
    'annotations/test2017.json':'ca2ec30f30e377aa1667892d0fd69ccb912c09446484478d938525393ea1de7e'
}
ROSTER='6196c0253d195845f80773c5bfc6bb77ad888bb1553cd5df39d8012c167a13ed'
MODES={'cfar':'cfar_baseline'}

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def verify_sources(repo):
    folder=repo/'dfss'
    assert {f.name for f in folder.iterdir()}==set(FILES)
    for name,pin in FILES.items():
        b=(folder/name).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==pin,name

def init(repo,root):
    global members,configs
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    sys.path.append(str(repo))
    import dfss
    assert Path(dfss.__file__).resolve().parent==(repo/'dfss').resolve()
    from dfss import config
    configs={k:config.make(mode=m) for k,m in MODES.items()}
    assert configs['cfar']==dict(config.DEFAULT,mode='cfar_baseline')
    members={}
    for j in [1,2]:
        z=ZipFile(root/('JPEGImages%d.zip'%j))
        for p in z.namelist():
            if p.lower().endswith('.jpg'):
                assert Path(p).name not in members
                members[Path(p).name]=(z,p)
    assert len(members)==5604

def run(item):
    import cv2
    import numpy as np
    from dfss.pipeline import process
    from pycocotools import mask as mu
    i,name=item
    z,p=members[name]
    arr=np.frombuffer(z.read(p),np.uint8)
    img=cv2.imdecode(arr,cv2.IMREAD_GRAYSCALE)
    assert img.shape==(800,800) and img.dtype==np.uint8
    out={}
    for key,cfg in configs.items():
        t=time.perf_counter()
        labels,objs=process(img.copy(),cfg,cache=None)
        rows=[]
        for o in objs:
            mask=np.asfortranarray((labels==o['label']).astype(np.uint8))
            rle=mu.encode(mask)
            rle['counts']=rle['counts'].decode('ascii')
            assert np.isfinite(o['score']) and int(mu.area(rle))==o['area']
            rows.append(dict(image_id=i,category_id=1,score=float(o['score']),segmentation=rle))
        out[key]=dict(rows=sorted(rows,key=lambda r:-r['score']),seconds=time.perf_counter()-t)
    return i,out

def save(path,obj):
    with path.open('x',encoding='utf8') as f:
        json.dump(obj,f,allow_nan=False,separators=(',',':'))
    return digest(path)

def main(a):
    assert __debug__ and 1<=a.workers<=6
    start=time.perf_counter()
    verify_sources(a.repo)
    assert all(digest(a.root/n)==pin for n,pin in DATA.items())
    roster=json.loads((a.root/'annotations/test2017.json').read_bytes())['images']
    names={r['id']:r['file_name'] for r in roster}
    assert len(roster)==len(names)==len(set(names.values()))==1962
    assert hashlib.sha256('\n'.join(sorted(names.values())).encode()).hexdigest()==ROSTER
    first=[r['i'] for r in json.loads(a.priority.read_bytes())['panels']] if a.priority else []
    assert len(set(first))==len(first) and all(i in names for i in first)
    items=[(i,names[i]) for i in first+sorted(set(names)-set(first),key=names.get)]
    a.out.mkdir(exist_ok=False,parents=True)
    data={}
    def emit(stem):
        index={}
        for tag in MODES:
            rows=[r for i in sorted(data) for r in data[i][tag]['rows']]
            pin=save(a.out/(stem+tag+'.json'),rows)
            index[tag]=dict(pred_sha256=pin,detections=len(rows),max_detections=max(len(t[tag]['rows']) for t in data.values()),
                            empty_images=sum(not t[tag]['rows'] for t in data.values()),
                            core_seconds=sum(t[tag]['seconds'] for t in data.values()))
        return index
    with (a.out/'samples.jsonl').open('x',encoding='utf8') as f:
        with ProcessPoolExecutor(a.workers,initializer=init,initargs=(a.repo,a.root)) as pool:
            for j,(i,record) in enumerate(pool.map(run,items),1):
                assert i==items[j-1][0] and i not in data
                data[i]=record
                f.write(json.dumps([i,record],allow_nan=False,separators=(',',':'))+'\n')
                f.flush()
                if j==len(first):print('SAMPLES',emit('gallery_'),flush=True)
                if j<=8 or j%100==0 or j==len(items):print('DONE',j,round(time.perf_counter()-start,2),flush=True)
    assert set(data)==set(names)
    verify_sources(a.repo)
    out=emit('')
    versions={pkg:importlib.metadata.version(pkg) for pkg in ('opencv-python','numpy','scipy','scikit-image','pycocotools','PyMaxflow')}
    note=dict(systems=out,source='https://github.com/sezginercelik/DFSS/tree/'+REV,files=FILES,versions=versions,
              input_sha256=DATA,roster=ROSTER,script_sha256=digest(Path(__file__)),images=len(data),
              workers=a.workers,elapsed=time.perf_counter()-start,modes=MODES)
    print('VERIFIED',save(a.out/'receipt.json',note),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('root','repo','out'):cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--priority',type=Path)
    cli.add_argument('--workers',type=int,default=6)
    main(cli.parse_args())
