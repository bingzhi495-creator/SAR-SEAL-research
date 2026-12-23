"""Validate the JPEG loading and mask-export adapter against the upstream worker.
The eight published-example positions are provided by the private cases file.
"""
from pathlib import Path
import argparse,json,os,sys,tempfile
from hashlib import sha256
from zipfile import ZipFile
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from dfss_repeat_a0 import verify_sources,DATA,FILES,REV,digest
PINS={'dfss':'a18c3460d27a26d55c580fafc81b59d1051b834d606f4a312148b78c07d8d931',
      'cfar':'e855b96522fa38ad1df0fd997a732b4763df21d4f4b8802097517b22539b874f'}
def main(a):
    assert __debug__ and not a.output.exists()
    verify_sources(a.repo)
    assert all(digest(a.root/p)==s for p,s in DATA.items())
    sys.path.append(str(a.repo))
    import dfss
    assert Path(dfss.__file__).resolve().parent==(a.repo/'dfss').resolve()
    from dfss import config,evaluate
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    names={r['id']:r['file_name'] for r in json.loads((a.root/'annotations/test2017.json').read_bytes())['images']}
    ids=sorted(r['i'] for r in json.loads(a.cases.read_bytes())['panels'])
    assert len(set(ids))==len(ids)==8
    wanted={names[k] for k in ids}
    compressed={}
    for j in (1,2):
        with ZipFile(a.root/('JPEGImages%d.zip'%j)) as z:
            for k in z.namelist():
                if Path(k).name in wanted:compressed[Path(k).name]=z.read(k)
    rows={k:[] for k in PINS}
    for idx,i in enumerate(ids,1):
        # A temporary local JPEG lets cv2.imread follow the published loader.
        with tempfile.NamedTemporaryFile(dir=a.scratch,suffix='.jpg',delete=False) as f:
            f.write(compressed[names[i]])
            tmp=Path(f.name)
        assert tmp.resolve().parent==a.scratch.resolve()
        try:
            for k,m in [('dfss','dfss'),('cfar','cfar_baseline')]:
                evaluate._init(config.make(mode=m))
                _,dets,_,shape=evaluate._work(str(tmp))
                assert tuple(shape)==(800,800)
                for r in sorted(dets,key=lambda v:-v['score']):
                    rows[k].append(dict(image_id=i,category_id=1,score=float(r['score']),segmentation=r['segmentation']))
        finally:
            tmp.unlink()
        print('images',idx,flush=True)
    result={}
    for k,dets in rows.items():
        pin=sha256(json.dumps(dets,allow_nan=False,separators=(',',':')).encode()).hexdigest()
        assert pin==PINS[k],k
        result[k]=dict(detections=len(dets),same_order_scores_masks=True,coco_sha256=pin)
    report=dict(source=digest(Path(__file__)),revision=REV,images=len(ids),methods=result,scope='Same eight local gallery images. Direct unmodified dfss.evaluate._work with disk JPEG against independent ZIP-memory loader, after identical stable confidence sort and COCO field extraction.')
    with a.output.open('x',encoding='utf8') as f:json.dump(report,f,indent=2)
    print('VERIFIED',digest(a.output))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('repo','root','cases','scratch','output'):cli.add_argument('--'+k,type=Path,required=True)
    main(cli.parse_args())
