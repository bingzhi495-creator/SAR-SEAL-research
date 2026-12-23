"""Image-only local replay of two published HRSID CAT Mask R-CNN checkpoints.

Supply the reviewed yeliudev/CATNet revision and the two original .pth files
in private directories. No installation or editing of the source checkout.
Separate CPU check, image prediction and scoring commands. Only the aggregate
score report can be published. Retain all score-ordered soft-NMS detections
privately and evaluate COCO segm at maxDets 100.
"""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import importlib.util
from importlib.metadata import version
from io import StringIO
import json
import os
from pathlib import Path
import pickletools
import sys
import time
import zipfile
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
import numpy as np
import cv2
from pycocotools import mask

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rfdetr_prompt_20261222'))
from data import roster,digest,NAMES,IMAGES
REV='64775d0885995f99f0547161abef6032db1b65aa'
WEIGHTS={
 'cat':('cat_mask_rcnn_r50_aug_6x_hrsid-0da9459c.pth',
        '0da9459c9468a0efd51a970edd86a19e02b72df93a2239a5c35d572e22173c66',59.6),
 'cat_base':('cat_mask_rcnn_r50_6x_hrsid-198d5409.pth',
             '198d54098473ce88911372911857df894a3571e6fa778610096a2b8fb488af9e',57.6)}
SOURCES={
 'models/dfpn.py':'c034799a8642b70d77cf41569a21ac0415761254a9b6f7af0bb22068d6220ed4',
 'models/hroie.py':'88dc0f43c23bfc94146e6cf6a2c4dcd5c7a2cd25b514841573ef59885a2f12d5',
 'models/scp.py':'8bb1e54f71411142920a647c4edb779cc33495de73b13cee470eef1513593e33',
 'configs/_base_/datasets/hrsid.py':'71e41a096c0ac8c09d1829a0b0c39fd3d011fe10d2cb8bb2426c1482a86392f4',
 'configs/_base_/models/cat_mask_rcnn_r50_fpn.py':'a722a366b730e55c5a3731ea00a35981ec8e2fca56b2116b9390d5c937071e04',
 'configs/hrsid/cat_mask_rcnn_r50_6x_hrsid.py':'9f8ebed6d0a7e3eb6eeec61b91f1d3091dcac6aef8f5ee9b16fd68a7206e5c5a',
 'configs/hrsid/cat_mask_rcnn_r50_aug_6x_hrsid.py':'ec0c6b37749ac43a0c58146fd8b05d49cb49f4cf108e145a49b9c3dd6807f6b1'}
ZIP_PINS=('312b2a1b46f8a507a5547a0593c129d6f800a22fa1412e79a28b6d95a84235b6',
          '45f3143cc6da857409a7f8976b0d34261c14d6b8052330885383f7624fd72914')

def save(p,data):
    with p.open('x',encoding='utf8',newline='\n') as f:
        json.dump(data,f,indent=2 if isinstance(data,dict) else None,allow_nan=False)
        f.write('\n')

def inputs(a):
    assert __debug__ and digest(a.manifest)==IMAGES
    files=roster(a.root,a.work,'test',a.manifest)
    assert len(files)==1962
    return files

class Images:
    def __init__(self,root):
        self.table={}
        self.zips=[]
        for j,pin in enumerate(ZIP_PINS,1):
            p=root/('JPEGImages%d.zip'%j)
            assert digest(p)==pin
            z=zipfile.ZipFile(p)
            self.zips.append(z)
            for member in z.namelist():
                if member.lower().endswith('.jpg'):
                    n=Path(member).name
                    assert n not in self.table
                    self.table[n]=(z,member)
        assert len(self.table)==5604
    def image(self,n):
        z,p=self.table[n]
        im=cv2.imdecode(np.frombuffer(z.read(p),np.uint8),cv2.IMREAD_COLOR)
        assert im.shape==(800,800,3)
        return im
    def close(self):
        for z in self.zips:z.close()

def setup(a):
    import torch,mmcv,mmengine,mmdet
    from mmengine.config import Config
    from mmengine.model import revert_sync_batchnorm
    from mmdet.utils import register_all_modules
    from mmdet.registry import MODELS
    register_all_modules(init_default_scope=True)
    for k,h in SOURCES.items():
        assert digest(a.repo/k)==h
    # Restrict code to the three audited model modules. No package init, tools,
    # callbacks, trainer or dataset modules from the external checkout.
    for k in ('dfpn','hroie','scp'):
        path=a.repo/'models'/(k+'.py')
        spec=importlib.util.spec_from_file_location('_hrsid_'+k,path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    cfg=Config.fromfile(str(a.repo/'configs/_base_/models/cat_mask_rcnn_r50_fpn.py'))
    cfg.model.backbone.init_cfg=None
    # The HRSID overrides both class counts. Aug changes training only.
    cfg.model.roi_head.bbox_head.num_classes=1
    cfg.model.roi_head.mask_head.num_classes=1
    dataset=Config.fromfile(str(a.repo/'configs/_base_/datasets/hrsid.py'))
    pipe=[p for p in dataset.test_pipeline if p.type!='LoadAnnotations']
    assert pipe[1].scale==(1200,1000) and pipe[1].keep_ratio
    cfg.test_dataloader=dict(dataset=dict(type='CocoDataset',pipeline=pipe))
    net=revert_sync_batchnorm(MODELS.build(cfg.model))
    net.cfg=cfg
    net.dataset_meta=dict(classes=('ship',))
    assert cfg.model.test_cfg.rcnn.nms.type=='soft_nms'
    return net,dict(parameters=sum(t.numel() for t in net.parameters()),
        versions=dict(torch=str(torch.__version__),mmdet=mmdet.__version__,
                      mmcv=mmcv.__version__,mmengine=mmengine.__version__),
        rcnn=cfg.model.test_cfg.rcnn.to_dict(),resize=[1200,1000],keep_ratio=True,
        input_size=[1000,1000],padded_size=[1024,1024],classes=['ship'])

def load(a,net,tag):
    import torch
    filename,pin,_=WEIGHTS[tag]
    p=a.weights/filename
    assert digest(p)==pin
    with zipfile.ZipFile(p) as z:
        raw=z.read(next(n for n in z.namelist() if n.endswith('data.pkl')))
        assert {v for op,v,i in pickletools.genops(raw) if op.name=='GLOBAL'}=={
          'torch._utils _rebuild_tensor_v2','collections OrderedDict','torch FloatStorage','torch LongStorage'}
    weights=torch.load(p,weights_only=True,map_location='cpu')
    net.load_state_dict(weights['state_dict'],strict=True)
    net.eval()
    print('LOADED',tag,pin,flush=True)

def segment(net,im,iid):
    from mmdet.apis import inference_detector
    result=inference_detector(net,im)
    assert tuple(result.img_shape[:2])==(1000,1000)
    ins=result.pred_instances.cpu().numpy()
    assert len(ins)<=1000 and not np.any(ins.labels)
    rows=[]
    for j in np.argsort(-ins.scores,kind='stable'):
        m=ins.masks[j]
        assert m.shape==(800,800)
        rle=mask.encode(np.asfortranarray(m,dtype=np.uint8))
        rle['counts']=rle['counts'].decode('ascii')
        rows.append(dict(image_id=iid,category_id=1,score=float(ins.scores[j]),segmentation=rle))
    return rows

def predict(a):
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    files=inputs(a)
    val=roster(a.root,a.work,'val')
    archive=Images(a.root)
    net,info=setup(a)
    print('SETUP',info,flush=True)
    try:
        for tag in a.tags:
            load(a,net,tag)
            if a.task=='check':continue
            path=a.out/(tag+'.json')
            assert not path.exists()
            times=[]
            net.cuda().eval()
            indices=np.linspace(0,len(val)-1,72).astype(int)
            for j,k in enumerate(indices):
                iid,n=list(val.items())[k]
                im=archive.image(n)
                torch.cuda.synchronize()
                start=time.perf_counter()
                segment(net,im,iid)
                torch.cuda.synchronize()
                if j>=8:times.append(time.perf_counter()-start)
            rows=[]
            begin=time.perf_counter()
            for j,(iid,n) in enumerate(files.items(),1):
                rows.extend(segment(net,archive.image(n),iid))
                if j%250==0:print(tag,j,len(rows),round(time.perf_counter()-begin,1),flush=True)
            elapsed=time.perf_counter()-begin
            save(path,rows)
            assert json.loads(path.read_bytes())==rows
            values=dict(info,tag=tag,split='test',images=1962,manifest_sha256=IMAGES,roster=NAMES['test'],
                 source_sha256=digest(Path(__file__)),weights_sha256=WEIGHTS[tag][1],
                 pred_sha256=digest(path),detections=len(rows),test_s=elapsed,device=torch.cuda.get_device_name(),
                 batch=1,timed_images=64,warmup=8,val=NAMES['val'],sample='72 uniformly spaced validation indices rounded down',
                 sample_sha256=hashlib.sha256(indices.astype('<i4').tobytes()).hexdigest(),
                 fps=len(times)/sum(times),mean_ms=1000*float(np.mean(times)),
                 p50_ms=1000*float(np.median(times)),p95_ms=1000*float(np.percentile(times,95)))
            save(a.out/(tag+'.receipt.json'),values)
            print('SEALED',tag,values['pred_sha256'],len(rows),flush=True)
            net.cpu()
            torch.cuda.empty_cache()
    finally:archive.close()

def score(a):
    import evaluate as ev
    files=inputs(a)
    summary={}
    arrays={}
    for tag in a.tags:
        receipt=json.loads((a.out/(tag+'.receipt.json')).read_bytes())
        p=a.out/(tag+'.json')
        assert receipt['pred_sha256']==digest(p) and receipt['source_sha256']==digest(Path(__file__))
        assert receipt['roster']==NAMES['test'] and receipt['weights_sha256']==WEIGHTS[tag][1]
        rows=json.loads(p.read_bytes())
        assert len(rows)==receipt['detections']
        counts=Counter()
        last={k:1. for k in files}
        for r in rows:
            i=r['image_id']
            assert i in files and 0<=r['score']<=last[i] and r['category_id']==1
            assert r['segmentation']['size']==[800,800] and isinstance(r['segmentation']['counts'],str)
            last[i]=r['score']
            counts[i]+=1
        assert max(counts.values())<=1000
        summary[tag]=dict(receipt,empty_images=len(files)-len(counts),max_exported_per_image=max(counts.values()),
                          reported_AP=WEIGHTS[tag][2],over_100=sum(n>100 for n in counts.values()))
        arrays[tag]=rows
    db,groups=ev.ground_truth(a.root/'annotations/test2017.json','test')
    assert set(files)==set(groups)
    for tag,rows in arrays.items():
        with redirect_stdout(StringIO()):
            gt=ev.COCO()
            gt.dataset=deepcopy(db)
            gt.createIndex()
            dt=gt.loadRes(deepcopy(rows))
            coco=ev.COCOeval(gt,dt,'segm')
            coco.params.imgIds=sorted(groups)
            coco.params.catIds=[1]
            coco.params.maxDets=[1,10,100]
            coco.evaluate()
            coco.accumulate()
            coco.summarize()
        metrics=dict(zip(('AP','AP50','AP75','APs','APm','APl'),coco.stats[:6]))
        metrics['AR100']=coco.stats[8]
        for i in (90,95):
            v=coco.eval['precision'][np.isclose(coco.params.iouThrs,i/100),:,0,0,-1]
            metrics['AP'+str(i)]=v[v>=0].mean()
        assert all(0<=v<=1.00000001 for v in metrics.values())
        summary[tag]['metrics']={k:100*float(v) for k,v in metrics.items()}
        print(tag,summary[tag]['metrics'],flush=True)
    save(a.report,dict(split='test',images=1962,annotations=5922,metric='COCO segm',max_dets=[1,10,100],
        units='percent',gt_sha256=ev.JPG_TEST,systems=summary,pycocotools=version('pycocotools'),
        source='https://github.com/yeliudev/CATNet/tree/'+REV,sources_sha256=SOURCES,
        note='Public HRSID checkpoints evaluated on local JPG inputs. Training schedule 6x. Different training and evaluation environments. Soft-NMS as released. FPS excludes image decoding and writing files.'))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['check','predict','score'])
    for k in ('root','work','manifest','repo','weights','out','report'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--tags',nargs='+',choices=WEIGHTS,default=list(WEIGHTS))
    args=parser.parse_args()
    if not __debug__:raise RuntimeError('Assertions are mandatory')
    if args.task=='score':score(args)
    else:predict(args)
    print('DONE',args.task,flush=True)
