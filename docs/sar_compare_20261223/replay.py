"""Image-only re-evaluation of local MMDetection ship checkpoints.
Use a trusted local training archive, a clean MMDetection 3.3.0 environment and a new output root.
All image-specific data remain private. Run score.py only after inference has completed.
"""
from pathlib import Path
import sys,json,time,hashlib,zipfile,pickletools,argparse
import numpy as np
import cv2
import torch
import mmcv,mmengine,mmdet
from mmengine.config import Config
from mmdet.apis import inference_detector,init_detector
from pycocotools import mask as mu
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rfdetr_prompt_20261222'))
from data import roster,digest,NAMES,IMAGES
TAGS={'maskrcnn':50,'point_rend':50,'dcn':50,'instaboost':48}
KNOWN={'numpy.core.multiarray scalar','collections Counter','collections OrderedDict','numpy.core.multiarray _reconstruct',
 'torch FloatStorage','_codecs encode','torch LongStorage','__builtin__ getattr','numpy ndarray',
 'mmengine.logging.history_buffer HistoryBuffer','torch._utils _rebuild_tensor_v2','numpy dtype'}

def save(p,record):
    with p.open('x',encoding='utf8',newline='\n') as f:
        json.dump(record,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))

def setup(a,tag):
    folder=a.mm/('SAR_'+tag)
    cfg,=folder.glob('*.py')
    path=folder/('epoch_%d.pth'%TAGS[tag])
    with zipfile.ZipFile(path) as z:
        raw=z.read(next(k for k in z.namelist() if k.endswith('data.pkl')))
        if not {v for op,v,i in pickletools.genops(raw) if op.name=='GLOBAL'}<=KNOWN:raise ValueError(tag)
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    meta=checkpoint['meta']
    assert tuple(meta['dataset_meta']['classes'])==('ship',) and meta['epoch']==TAGS[tag]
    config=Config.fromfile(str(cfg))
    # The 2024 fork registered SAR_coco. Only its class metadata is needed
    # by init_detector, the model and the recorded test pipeline stay intact.
    config.test_dataloader.dataset.type='CocoDataset'
    config.test_dataloader.dataset.metainfo=dict(classes=('ship',))
    model=init_detector(config,checkpoint=None,device='cpu')
    model.load_state_dict(checkpoint['state_dict'],strict=True)
    model.dataset_meta=meta['dataset_meta']
    del checkpoint
    model.cuda().eval()
    return model,dict(epoch=TAGS[tag],config_sha256=digest(cfg),weights_sha256=digest(path),
        parameters=sum(p.numel() for p in model.parameters()),
        pipeline=[list(v['scale']) for v in config.test_dataloader.dataset.pipeline if 'scale' in v],
        model=tag,device=torch.cuda.get_device_name(),versions=[mmdet.__version__,mmcv.__version__,torch.__version__])

class Images:
    def __init__(self,base):
        self.items={}
        for j in (1,2):
            z=zipfile.ZipFile(base/('JPEGImages%d.zip'%j))
            for member in z.namelist():
                if member.lower().endswith('.jpg'):
                    assert Path(member).name not in self.items
                    self.items[Path(member).name]=(z,member)
        assert len(self.items)==5604
    def __call__(self,n):
        z,p=self.items[n]
        b=cv2.imdecode(np.frombuffer(z.read(p),np.uint8),cv2.IMREAD_COLOR)
        assert b.shape==(800,800,3)
        return b

@torch.no_grad()
def segment(model,image,iid):
    ins=inference_detector(model,image).pred_instances.cpu().numpy()
    assert len(ins)<=100
    records=[]
    for idx in np.argsort(-ins.scores,kind='stable'):
        if int(ins.labels[idx])!=0:continue
        m=ins.masks[idx]
        assert m.shape==(800,800)
        rle=mu.encode(np.asfortranarray(m,dtype=np.uint8))
        rle['counts']=rle['counts'].decode('ascii')
        records.append(dict(image_id=iid,category_id=1,score=float(ins.scores[idx]),segmentation=rle))
    return records,int(np.count_nonzero(ins.labels))

def run(a):
    assert __debug__ and digest(a.manifest)==IMAGES
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    files=roster(a.root,a.work,'test',a.manifest)
    val=roster(a.root,a.work,'val')
    assert len(files)==1962 and len(val)==552
    images=Images(a.root)
    a.out.mkdir(exist_ok=True,parents=True)
    for tag in a.tags:
        print('START',tag,flush=True)
        target=a.out/(tag+'.json')
        if target.exists():raise FileExistsError(target)
        model,info=setup(a,tag)
        print('LOADED',tag,info,flush=True)
        times=[]
        for j,(i,n) in enumerate(list(val.items())[:72]):
            im=images(n)
            torch.cuda.synchronize()
            t=time.perf_counter()
            segment(model,im,i)
            torch.cuda.synchronize()
            if j>=8:times.append(time.perf_counter()-t)
        assert len(times)==64
        info.update(fps=len(times)/sum(times),mean_ms=float(np.mean(times)*1000),p50_ms=float(np.median(times)*1000),
            p95_ms=float(np.percentile(times,95)*1000),val=NAMES['val'],warmup=8,timed_images=64)
        rows=[]
        extras=0
        start=time.perf_counter()
        for j,(i,n) in enumerate(files.items(),1):
            preds,discard=segment(model,images(n),i)
            rows.extend(preds)
            extras+=discard
            if j%300==0:print(tag,j,len(rows),round(time.perf_counter()-start,1),flush=True)
        save(target,rows)
        info.update(split='test',images=len(files),manifest_sha256=IMAGES,roster=NAMES['test'],
           detections=len(rows),other_labels_discarded=extras,pred_sha256=digest(target),
           source_sha256=digest(Path(__file__)),test_s=time.perf_counter()-start)
        save(a.out/(tag+'.receipt.json'),info)
        print('SEALED',tag,len(rows),info['fps'],extras,flush=True)
        del model
        torch.cuda.empty_cache()
    print('DONE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','work','mm','manifest','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--tags',nargs='+',choices=TAGS,default=list(TAGS))
    run(p.parse_args())
