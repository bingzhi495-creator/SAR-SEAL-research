"""Compose qualitative data from real, hash-qualified predictions only.

Private outputs include image patches, object masks and example IDs. They are
for the local offline viewer, never for the publication repository. Sorting
and selection are descriptive only. No model, score or test roster changes.
"""
from pathlib import Path
import argparse,base64,collections,hashlib,json,sys
import numpy as np
import cv2
from pycocotools import mask as mu
HERE=Path(__file__).resolve().parent
DOCS=HERE.parent
GAIN=DOCS/'sar_gain_20261223'/'results'
RES=HERE/'results'
sys.path.insert(0,str(DOCS/'rfdetr_prompt_20261222'))
from data import Archive,digest
import evaluate as ev
CUTOFF=.30

def read(p):
    return json.loads(p.read_bytes(),object_pairs_hook=ev.unique)

def group(rows):
    z=collections.defaultdict(list)
    for r in rows:
        z[r['image_id']].append(r)
    return z

def inputs(a):
    h=read(GAIN/'historical.json')
    assert digest(GAIN/'historical.json')=='07464ede921354179f5e1e52d9a0f4cdfa1c6dc0b5c0ca4b6134a92dc65e5aad'
    common={'maskrcnn':'Mask R-CNN','point_rend':'PointRend','dcn':'Mask R-CNN + DCN','instaboost':'InstaBoost',
            'solo':'SOLO','yolact':'YOLACT'}
    items={}
    for key,name in common.items():
        ref='archive' if key in ['solo','yolact'] else 'replay'
        r=read(RES/(ref+'.json'))['results'][key]
        items[key]=(name,a.bank/(key+'.json'),r['coco_sha256'],r['metrics']['AP'])
    for cat in a.cats:
        rec=read(RES/'cat_index.json')[cat]
        items[cat]=(rec['label'],a.bank/(cat+'.json'),rec['coco_sha256'],rec['AP'])
    for tag,label in [('base_edge','自研单路'),('deep_pair','自研组合'),('deep_opt','含 RF 扩展')]:
        key=tag+'.main_quality'
        rec=h['checked'][key]
        assert rec['independent']['exact_detections_and_order']
        items[tag]=(label,a.pred_root/'official_score/private'/(key+'.coco.json'),
                    rec['independent']['coco_sha256'],rec['metrics']['AP'])
    return items

def pack(img):
    ok,buf=cv2.imencode('.png',img)
    assert ok
    return 'data:image/png;base64,'+base64.b64encode(buf).decode('ascii')

def rle(t):
    return mu.merge(mu.frPyObjects(t['segmentation'],800,800))

def crop_rle(enc,window):
    x,y,z=window
    q=mu.decode(enc)[y:y+z,x:x+z]
    if not q.any():return None
    spans=np.flatnonzero(np.diff(np.r_[np.uint8(0),q.flatten(),np.uint8(0)]))
    assert len(spans)%2==0 and int(np.diff(spans.reshape(-1,2),axis=1).sum())==q.sum()
    return spans.tolist()

def score(mask,gt):
    den=np.logical_or(mask,gt).sum()
    return float(np.logical_and(mask,gt).sum()/den) if den else None

def plane(masks,size):
    result=np.zeros(size*size,'u1')
    for r in masks:
        if r[0]<CUTOFF:continue
        for i,j in np.asarray(r[1]).reshape(-1,2):
            result[i:j]=1
    return result.reshape(size,size)

def predictions(rows,window):
    out=[]
    for r in sorted(rows,key=lambda t:-t['score'])[:100]:
        if r['score']<.10: continue
        q=crop_rle(r['segmentation'],window)
        if q:out.append([r['score'],q])
    return out

def pool(db):
    info={}
    for i,v in group(db['annotations']).items():
        masks=[rle(t) for t in v]
        area=mu.area(masks)
        if np.min(area)==0:continue
        box=mu.toBbox(masks)
        lo=box[:,:2].min(0)
        hi=(box[:,:2]+box[:,2:]).max(0)
        extent=(hi-lo).max()
        if extent>280 or (lo<3).any() or (hi>797).any():continue
        size=int(max(64,min(384,np.ceil((1.34*extent+14)/4)*4)))
        pos=np.clip(np.rint((lo+hi-size)/2).astype(int),0,800-size)
        win=(*pos.tolist(),size)
        truth=[[1.,crop_rle(m,win)] for m in masks]
        plane_gt=plane(truth,size)
        assert int(plane_gt.sum())==int(mu.area(mu.merge(masks)))
        _,sides,_=cv2.minAreaRect(cv2.findNonZero(plane_gt))
        aspect=max(sides)/max(min(sides),1)
        corners=box[:,:2];ends=corners+box[:,2:]
        gap=corners[:,None]-ends[None,:]
        dist=np.linalg.norm(np.maximum(0,np.maximum(gap,gap.transpose(1,0,2))),axis=-1)
        np.fill_diagonal(dist,np.inf)
        info[i]=dict(i=i,n=len(v),size=size,area=int(area.sum()),near=bool(dist.min()<=8),
                     ratio=aspect,window=win,truth=truth)
    return info

def choose(candidates,groups):
    selected=[]
    seen=set()
    def pick(name,why,condition,order,reverse=False,independent=True):
        eligible=[v for v in candidates.values() if condition(v) and v['i'] not in [t['i'] for t in selected]]
        assert eligible,name
        ordered=sorted(eligible,key=lambda r:(order(r),r['i']),reverse=reverse)
        v=next((r for r in ordered if groups[r['i']] not in seen),ordered[0])
        selected.append(dict(v,title=name,reason=why,eligible=len(eligible),prior=independent))
        seen.add(groups[v['i']])
    pick('微小目标','单船面积 35 至 99 像素，取接近 75 像素的样本',lambda v:v['n']==1 and 35<=v['area']<100,lambda v:abs(v['area']-75))
    pick('狭长船体','独立目标，优先选择细长且轮廓完整的实例',lambda v:v['n']==1 and v['area']>440 and v['ratio']>3.5,lambda v:abs(v['ratio']-5.5)+abs(v['area']-950)/900)
    pick('并排邻船','相邻标注框间隔不超过 8 像素，画面中有 2 至 4 艘船',lambda v:2<=v['n']<=4 and v['near'],lambda v:(v['size']**2/v['area'],v['size']))
    pick('密集区域','六艘及以上，优先选择目标数多且集中在同一窗口的样本',lambda v:v['n']>=6 and v['near'],lambda v:(v['n'],-v['size']),True)
    pick('局部改善','按自研组合相对公开增强版权重的窗口 IoU 正差选例',lambda v:v['n']>=2 and v['lead']>.03 and v['qual']>.45,lambda v:v['lead'],True,False)
    pick('局部退化','按相反方向的窗口 IoU 差选例，保留自研模型失误',lambda v:v['n']>=2 and v['lead']<-.03 and v['ref']>.4,lambda v:v['lead'],False,False)
    pick('融合补回','扩展相对纯自研组合的窗口 IoU 改善样本',lambda v:v['n']>=2 and v['rf']>.03,lambda v:v['rf'],True,False)
    pick('融合损失','扩展相对纯自研组合的窗口 IoU 下降样本',lambda v:v['n']>=2 and v['rf']<-.03,lambda v:v['rf'],False,False)
    return selected

def main(a):
    assert __debug__ and not a.out.exists()
    db,groups=ev.ground_truth(a.root/'annotations/test2017.json','test')
    assert len(groups)==1962 and len(db['annotations'])==5922
    images={o['id']:o['file_name'] for o in db['images']}
    locked=read(GAIN/'locked_plan.json')
    assert all(digest(a.root/f)==h for f,h in locked['image_zip'].items())
    batch=inputs(a)
    predictions_by_system={}
    meta={}
    for k,(label,p,pin,ap) in batch.items():
        assert digest(p)==pin,k
        obj=group(read(p))
        assert set(obj)<=set(groups) and all(r['category_id']==1 and r['segmentation']['size']==[800,800] for rows in obj.values() for r in rows)
        predictions_by_system[k]=obj
        meta[k]=dict(name=label,sha256=pin,ap=ap)
    candidates=pool(db)
    for i,v in candidates.items():
        gt=plane(v['truth'],v['size'])
        def measure(tag):
            return score(plane(predictions(predictions_by_system[tag][i],v['window']),v['size']),gt)
        v['ref']=measure('cat')
        v['qual']=measure('deep_pair')
        v['lead']=v['qual']-v['ref']
        v['rf']=measure('deep_opt')-v['qual']
    examples=choose(candidates,groups)
    archive=Archive(a.root)
    try:
        for v in examples:
            i=v['i']
            x,y,s=v['window']
            gray=archive.image(images[i])
            v['image']=pack(gray[y:y+s,x:x+s])
            v['thumbnail']=pack(cv2.resize(gray,(320,320),interpolation=cv2.INTER_AREA))
            v['file']=images[i]
            v['layers']={k:predictions(rows[i],v['window']) for k,rows in predictions_by_system.items()}
            gt=plane(v['truth'],s)
            v['overlap']={k:score(plane(masks,s),gt) for k,masks in v['layers'].items()}
            print(v['title'],i,v['n'],v['window'],*[round(z,2) for z in v['overlap'].values()],flush=True)
    finally:
        archive.close()
    bundle=dict(panels=examples,models=meta,score=CUTOFF,source_sha256=digest(Path(__file__)),
                gt_sha256=ev.JPG_TEST,pool=len(candidates))
    assert all(digest(p)==pin for _,p,pin,_ in batch.values())
    with a.out.open('x',encoding='utf8') as f:json.dump(bundle,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    print('VERIFIED',len(examples),digest(a.out),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('root','bank','pred-root','out'):cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--cats',nargs='+',default=['cat_base','cat'])
    main(cli.parse_args())
