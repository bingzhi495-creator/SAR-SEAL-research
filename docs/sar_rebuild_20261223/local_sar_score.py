"""Score closed local SAR UNet++ predictions. Releases aggregates only."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image, ImageDraw
from pycocotools import mask as mu

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_compare_20261223'))
from score import verify, ev, read

MODELS = {
    'sbrf': ('SBRF-UNet++', 'sbrf_r118_unetpp400_full_screen'),
    'freq_edge': ('散射门控 + 边界 UNet++', 'frequency_boundary_unetpp400_full'),
    'unet_clean': ('UNet++', 'clean_unetpp400_full'),
    'freq': ('散射门控 UNet++', 'frequency_unetpp400_full'),
    'unet_edge': ('边界 UNet++', 'boundary_unetpp400_full'),
    'sbrf_control': ('SBRF 无 SAR 描述子', 'sbrf_r118_generic_control_unetpp400_full_screen'),
}
CONTRASTS = {
    'gate_without_edge': {'freq':1,'unet_clean':-1},
    'edge_without_gate': {'unet_edge':1,'unet_clean':-1},
    'gate_with_edge': {'freq_edge':1,'unet_edge':-1},
    'edge_with_gate': {'freq_edge':1,'freq':-1},
    'joint_vs_clean': {'freq_edge':1,'unet_clean':-1},
    'gate_x_edge': {'freq_edge':1,'freq':-1,'unet_edge':-1,'unet_clean':1},
    'sar_descriptors': {'sbrf':1,'sbrf_control':-1},
}


def rle(binary):
    return mu.encode(np.asfortranarray(binary,dtype=np.uint8))


def truth(anns):
    # Reproduce dataset1.HRSIDDataset's training target: Pillow fill=1,
    # resize in L mode with bilinear interpolation, then >0.
    canvas = Image.new('L',(800,800),0)
    draw = ImageDraw.Draw(canvas)
    masks = []
    for ann in anns:
        for polygon in ann['segmentation']:
            draw.polygon(polygon,outline=1,fill=1)
        masks.extend(mu.frPyObjects(ann['segmentation'],800,800))
    native = np.asarray(canvas.resize((400,400),Image.Resampling.BILINEAR))>0
    orig = mu.merge(masks) if masks else rle(np.zeros((800,800),np.uint8))
    return rle(native),orig


def confusion(pred,gt):
    tp = int(mu.area(mu.merge([pred,gt],intersect=True)))
    return tp,int(mu.area(pred))-tp,int(mu.area(gt))-tp


def summary(counts):
    tp,fp,fn = map(int,counts.sum(axis=0))
    return dict(tp=tp,fp=fp,fn=fn,precision=100*tp/(tp+fp),recall=100*tp/(tp+fn),
                dice=200*tp/(2*tp+fp+fn),foreground_iou=100*tp/(tp+fp+fn))


def semantic(native,rows,groups,gt):
    by_id = defaultdict(list)
    for row in rows:
        by_id[row['image_id']].append(row['segmentation'])
    assert len(native)==len(groups) and {r['image_id'] for r in native}==set(groups)
    counts = np.zeros((2,len(set(groups.values())),3),np.int64)
    for field in native:
        k = field['image_id']
        n = field['components']
        assert len(by_id[k]) == min(n,100)
        small = field['native']
        assert small['size']==[400,400]
        full = rle(np.repeat(np.repeat(mu.decode(small),2,0),2,1))
        assert mu.area(full)==4*int(mu.area(small))
        if n:
            union = mu.merge(by_id[k])
            exported_area = int(mu.area(union))
            assert exported_area==int(mu.area(by_id[k]).sum())
            assert exported_area==int(mu.area(mu.merge([union,full],intersect=True)))
            if n<=100:
                assert exported_area==int(mu.area(full))
        else:
            assert not mu.area(small)
        for res,mask in enumerate((small,full)):
            counts[res,groups[k]] += confusion(mask,gt[k][res])
    return counts


def intervals(bins,records):
    # Prefix-level paired bootstrap with each prefix sampled as a block.
    ng = 136
    rng = np.random.default_rng(20261223)
    weights = rng.multinomial(ng,[1/ng]*ng,size=1000)
    ratios = {}
    for tag,arr in bins.items():
        assert arr.shape==(2,ng,3)
        tp,fp,fn = (weights@arr[1]).T
        ratios[tag]=200*tp/(2*tp+fp+fn)
    res = {}
    for key,weights_by_model in CONTRASTS.items():
        if not set(weights_by_model)<=set(bins):
            continue
        delta=sum(v*ratios[k] for k,v in weights_by_model.items())
        lo,hi=np.quantile(delta,[.025,.975])
        point={'AP':sum(v*records[k]['metrics']['AP'] for k,v in weights_by_model.items()),
               'dice800':sum(v*records[k]['semantic800']['dice'] for k,v in weights_by_model.items())}
        res[key]=dict(weights=weights_by_model,**point,dice800_interval=[float(lo),float(hi)])
    return res


def run(a):
    assert __debug__ and not a.out.exists()
    receipts={}
    for tag in a.tags:
        rec = read(a.bank/(tag+'.receipt.json'))
        assert rec['tag']==tag and rec['source_sha256']==ev.digest(HERE/'local_sar.py')
        assert rec['coco_sha256']==ev.digest(a.bank/(tag+'.json'))
        assert rec['semantic_sha256']==ev.digest(a.bank/(tag+'.native.json'))
        assert rec['roster']==ev.SPLITS['test'][3] and rec['images']==1962
        assert rec['rule']['threshold']==0.5 and rec['rule']['connectivity']==4
        receipts[tag]=rec
    db,groups=ev.ground_truth(a.root/'annotations/test2017.json','test')
    ann=defaultdict(list)
    for obj in db['annotations']:
        ann[obj['image_id']].append(obj)
    gt={k:truth(ann[k]) for k in groups}
    outcome=dict(split='test',images=len(groups),annotations=len(db['annotations']),gt_sha256=ev.JPG_TEST,
                 source_sha256=ev.digest(Path(__file__)),score_sha256=ev.digest(HERE.parent/'sar_compare_20261223/score.py'),
                 units='percent except counts and contrasts (points)',max_dets=[1,10,100],
                 protocol='400 native semantic threshold 0.50 before 4-connected components. Foreground union at 800 uses every pixel before top 100. COCO segm on the 800 projection keeps up to 100 components.',
                 scope='Historical HRSID semantic variants, not external instance segmentation checkpoints. All 3642 train images include the 552-image local validation subset.',
                 bootstrap='Only 800-pixel foreground Dice contrasts, paired percentile, 136 filename prefixes, 1000 draws, seed 20261223. No AP intervals.',systems={})
    bins={}
    for tag,rec in receipts.items():
        source=a.bank/(tag+'.json')
        result=verify(source,db,groups,rec['coco_sha256'])
        assert result['empty_masks']==0 and result['empty_images']==rec['empty_images']
        assert result['detections']==rec['detections']
        path=a.bank/(tag+'.native.json')
        counts=semantic(read(path),read(source),groups,gt)
        assert ev.digest(path)==rec['semantic_sha256'] and ev.digest(source)==rec['coco_sha256']
        bins[tag]=counts
        label,stem=MODELS[tag]
        history=a.project/'runs/metrics'/('hrsid_'+stem+'_eval.json')
        previous=read(history)
        assert previous['threshold']==0.5 and previous['num_images']==1962
        assert previous['run_metadata']['model']['checkpoint']['sha256']==rec['weights_sha256']
        current=summary(counts[0])
        delta=current['dice']-100*previous['dice']
        row=dict(rec,label=label,metrics=result['metrics'],native400=current,semantic800=summary(counts[1]),
                 historical_metric_sha256=ev.digest(history),historical_native_dice=100*previous['dice'],
                 dice400_minus_historical=delta)
        outcome['systems'][tag]=row
        print(tag,row['metrics']['AP'],current['dice'],row['semantic800']['dice'],delta,flush=True)
    outcome['contrasts']=intervals(bins,outcome['systems'])
    with a.out.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(outcome,stream,indent=2,ensure_ascii=False,allow_nan=False)
    print('VERIFIED',len(outcome['systems']),ev.digest(a.out),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('project','root','bank','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--tags',nargs='+',choices=list(MODELS),default=list(MODELS))
    run(cli.parse_args())
