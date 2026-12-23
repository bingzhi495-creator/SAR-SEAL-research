"""Read-only localization diagnostics after qualification of all historical scores.

Never changes predictions or reports a re-selected primary. Public output is
aggregate, including AP and recall by IoU threshold, paired GT-level transitions
in groups fixed from the early validation analysis, and source concentration.
"""
import argparse
import json
from pathlib import Path
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from pycocotools import mask
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import score_locked as sc
from score_locked import read,digest,check,PRIMARY
sys.path.insert(0,str(sc.COMMON))
import evaluate as ev

def components(db,groups):
    labels=defaultdict(list)
    for truth in db['annotations']:
        labels[truth['image_id']].append(truth)
    ids,area,distance,src=[],[],[],[]
    for i in sorted(groups):
        rows=labels[i]
        if not rows: continue
        ids.extend(t['id'] for t in rows)
        src.extend([groups[i]]*len(rows))
        b=np.asarray([t['bbox'] for t in rows],float)
        xy,end=b[:,:2],b[:,:2]+b[:,2:]
        gap=xy[:,None]-end[None,:]
        dist=np.linalg.norm(np.maximum(0,np.maximum(gap,gap.transpose(1,0,2))),axis=-1)
        np.fill_diagonal(dist,np.inf)
        distance.extend(dist.min(axis=1))
        area.extend(mask.area([mask.merge(mask.frPyObjects(o['segmentation'],800,800)) for o in rows]))
    check(len(set(ids))==len(ids)==5922,'Wrong GT count')
    a=np.array(area)
    ok=a>0
    near=np.array(distance)<=8
    bands=dict(nonempty=ok,near=ok & near,isolated=ok & ~near,
               small=ok & (a<100),medium=(a>=100)&(a<400),large=a>=400,
               large_near=(a>=400) & near,large_isolated=(a>=400) & ~near)
    return np.array(ids),np.array(src),bands

def initialize(gt):
    global db,groups,ids,src,bands
    db,groups=ev.ground_truth(gt,'test')
    ids,src,bands=components(db,groups)

def measure(job):
    key,path,record=job
    rows,_,unsorted=ev.read_detections(path,groups,record['sha256'])
    check(not unsorted and len(rows)==record['detections'],'Different predictions')
    with redirect_stdout(StringIO()):
        gt=ev.COCO()
        gt.dataset=deepcopy(db)
        gt.createIndex()
        dt=gt.loadRes(rows)
        evaluator=ev.COCOeval(gt,dt,'segm')
        evaluator.params.imgIds=sorted(groups)
        evaluator.params.catIds=[1]
        evaluator.params.maxDets=[1,10,100]
        evaluator.evaluate()
        evaluator.accumulate()
    prec=evaluator.eval['precision'][:,:,0,0,2]
    check(prec.min()>=0 and prec.shape==(10,101),'Missing precision')
    ap=prec.mean(axis=1)*100
    m=record['metrics']
    for k,u in [('AP',ap.mean()),('AP50',ap[0]),('AP75',ap[5]),('AP90',ap[8]),('AP95',ap[9])]:
        check(abs(m[k]-u)<1e-9, 'AP mismatch')
    pairs=[e for e in evaluator.evalImgs if e is not None and e['aRng']==evaluator.params.areaRng[0]]
    check(all(not e['gtIgnore'].any() and not e['dtIgnore'].any() for e in pairs),'Ignored samples')
    check(np.array_equal(ids,np.concatenate([e['gtIds'] for e in pairs])),'GT order')
    # COCO precision and recall use nonzero dtMatches. The HRSID JPG test
    # set has a GT with id=0. A geometric assignment to it may occur in
    # gtMatches without being credited to dtMatches. Keep all IDs untouched.
    geometry=np.concatenate([e['gtMatches']>0 for e in pairs],axis=1)
    check((ids==0).sum()==1 and (ids>=0).all(),'Unexpected historical GT ID range')
    hits=geometry & (ids[None,:]!=0)
    for row in pairs:
        truth=np.asarray(row['gtIds'],dtype=int)
        credited=(row['gtMatches']>0) & (truth[None,:]!=0)
        for j,dt in enumerate(row['dtMatches']):
            check(np.array_equal(np.sort(truth[credited[j]]), np.sort(dt[dt!=0])),
                  'GT transitions disagree with COCO TP assignments')
    recall=evaluator.eval['recall'][:,0,0,2]
    check(np.allclose(hits.mean(1),recall,rtol=0,atol=1e-10),'Recall mismatch')
    score={str(50+5*j):dict(AP=float(ap[j]),recall=float(100*recall[j]),tp=int(hits[j].sum()),
                            zero_id_assigned_but_uncredited=int((geometry[j]&~hits[j]).sum()))
           for j in range(10)}
    print('REPRODUCED',key,round(ap.mean(),6),flush=True)
    return key,score,hits

def compare(v,b):
    delta=v.astype(int)-b.astype(int)
    out={}
    for idx in (0,5,8):
        rec={}
        for key,ok in bands.items():
            d=delta[idx,ok]
            rec[key]=dict(gt=int(ok.sum()),baseline=int(b[idx,ok].sum()),candidate=int(v[idx,ok].sum()),
                          gained=int((d>0).sum()),lost=int((d<0).sum()),net=int(d.sum()))
        good=bands['nonempty']
        d=np.bincount(src[good],weights=delta[idx,good],minlength=136)
        rec['prefix_counts']=dict(improved=int((d>0).sum()),same=int((d==0).sum()),
                                  worse=int((d<0).sum()),min_net=int(d.min()),max_net=int(d.max()))
        out[str(50+5*idx)]=rec
    return out

def run(a):
    check(not a.out.exists(),'Use a new output path')
    primary=read(a.primary,a.sha)
    replay=read(a.secondary,a.second_sha)
    systems,pins=sc.locks(a)
    check(primary['pin']==a.pin and primary['seal']==a.seal and primary['primary']==PRIMARY
          and primary['split']=='test' and replay['primary_summary']==a.sha
          and replay['source']==digest(HERE/'paired_systems.py')
          and primary['scoring_sha256']==digest(Path(ev.__file__)),'Unqualified study')
    jobs=[]
    for name,cat in systems.items():
        record=primary['checked'][name+'.'+PRIMARY]
        check(record['sha256']==pins[name][PRIMARY] and record['independent']['exact_detections_and_order'],
              'Unqualified prediction')
        jobs.append((cat,a.pred_root/name/'pred'/(PRIMARY+'.jsonl'),record))
    for cat in ('own','extended'):
        folder=a.work/('official_'+cat)
        rec=read(sc.OLD/'results'/('test_'+cat+'.json'),sc.HISTORY[cat][2])['results'][PRIMARY]
        check(rec['sha256']==(primary['checked']['history.own']['sha256'] if cat=='own'
                              else replay['history_sha256']), 'Wrong historical reference')
        jobs.append(('previous_'+cat,folder/(PRIMARY+'.jsonl'),rec))
    gt=a.root/'annotations/test2017.json'
    initialize(gt)
    scores,matched={},{}
    with ProcessPoolExecutor(2,initializer=initialize,initargs=(gt,)) as pool:
        for k,s,h in pool.map(measure,jobs):
            scores[k]=s
            matched[k]=h
    pairs={}
    for y,x in [('single','previous_own'),('own','previous_own'),('extended','previous_extended'),
                ('own','single'),('extended','own')]:
        d={k:scores[y][k]['AP']-val['AP'] for k,val in scores[x].items()}
        pairs[y+'-'+x]=dict(delta_AP_by_iou=d,
            delta_AP=float(np.mean(list(d.values()))),
            block_contribution={k:sum(list(d.values())[i:j])/10 for k,i,j in
                                [('50_70',0,5),('75_85',5,8),('90_95',8,10)]},
            transitions=compare(matched[y],matched[x]))
    check(sc.locks(a)==(systems,pins) and digest(a.primary)==a.sha and digest(a.secondary)==a.second_sha
          and all(digest(path)==record['sha256'] for _,path,record in jobs),'Inputs changed')
    doc=dict(split='test',historical_test_reused=True,primary_sha256=a.sha,secondary_sha256=a.second_sha,
             source=digest(Path(__file__)),images=len(groups),prefixes=len(set(groups.values())),
             annotations=len(ids),empty_gt_raster=int((~bands['nonempty']).sum()),arm=PRIMARY,
             scores=scores,pairs=pairs,
             scope='Original IDs retained. COCO dtMatches credits nonzero IDs. All AP uses all GTs. Transitions exclude empty GT rasters. '
                   'Bands use raster area 1-99, 100-399 or >=400 pixels. Near is box gap <=8 pixels. '
                   'Prefix counts refer to TP changes, not AP or independent trials. '
                   'Block contributions sum the threshold-specific AP differences divided by ten.')
    with a.out.open('x',encoding='utf8',newline='\n') as f:
        json.dump(doc,f,indent=2,allow_nan=False)
        f.write('\n')
    print('COMPLETED',digest(a.out),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('work','root','pred-root','plan','sealed','primary','secondary','out'):
        p.add_argument('--'+k,type=Path,required=True)
    for k in ('sha','second-sha','pin','seal'):p.add_argument('--'+k,required=True)
    run(p.parse_args())
