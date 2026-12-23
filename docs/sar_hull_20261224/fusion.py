"""Merge a low-resolution whole-image route with the existing full-resolution result.

The image grid is never selected using annotations. Validation and test use
the same CPU function. No ground truth is used by emit() or combine().
"""
import sys,argparse,json,math,time,itertools
from pathlib import Path
import numpy as np
from pycocotools import mask as mu
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from evaluate_hull import parser,document,get,read,digest,save,evaluate,OLD

def combine(iid,base,extra,level,boost):
    if not extra and not boost:return base
    def rescore(r):
        area=float(mu.area(r['segmentation']))
        if area<5200 or not boost:return r
        # Smooth transition to full odds adjustment between 5200 and 9200 px.
        s=float(r['score']);v=1.+(boost-1.)*min(1.,(area-5200.)/4000.)
        return dict(r,score=s*v/(1.+s*(v-1.)))
    old=[rescore(r) for r in base]
    new=[]
    for m in extra:
        primary=m['levels'][level]
        if not primary:continue
        area=float(mu.area(primary))
        if area<4200:continue
        x,y,w,h=mu.toBbox(primary)
        if max(w,h)<110:continue
        u,v,r,b=m['box']
        ix=max(0.,min(x+w,r)-max(x,u))*max(0.,min(y+h,b)-max(y,v))
        agree=ix/max(1.,w*h+(r-u)*(b-v)-ix)
        if agree<.25:continue
        # Object field, mask presence, posterior certainty and prompt agreement.
        s=m['score']**.58*m['presence']**.34*m['certainty']**1.25*(.35+.65*m['quality'])*(.5+.5*agree)
        row=dict(image_id=iid,category_id=1,score=float(min(.999,s)),segmentation=primary)
        new.append((rescore(row),m['levels'][1-level]))
    if not new:return sorted(old,key=lambda z:-z['score'])
    # A new principal prediction competes with existing masks. Do not change
    # the original mutual ordering or remove their subpixel alternatives.
    kept=[];selected=[];alternate=[]
    allrows=[(r,None,False) for r in old]+[(r,e,True) for r,e in new]
    for row,bak,isnew in sorted(allrows,key=lambda z:-z[0]['score']):
        mask=row['segmentation']
        other=[z['segmentation'] for z in kept] if isnew else selected
        if other and mu.iou([mask],other,[0]*len(other)).max()>.60:continue
        kept.append(row)
        if isnew:
            selected.append(mask)
            if bak and bak['counts']!=mask['counts']:
                alternate.append(dict(row,segmentation=bak,score=row['score']*.07))
    return sorted(kept+alternate,key=lambda z:-z['score'])[:100]

def inputs(a):
    src=a.cache/('v'+a.split)
    base=a.old/('outline_pair/adapt_diagonal_prev.jsonl' if a.split=='val' else 'test_pair/size.jsonl')
    pin=digest(base)
    if a.split=='val':assert pin in str(read(OLD/'results/outline_pair.json'))
    else:assert pin==read(OLD/'results/test.json')['results']['pair_size']['sha256']
    table=document(base)
    q=read(src/'receipt.json')
    assert q['sha256']==digest(src/'candidates.jsonl') and q['source']==digest(HERE/'vessels.py')
    assert q['split']==a.split and len(table)==q['images']
    extra={v['image_id']:v['groups'] for v in map(json.loads,(src/'candidates.jsonl').read_bytes().splitlines())}
    assert table.keys()==extra.keys()
    return table,extra,dict(base=pin,source=digest(Path(__file__)),extension=q)

def rows(table,extra,settings):
    key=settings['key']
    return {i:combine(i,r,extra[i][key] if key else [],settings['level'],settings['boost']) for i,r in table.items()}

def emit(a):
    base,extra,meta=inputs(a)
    assert digest(a.lock)==a.sha
    lock=read(a.lock)
    assert meta['source']==lock['fusion']
    a.out.mkdir()
    outputs={}
    for k,spec in lock['hrs'].items():
        tic=time.perf_counter()
        pred=rows(base,extra,spec)
        elapsed=time.perf_counter()-tic
        dst=a.out/(k+'.jsonl')
        with dst.open('x') as f:
            for i,r in pred.items():f.write(json.dumps(dict(image_id=i,coco=r),allow_nan=False,separators=(',',':'))+'\n')
        outputs[k]=dict(sha256=digest(dst),seconds=elapsed)
    save(a.out/'receipt.json',dict(**meta,outputs=outputs,lock=a.sha))

def grid(a):
    assert a.data=='hrs' and a.split=='val'
    base,extra,meta=inputs(a)
    data,_,_,_,pin=get(a)
    options=[dict(key=None,level=0,boost=b) for b in [0,3,6]]
    options.extend(dict(key=k,level=l,boost=b) for k,l,b in itertools.product(
        list(next(iter(extra.values()))),[0,1],[0,3,6]))
    results=[]
    for ix,settings in enumerate(options):
        preds=rows(base,extra,settings)
        m,_=evaluate(data,preds)
        score=dict(settings=settings,metrics=m)
        results.append(score)
        if ix%6==2 or ix+1==len(options):
            print(ix+1,settings,round(m['AP'],3),round(m['APl'],3),m['FP'],m['FN'],flush=True)
    assert abs(results[0]['metrics']['AP']-read(HERE/'results/base_val.json')['results']['base']['metrics']['AP'])<1e-8
    eligible=[r for r in results if r['metrics']['AP']>=results[0]['metrics']['AP']-.20]
    win=max(eligible,key=lambda r:(r['metrics']['APl'],r['metrics']['AP']))
    save(a.out,dict(**meta,ground_truth=pin,results=results,selected=win))
    print('SELECTED',win,flush=True)

if __name__=='__main__':
    p=parser()
    p.add_argument('--lock',type=Path);p.add_argument('--sha')
    a=p.parse_args()
    (emit if a.lock else grid)(a)
