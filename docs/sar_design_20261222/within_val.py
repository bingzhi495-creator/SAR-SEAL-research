"""Post-hoc VAL control: swap positions among contours of one proposal only."""
from pathlib import Path
import argparse,sys,json,pickle
from collections import Counter
from contextlib import ExitStack
import numpy as np
from pycocotools import mask
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rank_val import features,read,roster,digest,save,Archive

def groups(rows):
    # In this decoder all alternatives have exactly 5% or 1.4% of their parent's score.
    # With ambiguous parentage, skip the mask instead of guessing.
    leaders={}
    for j,t in enumerate(rows):
        s=t['score']
        matches=[i for i in leaders if s>0 and any(rows[i]['score']*f==s for f in (.05,.014))]
        if len(matches)==1:
            i=matches[0]
            ov=mask.iou([t['segmentation']],[rows[i]['segmentation']],[0])[0,0]
            if ov>.25:
                leaders[i].append(j)
                continue
        leaders[j]=[]
    return {i:ids for i,ids in leaders.items() if ids}
def run(a):
    pick=a.work/'scale_detail/main_quality.jsonl'
    ref=read(HERE/'results/rank_train.json')
    model=a.work/'rank_train_PRIVATE.pkl'
    if digest(model)!=ref['model'] or digest(pick)!=ref['reference']:raise ValueError('Unexpected local model or outputs')
    # Load only the locally trained rank_val.py estimator with the expected digest.
    with model.open('rb') as f:ranker=pickle.load(f)
    records=[json.loads(line)for line in pick.read_bytes().splitlines()]
    files=roster(a.root,a.work,'val')
    assert [r['image_id'] for r in records]==list(files)
    maps=[];xs=[]
    db=Archive(a.root)
    for t in records:
        im=db.image(files[t['image_id']])
        rows=t['coco']
        gr=groups(rows)
        for i,indices in gr.items():
            for j in [i]+indices:
                xs.append(features(im,mask.decode(rows[j]['segmentation'])))
        maps.append(gr)
    db.close()
    raw=ranker.predict(np.asarray(xs,'f'))
    out=a.work/'rank_within'
    out.mkdir()
    margins={'base':None,'any':0.,'m02':.02,'m05':.05,'m10':.1,'m15':.15}
    counts={k:0 for k in margins}
    pos=0
    with ExitStack() as stack:
        sinks={k:stack.enter_context((out/(k+'.jsonl')).open('x',encoding='utf8'))for k in margins}
        for t,mapping in zip(records,maps):
            rows=t['coco']
            orders={k:list(range(len(rows))) for k in margins}
            for i,group in mapping.items():
                q=raw[pos:pos+1+len(group)]
                pos+=len(q)
                best=int(q.argmax())
                if best:
                    j=group[best-1]
                    for k,margin in margins.items():
                        if margin is not None and q[best]>q[0]+margin:
                            counts[k]+=1
                            orders[k][i],orders[k][j]=j,i
            for k,order in orders.items():
                assert sorted(order)==list(range(len(rows)))
                new=[dict(z,segmentation=rows[j]['segmentation']) for j,z in zip(order,rows)]
                assert [z['score']for z in new]==[z['score']for z in rows]
                sinks[k].write(json.dumps(dict(t,coco=new),allow_nan=False,separators=(',',':'))+'\n')
    assert pos==len(raw)
    sums={k:digest(out/(k+'.jsonl'))for k in margins}
    assert sums['base']==ref['reference']
    report=dict(split='val',images=len(files),detections=ref['detections'],source=digest(Path(__file__)),
                quality_model=ref['model'],groups=sum(map(len,maps)),masks_in_groups=pos,swaps=counts,
                exact_score_vector=True,exact_masks_as_multiset=True,margins=margins,predictions=sums)
    save(a.out,report)
    print(counts)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','root','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
