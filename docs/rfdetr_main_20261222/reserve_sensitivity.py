"""Delete one pre-existing group at a time. These are diagnostics, not confidence limits."""
from pathlib import Path
import argparse
import sys
import json
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from reserve import m


def evaluate(job):
    root,work,tag,seed,full=job
    gt,groups=m.ground_truth(root,'rsdd')
    assert len(set(groups.values()))==13 and len(groups)==74
    folder,arm=tag.split('/')
    path=work/str(seed)/folder/'rsdd'
    data=json.loads((path/'export.json').read_bytes())
    rows,digest=m.predictions(path/arm,{i['id']:[512,512] for i in gt['images']})
    assert data['arms'][arm]['sha256']==digest
    assert m.coco_score(gt,rows)[0]['AP']==full
    values=[]
    for omit in range(13):
        subset=dict(gt,images=[v for v in gt['images'] if groups[v['id']]!=omit],
                    annotations=[v for v in gt['annotations'] if groups[v['image_id']]!=omit])
        keep={k:v for k,v in rows.items() if groups[k[0]]!=omit}
        values.append(m.coco_score(subset,keep)[0]['AP'])
    return tag,seed,values


def run(a):
    tags=['fine/base','fine/gray','fine/lie','cross/direct_plain50','cross/direct_plain65',
          'cross/ps_plain65','cross/plain_plain65']
    scores=json.loads((a.out/'reserve.json').read_bytes())['results']
    jobs=[(a.root,a.work,t,s,scores[str(s)+'/'+t]['AP']) for t in tags for s in (5202,5203)]
    store={t:{} for t in tags}
    with ProcessPoolExecutor(5) as pool:
        for tag,seed,output in pool.map(evaluate,jobs):
            store[tag][seed]=output
    report=dict(images=74,annotations=81,groups=13,scope='Instance-RSDD subset. Paired leave-one-group-out ranges, not confidence limits.',
                fixed_AP=store,contrasts={})
    for arm,ref in [(t,tags[0]) for t in tags[1:]]+[(tags[2],tags[1]),(tags[5],tags[4]),(tags[6],tags[4])]:
        d=[sum(store[arm][s][i]-store[ref][s][i] for s in (5202,5203))/2 for i in range(13)]
        record=dict(minimum=min(d),maximum=max(d),positive=sum(v>0 for v in d))
        print(arm,ref,record,flush=True)
        report['contrasts'][arm+' vs '+ref]=record
    with (a.out/'sensitivity.json').open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','work','out'):
        p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
