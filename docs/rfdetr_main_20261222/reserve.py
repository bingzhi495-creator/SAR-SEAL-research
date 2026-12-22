"""Frozen 74-chip Instance-RSDD evaluation with the native 512 pixel mask grid."""
from pathlib import Path
import sys
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rfdetr_geofield_20261221/real'))
import metrics as m


def init(root):
    global gt,sizes
    gt,groups=m.ground_truth(root,'rsdd')
    assert len(gt['images'])==74 and len(gt['annotations'])==81 and len(set(groups.values()))==13
    sizes={i['id']:[512,512] for i in gt['images']}


def evaluate(task):
    key,path,ref=task
    rows,h=m.predictions(path,sizes)
    assert h==ref['sha256'] and len(rows)==ref['detections']
    metrics,_=m.coco_score(gt,rows)
    return key,metrics


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['root','work','out']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--groups',nargs='+',default=['fine','offset'])
    a=p.parse_args()
    tasks=[]
    for group in a.groups:
        for seed in (5202,5203):
            path=a.work/str(seed)/group/'rsdd'
            receipt=json.loads((path/'export.json').read_bytes())
            assert receipt['seed']==seed and receipt['images']==74 and receipt['split']=='rsdd'
            for tag,info in receipt['arms'].items():
                tasks.append((str(seed)+'/'+group+'/'+tag,path/tag,info))
    with ProcessPoolExecutor(4,initializer=init,initargs=(a.root,)) as pool:
        results=dict(pool.map(evaluate,tasks))
    with a.out.open('x') as f:
        json.dump(dict(dataset='Instance-RSDD, author train subset',images=74,annotations=81,groups=13,
                       official_test=False,use='frozen check only',results=results),f,indent=2,allow_nan=False)
        f.write('\n')
    print(len(results),'checks')
