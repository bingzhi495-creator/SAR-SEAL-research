"""Collect all scored arms, export the selected full prediction list locally and rescore."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from rank import m


def read(p):
    return json.loads(p.read_bytes())


def collect(a):
    w=a.work
    result=dict(runs=[],baselines={},cache={},pairs={},seed_runs=[],selection_split='DEV705')
    rows=[]
    winner=None
    for tag in ('raw5202','raw5203','share'):
        audit=read(w/('audit_'+tag+'.json'))
        assert audit['all_mask_crops_match'] and len(audit['heads'])==16
        result['cache'][tag]=audit
        baseline=read(w/('a_'+tag+'.json'))['base']
        result['baselines'][tag]=baseline
        groups=['a','b','c']+(['stability','cal','joint'] if tag=='share' else ['d','e'])
        for g in groups:
            path=w/(g+'_'+tag+'.json')
            block=read(path)
            assert block['base']==baseline
            assert len(block['results'])==dict(a=10,b=15,c=20,d=24,e=12,stability=27,cal=36,joint=54)[g]
            result['runs'].append(dict(tag=tag,group=g,rows=len(block['results'])))
            for name,scores in block['results'].items():
                rows.append(dict(tag=tag,group=g,name=name,delta_AP=scores['AP']-baseline['AP'],**scores))
                if tag=='share' and (winner is None or winner['AP']<scores['AP']):
                    winner=rows[-1]
    for seed in (5217,5218):
        for name in ['conv','lie','gauss','shuffle','cbam','former','snake','combo']:
            r=read(w/str(seed)/name/'train.json')
            result['seed_runs'].append(r)
    for part in ['raw','share']:
        result['pairs'][part]=read(w/('ci_'+part+'.json'))
    for tag in ['raw5202','raw5203']:
        for e in [r for r in rows if r['tag']==tag and r['group']=='e' and '52' not in r['name']]:
            same=[r for r in rows if r['tag']==tag and r['name']==e['name'] and r['group']!='e']
            assert len(same)==1 and all(same[0][k]==e[k] for k in baseline)
    assert winner['name']=='combo_b0.025_n0.075' and winner['group']=='joint'
    checked=w/'checks'/('share_joint_'+winner['name']+'.jsonl')
    with checked.open('rb') as f:
        dets=[d for line in f for d in json.loads(line)['coco']]
    orig=read(a.base)
    assert len(orig)==len(dets)==70500
    assert sha256(a.base.read_bytes()).hexdigest()==result['cache']['share']['base_sha256']
    def identity(d):
        return (d['image_id'],d['category_id'],d['segmentation']['counts'])
    assert sorted(map(identity,dets))==sorted(map(identity,orig))
    dest=w/'DEV705_source_selected_PRIVATE.coco.json'
    with dest.open('x') as f:
        json.dump(dets,f,separators=(',',':'),allow_nan=False)
    gt,_=m.ground_truth(a.root,'dev')
    score,_=m.coco_score(gt,dict(enumerate(read(dest))))
    diff=max(abs(score[k]-winner[k]) for k in score)
    assert diff<1.e-9
    result.update(selected=winner,rows=len(rows),candidate_count=len(dets),masks_unchanged=True,
                  prediction_sha256=sha256(dest.read_bytes()).hexdigest(),max_replay_diff=diff)
    with (a.out/'source_results.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    with (a.out/'source_scores.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),winner,diff,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['work','root','base','out']:
        p.add_argument('--'+k,type=Path,required=True)
    collect(p.parse_args())
