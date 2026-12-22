"""Paired rescoring for frozen compositions and historical fixed-list transfer."""
import argparse
import csv
from pathlib import Path
import json
import sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
import score
import numpy as np


def read(file):
    return json.loads(file.read_bytes())


def contrast(x,others):
    assert len(x)==len(others)>0
    return score.intervals(np.mean([a[1]-b[1] for a,b in zip(x,others)],0))


def main(a):
    keys={}
    requests={}
    summaries={}
    group='transfer' if a.transfer else a.group
    historical=group in ('transfer','consensus','joint')
    groups=[group] if historical else ['5202/'+group,'5203/'+group,'5202/fine','5203/fine']
    for g in groups:
        base=a.work/g
        data=read(base/'scores.json')
        folder=base if historical else base/'dev'
        record=read(folder/'export.json')
        assert record['images']==705 and data.keys()==record['arms'].keys()
        if 'fine' not in g:
            summaries[g]=record
        for tag,v in data.items():
            if 'fine' in g and tag not in ('base','last_plain50') and tag not in keys['5202/'+group]:
                continue
            ref=record['arms'][tag]
            assert ref['sha256']==v['sha256'] and ref['detections']==v['detections']
            requests[g+'::'+tag]=(folder/tag/score.m.STOCK,v)
        keys[g]=list(data)
    with ProcessPoolExecutor(a.workers,initializer=score.initialize,initargs=(a.root,1000,20261222)) as pool:
        tasks=[(k,v[0]) for k,v in requests.items()]
        results=dict(pool.map(score.evaluate,tasks))
    def get(g,name):
        ref=requests[g+'::'+name][1]
        rep=results[g+'::'+name]
        assert rep['sha256']==ref['sha256']
        assert np.allclose(rep['samples'][0],[ref['metrics'][k] for k in score.PAIRED_METRICS],rtol=0,atol=1e-9)
        return ref['metrics'],rep['samples']
    def sets(group,name):
        return [get(str(s)+'/'+group,name) for s in (5202,5203)]
    if historical:
        samples={tag:[get(group,tag)] for tag in keys[group]}
        controls={k:samples[k] for k in ('agree75_base','source_base','plain50','plain65','plain80','plain95') if k in samples}
    else:
        assert keys['5202/'+group]==keys['5203/'+group]
        samples={'base':sets('fine','base')}
        prefix='sample+' if group=='stack' else ''
        samples.update({prefix+tag:sets(group,tag) for tag in keys['5202/'+group]})
        controls={k:samples[k] for k in ('base','sample+base','gray_plain50','lie_plain50','gray_plain65',
                  'lie_plain65','sample+last_plain50','sample+lie_plain50','direct_plain50',
                  'direct_plain65','direct_plain80','plain_plain50','plain_plain65','plain_plain80',
                  'ps_plain50','ps_plain65','ps_plain80','prior','plain50','plain65') if k in samples}
        controls['fine/last_plain50']=sets('fine','last_plain50')
    rows=[]
    pairs={}
    for tag,values in samples.items():
        row=dict(group=group,arm=tag)
        if not historical:
            row.update(AP5202=values[0][0]['AP'],AP5203=values[1][0]['AP'])
        for attr in values[0][0]:
            row[attr]=np.mean([v[0][attr] for v in values])
        for key,ref in controls.items():
            diff=contrast(values,ref)
            pairs[tag+' vs '+key]=diff
            if key==('source_base' if historical else 'base'):
                row.update(delta=diff['AP']['delta'],lo=diff['AP']['p025'],hi=diff['AP']['p975'])
        if not historical and tag!='base':
            name=tag.split('+',1)[-1]
            if name in keys['5202/fine']:
                pairs[tag+' vs fine/'+name]=contrast(values,sets('fine',name))
            if group=='cal' and '_' in name:
                ref='gray_'+name.split('_')[1]
                pairs[tag+' vs '+ref]=contrast(values,samples[ref])
        if group=='transfer' and tag.split('_')[1]!='base':
            ref=tag.split('_')[0]+'_plain'+tag.split('_')[1].lstrip('abcdefghijklmnopqrstuvwxyz')
            if 'mul' in tag:
                ref=tag.split('_')[0]+'_plainmul30'
            pairs[tag+' vs '+ref]=contrast(values,samples[ref])
        if group=='consensus' and tag!='source_base':
            ref='gray_'+tag.split('_',1)[1]
            pairs[tag+' vs '+ref]=contrast(values,samples[ref])
        rows.append(row)
    rows.sort(key=lambda r:-r['AP'])
    report=dict(group=group,split='DEV705',images=705,annotations=1782,bootstrap_seed=20261222,
                groups=28,draws=1000,selected_on_dev=True,results=rows,paired=pairs,receipts=summaries)
    with (a.out/(group+'.json')).open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write('\n')
    with (a.out/(group+'.csv')).open('x',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(rows[0])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['work','root','out']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--transfer',action='store_true')
    p.add_argument('--group',choices=['cal','stack','consensus','joint','cross','single'],default='stack')
    main(p.parse_args())
