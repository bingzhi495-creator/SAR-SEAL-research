"""Validate independent detector and sensor scale trials. The reference is the prior strongest single pass."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import paired_runs as pair
from score import m


def read(path):
    return json.loads(path.read_bytes())


def main(a):
    cases={}
    references={}
    meta={}
    checks=[]
    reserve={}
    gt,groups=m.ground_truth(a.root,'rsdd')
    sizes={r['id']:[512,512] for r in gt['images']}
    assert len(sizes)==74 and len(set(groups.values()))==13 and len(gt['annotations'])==81
    def add(name,seed,p,tag):
        cases.setdefault(name,{})[seed]=str((p/'dev'/tag/m.STOCK).resolve())
        references.setdefault(name,{})[seed]=read(p/'scores.json')[tag]
        for split in ['dev','rsdd']:
            out=read(p/split/'export.json')
            assert out['seed']==int(seed) and out['images']==(705 if split=='dev' else 74)
            meta.setdefault(name,{}).setdefault(seed,{})[split]={k:v for k,v in out.items() if k!='arms'}
            ref=out['arms'][tag]
            if split=='dev':
                scores=references[name][seed]
                assert all(scores[k]==ref[k] for k in ['sha256','detections'])
            else:
                rows,digest=m.predictions(p/split/tag,sizes)
                assert digest==ref['sha256'] and len(rows)==ref['detections']
                metrics,_=m.coco_score(gt,rows)
                reserve.setdefault(name,{})[seed]=dict(metrics=metrics,sha256=digest,detections=len(rows))
    for s in ('5202','5203'):
        for k,tag in [('best','plain_plain65'),('anchor','direct_plain65')]:
            add(k,s,a.prior/s/'cross',tag)
        for group in a.cases:
            p=a.work/s/group
            if not (p/'scores.json').is_file():
                continue
            for arm in read(p/'scores.json'):
                add(group+'_'+arm,s,p,arm)
    for group in a.cases:
        ref=group+'_stock'
        assert ref in cases
        for k in cases:
            if k.startswith(group+'_') and k!=ref:
                checks.append([k,ref])
            if k.startswith(group+'_'):
                checks.append([k,'anchor'])
                arm=k[len(group)+1:]
                match='sensor_'+arm
                if match in cases and k!=match:
                    checks.append([k,match])
    for pair_ in a.compare:
        if pair_ not in checks:
            checks.append(pair_)
    manifest=a.work/('sources_'+a.out.name+'.json')
    manifest.write_text(json.dumps(dict(cases=cases,ref='best',comparisons=checks)),encoding='utf8')
    pair.run(argparse.Namespace(root=a.root,manifest=manifest,out=a.out,workers=a.workers))
    out=read(a.out/'summary.json')
    for k,slots in references.items():
        for s,r in slots.items():
            ref=out['cases'][k]['seeds'][s]
            assert all(ref[key]==r[key] for key in ('metrics','detections','sha256'))
    for file,data in [('readout.json',meta),('reserve.json',dict(images=74,annotations=81,groups=13,
            dataset='Instance-RSDD, author training subset',results=reserve))]:
        with (a.out/file).open('x') as fp:
            json.dump(data,fp,allow_nan=False,indent=2)
            fp.write('\n')
    print('validated',len(cases),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','prior','work','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--cases',nargs='+',required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--compare',action='append',nargs=2,default=[])
    main(p.parse_args())
