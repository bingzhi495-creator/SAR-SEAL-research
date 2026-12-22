"""Test historical candidate ranking with quality plus optional mask agreement."""
from pathlib import Path
import sys
import json
import argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
import consensus as c
import transfer as tr


def run(a):
    blocks,bases,edits=tr.historical(a.extra,a.prior)
    source=bases['source']
    ids={r['image_id'] for r in blocks}
    table,indices,inputs={},{},{}
    for seed in c.SEEDS:
        indices[seed],inputs[seed]=c.read_index(a.extra,a.work,seed,ids)
        table.update(tr.query_table(a.extra,a.work,seed,ids)[0])
    quality,paired=tr.transfer(blocks,table)
    a.out.mkdir(parents=True)
    arms={}
    arms['source_base']=c.export(a.out,'source_base',blocks,source)
    report=dict(split='dev',images=len(ids),paired=paired,inputs=inputs,source_selection=tr.COMBO,
                source_score_edits=edits,arms=arms,details={},
                formula='((1-alpha)*source + alpha*quality) * exp(-penalty*(1-mean_iou))')
    for h in ('plain','lie'):
        q=quality[:,:,tr.HEADS.index(h)]
        for pct in (50,65,80,95):
            alpha=pct/100
            label=h+str(pct)
            arms[label]=c.export(a.out,label,blocks,(1-alpha)*source+alpha*q)
            arms[label].update(alpha=alpha,quality=h)
    for arm in ('gray','lie','ps'):
        details={}
        for seed in c.SEEDS:
            details.update(c.read_masks(a.work,seed,arm,indices[seed],inputs[seed]))
        evidence=c.agreement(blocks,details)
        report['details'][arm]=evidence[-1]
        for pct in (50,65,80):
            alpha=pct/100
            base=(1-alpha)*source+alpha*quality[:,:,0]
            for penalty in (.3,.6):
                label='plain'+str(pct)+'_'+arm+str(round(100*penalty))
                arms[label]=c.export(a.out,label,blocks,base,arm,None,penalty,evidence)
                arms[label].update(alpha=alpha,quality='plain')
    (a.out/'export.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('extra','prior','work','out'):
        p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
