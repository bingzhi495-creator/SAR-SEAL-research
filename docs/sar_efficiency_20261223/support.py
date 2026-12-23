"""Sensitivity to low-scoring alternate shapes; verify the high-score AP gap with the same cutoff."""
from pathlib import Path
import sys, json, argparse, collections
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import score
from score import ev,read,digest,save

def unpack(path):
    return [json.loads(t) for t in path.read_bytes().splitlines()]

def unique_high(raw,scaled):
    # All six backup masks have raw score <= .05 by construction.
    # Preserve multiplicities and ordering under the alternate calibration.
    assert raw['image_id']==scaled['image_id']
    counts=collections.Counter(r['segmentation']['counts'] for r in raw['coco'] if r['score']>.05)
    assert not counts or max(counts.values())==1
    keep=[r for r in scaled['coco'] if r['segmentation']['counts'] in counts]
    # Some low-confidence backups from other boxes can coincide with these masks.
    by_mask={}
    for row in keep:by_mask.setdefault(row['segmentation']['counts'],row)
    assert by_mask.keys()==counts.keys()
    return dict(image_id=raw['image_id'],coco=list(by_mask.values()))

def main(a):
    orig=read(a.score)
    assert orig['plan']==a.pin
    a.out.mkdir()
    stream=[]
    for arm in ['old']+a.profiles:
        raw,scaled=(('query','old') if arm=='old' else (arm+'_raw',arm+'_size'))
        folder=a.prior if arm=='old' else a.local/('test_'+arm)
        paths=[folder/(k+'.jsonl') for k in (('query','query_size') if arm=='old' else ('raw','size'))]
        docs={}
        for key,path in zip((raw,scaled),paths):
            assert digest(path)==orig['results'][key]['sha256']
            docs[key]=unpack(path)
            assert len(docs[key])==1962
        keep=[unique_high(u,v) for u,v in zip(docs[raw],docs[scaled])]
        for tag,items in ((scaled,keep),(raw,[dict(image_id=t['image_id'],coco=[r for r in t['coco'] if r['score']>.05]) for t in docs[raw]])):
            path=a.out/(tag+'.jsonl')
            with path.open('x') as f:
                for d in items:f.write(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n')
            stream.append((tag,path,digest(path)))
    db,g=ev.ground_truth(a.root/'annotations/test2017.json','test')
    ev.initialize(db,g,None,None)
    summary={}
    for k,p,pin in stream:
        _,stats,_=ev.score((k,p,pin))
        base=orig['results'][k]['metrics']['AP']
        stats.update(full=base,change=stats['metrics']['AP']-base)
        summary[k]=stats
    save(a.report,dict(source=digest(Path(__file__)),main=digest(a.score),results=summary,
        method='Keep masks with uncalibrated score > 0.05. This also drops low-score primary detections. No new confidence threshold is fitted.'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('local','prior','root','out','score','report'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--pin',required=True)
    p.add_argument('--profiles',nargs='+',required=True)
    main(p.parse_args())
