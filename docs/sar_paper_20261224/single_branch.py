"""Remove only the specialist from first-weight HRSID inference, with no retraining."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
LIGHT=HERE.parent/'sar_light_20261224'
sys.path.insert(0,str(LIGHT))
from assess_runs import args,read,ev,digest,summarize,save
from score_replay import audit
def main(a):
    assert a.split=='test' and a.data=='hrs'
    t,doc=audit('test')
    db,_,gray,shore,labels=ev.get(a)
    results=LIGHT/'results'
    first=read(results/'test0.json')
    assert first['labels']==labels and first['predictions']==digest(results/'test_pred.json')
    f=a.private/'test/half_trim.jsonl'
    assert digest(f)==doc['hashes']['half_trim']
    q,_=ev.quality(db,ev.document(f),gray,shore)
    rec=dict(source=digest(Path(__file__)),labels=labels,prediction=digest(f),first=digest(results/'test0.json'),
          main_only=summarize(q),with_specialist=first['results']['half_trim'])
    print(rec)
    save(a.out,rec)
if __name__=='__main__':
    p=args();p.add_argument('--private',type=Path,required=True)
    main(p.parse_args())
