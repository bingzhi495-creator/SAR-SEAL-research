"""Strict replay for the Dec 24 run whose output field 'decision' contains the model-plan pin.

produce.run validated the decision before constructing Engine. timing_base.setup
subsequently replaced a.pin with the earlier model-plan hash. Keep those original
files immutable. Verify both hashes, decision provenance, chosen arms, engine, and
every input file here before allowing any historical test scores.
"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import assess_runs as ar
from assess_runs import R,read,digest,save
ORIGINAL=ar.audit
DECISION='50298dab01aea3e65ddb1624d7bad4192e7a575c620344bac6881cf8ea005100'
PLAN='7e6fe8e9e1001aefae30929284564d92c7c0059b001cef930c38d2615b7ca0c7'
def audit(stage):
    if stage=='val':return ORIGINAL(stage)
    assert stage=='test'
    speed,val=ORIGINAL('val')
    q=read(R/'test_pred.json')
    assert q['decision']==val['decision']==PLAN==digest(HERE.parent/'sar_efficiency_20261223/results/plan.json')
    assert digest(R/'decision.json')==DECISION
    d=read(R/'decision.json')
    assert d['validation']==digest(R/'val.json') and d['source']==digest(HERE/'assess_runs.py')
    assert d['predict']==q['source']==digest(HERE/'produce.py') and q['split']==stage
    assert q['speed']==d['speed']==digest(R/'speed.json') and q['engine']==speed['engine']
    assert d['runs']==list(q['hashes'])==list(q['primary_boxes']) and q['images']==1962
    assert read(R/'val.json')['predictions']==digest(R/'val_pred.json')
    return speed,q

def receipt(f,obj):
    obj=dict(obj,replay=digest(Path(__file__)),decision_lock=DECISION,model_plan=PLAN)
    save(f,obj)

if __name__=='__main__':
    ar.audit=audit
    ar.save=receipt
    method=sys.argv.pop(1)
    if method=='share':
        import share
        share.score()
    else:
        c=ar.args();c.add_argument('--private',type=Path,required=True)
        c.add_argument('--rep',type=int,choices=[0,1,2],required=True)
        if method=='routing':
            import routing_score as rs
            c.add_argument('--pin',required=True);runner=rs.run
        else:
            assert method=='main'
            c.set_defaults(keys=None);runner=ar.run
        a=c.parse_args()
        assert a.split=='test'
        runner(a)
