"""Fixed-cost comparison of existing HRSID profiles with the same long-vessel route."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
PROFILES=('pair','mono','dual2','native')
PIN='0354f8decd752046254454b55d9287ed6eb02127d7d1157ff1983a46a227a761'
def config(k):
    assert k in PROFILES
    return dict(arm=k,route='extra',shore=None,complete=None)

def decide(rows,timing):
    # Existing validation tolerance from stage four. Test scores never enter here.
    ref=rows['pair']
    keep=[k for k in PROFILES if rows[k]['AP']>=ref['AP']-.5 and rows[k]['APl']>=ref['APl']-1]
    return max(keep,key=lambda k:timing[k]['fps'])
