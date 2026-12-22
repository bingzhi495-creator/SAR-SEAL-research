"""Longer matched-budget baseline. Run once on a new private training directory."""
from datetime import datetime
from pathlib import Path
import argparse,os,subprocess,sys,time,json
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'sar_design_20261222'
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','init','gpu'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--until',required=True)
    a=p.parse_args()
    end=datetime.fromisoformat(a.until).timestamp()
    left=min(end-time.time(),3600.)
    if left<120:raise RuntimeError('Training window closed')
    with (a.work/'first.started').open('x') as f:f.write(str(os.getpid()))
    try:
        rc=subprocess.run([str(a.gpu),'-I','-B','-X','utf8','-u',str(PREV/'phase.py'),'--work',str(a.work),
          '--init',str(a.init),'--tag','long_base','--steps','9600','--size','160','--batch','20','--seed','8111'],
          timeout=left).returncode
    except subprocess.TimeoutExpired:rc=124
    with (a.work/'first.done').open('x')as f:json.dump(dict(returncode=rc,at=time.time()),f)
    sys.exit(rc)
