"""Use the GPU for the first longer detector while other jobs are being staged."""
import argparse,json,time,sys,subprocess
from datetime import datetime
from pathlib import Path
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','root','init','night','gpu'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--until',required=True)
    a=p.parse_args()
    until=datetime.fromisoformat(a.until).timestamp()
    while not (a.night/'first.done').exists() and time.time()<until-90:
        time.sleep(3)
    delay=min(3600.,until-time.time())
    if delay<90:raise RuntimeError('End of training window')
    prog=Path(__file__).resolve().parent/'det_experiment.py'
    out=a.night/'d_base_8201'
    try:
        code=subprocess.run([str(a.gpu),'-I','-B','-X','utf8','-u',str(prog),'fit','--work',str(a.work),
            '--root',str(a.root),'--out',str(out),'--init',str(a.init),'--variant','base','--seed','8201',
            '--steps','10500','--batch','8'],timeout=delay).returncode
    except subprocess.TimeoutExpired:code=124
    with (a.night/'warm.done').open('x')as f:json.dump(dict(returncode=code,at=time.time()),f)
    sys.exit(code)
