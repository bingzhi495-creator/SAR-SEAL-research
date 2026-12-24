"""Run a frozen HRSID model on a single grayscale image."""
from pathlib import Path
import sys,argparse
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from predictor import Predictor,digest,verify,read,save,F,RES,v,cv2,np
def run(a):
    first=verify(RES/'selection.json','bf8bf405e950ef05b0ab88fc3e87ab83de35a4c2b56d395bc50062436788d260')
    path=RES/'followup.json'
    assert digest(path)=='0354f8decd752046254454b55d9287ed6eb02127d7d1157ff1983a46a227a761'
    assert digest(HERE/'predictor.py')==read(RES/'online_check.json')['predictor']
    cfg=read(path)['runs'][a.variant]
    v.deploy.setup()
    a.pin=first['plan'];a.plan=F/'results/plan.json'
    plan=v.deploy.checks(a)
    inp=cv2.imdecode(np.fromfile(a.image,'u1'),0)
    if inp is None or inp.shape!=(800,800):raise ValueError('Expected an 800 x 800 SAR chip')
    net=Predictor(a,cfg,plan['models'][cfg['arm']])
    rows=net(inp,a.image_id)
    save(a.out,rows)
    print(a.variant,net.params,len(rows),sum(r['score']>=.30 for r in rows))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('night','bank','model','cache','image','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--image-id',type=int,default=0)
    p.add_argument('--variant',choices=['ref','extra','filtered','full','speed','native','overlap'],default='extra')
    run(p.parse_args())
