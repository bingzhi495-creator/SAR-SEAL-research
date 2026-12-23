"""Apply the same low-score sensitivity control to the previous three-detector system."""
from pathlib import Path
import sys,argparse,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from support import ev,read,digest,save,unpack,unique_high

def main(a):
    reference=read(HERE.parent/'sar_rebuild_20261223/results/system_test.json')['results']
    docs=[]
    for tag in ('joint','joint_size'):
        p=a.prior/(tag+'.jsonl')
        assert digest(p)==reference[tag]['sha256']
        docs.append(unpack(p))
    data=[unique_high(x,y) for x,y in zip(*docs)]
    assert len(data)==1962
    with a.temp.open('x') as f:
        for d in data:f.write(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n')
    db,g=ev.ground_truth(a.root/'annotations/test2017.json','test')
    ev.initialize(db,g,None,None)
    _,stats,_=ev.score(('joint',a.temp,digest(a.temp)))
    save(a.out,dict(source=digest(Path(__file__)),support=digest(HERE/'support.py'),result=stats,
        raw=reference['joint']['sha256'],calibrated=reference['joint_size']['sha256']))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','prior','out','temp'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
