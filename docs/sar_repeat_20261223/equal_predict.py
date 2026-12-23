"""Run the unchanged single-scale inference function on the equal-size control roster."""
from pathlib import Path
import sys,argparse
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_domain_train_20261223'))
import target
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','night','work','bank','model','local','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--domain',choices=['equal'],required=True)
    p.add_argument('--profile',choices=['native'],required=True)
    p.add_argument('--split',choices=['test'],required=True)
    p.add_argument('--variant',choices=['both'],required=True)
    p.add_argument('--suffix',choices=['','_r1','_r2'],default='')
    a=p.parse_args()
    meta=target.read(HERE/'results'/'split_equal.json')
    assert target.digest(a.local/'equal'/'test_images.json')==meta['splits']['test']['roster']
    assert target.digest(a.local/'equal'/'train.json')==meta['splits']['train']['sha256']
    target.run(a)
