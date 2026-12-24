"""Repeat image-only inference without changing the first round selection."""
import argparse,sys,copy
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import vessels as v
import ssdd as s
sys.path.insert(0,str(HERE))
import fusion
assert Path(fusion.__file__).resolve()==HERE/'fusion.py'
from data import digest,read,save
import torch,json

def run(a):
    lock=read(a.lock)
    assert digest(a.lock)==a.sha
    for key,pin in lock['sources'].items():assert digest(HERE/key)==pin
    root=a.cache
    a.cache=root/('r'+str(a.rep))
    a.split='test'
    if a.data=='hrs':
        a.det=['wide'];a.head=['longmask']
        assert lock['hrs']['chosen']==dict(key='wide_longmask',level=1,boost=0)
        for m,seed in [('wide',9201),('longmask',9513)]:
            assert read(a.cache/m/'train.json')['seed']==seed+101*a.rep
        v.run(a)
        src=a.out/'candidates.jsonl'
        assert digest(src)==read(a.out/'receipt.json')['sha256']
        base=a.old/'test_pair/size.jsonl'
        assert digest(base)==read(HERE/'results/hrs_test.json')['hashes']['base']
        extra={z['image_id']:z['groups'] for z in map(json.loads,src.read_bytes().splitlines())}
        raw=fusion.document(base)
        assert raw.keys()==extra.keys()
        out=fusion.rows(raw,extra,lock['hrs']['chosen'])
        with (a.out/'chosen.jsonl').open('x') as f:
            for i,r in out.items():f.write(json.dumps(dict(image_id=i,coco=r),allow_nan=False)+'\n')
        outputs={'chosen':digest(a.out/'chosen.jsonl')}
    else:
        a.methods=lock['ssdd']
        assert len(a.methods)==7
        def load(c,key,name,module):
            folder=c.previous/('fit_ssdd_r'+str(c.rep)+'_'+name) if key=='base' else c.cache/key
            t=read(folder/'train.json')
            assert t['seed']==(9201 if name=='det' else 9513)+101*c.rep
            assert t['steps']==(2200 if name=='det' else 1800)
            assert digest(c.dataset/'train.json')==(t['train'] if name=='det' else t['samples']['sha256'])
            w=folder/'ema.pt'
            pin=digest(w)
            assert pin==t.get('sha256',t.get('weights'))
            if key=='base':
                q=read(HERE.parent/'sar_repeat_20261223/results'/('ours_ssdd_'+str(c.rep)+'.json'))
                assert q['run']['train'][name]['weights']==pin
            else:
                r=read(folder/('sampling.json' if name=='det' else 'completion.json'))
                assert pin==r['weights'] and r['history']==digest(folder/'train.json')
            net=copy.deepcopy(module)
            net.load_state_dict(torch.load(w,map_location='cpu',weights_only=True),strict=True)
            return net.eval(),pin
        s.branch=load
        s.run(a)
        outputs=read(a.out/'receipt.json')['outputs']
    save(a.out/'replay.json',dict(outputs=outputs,index=a.rep,model_lock=a.sha,receipt=digest(a.out/'receipt.json'),
         extension=digest(Path(__file__))))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cache','previous','dataset','old','root','work','night','bank','model','out','manifest','lock'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--data',choices=['hrs','ssdd'],required=True)
    p.add_argument('--rep',type=int,choices=[1,2],required=True)
    p.add_argument('--sha',required=True)
    run(p.parse_args())
