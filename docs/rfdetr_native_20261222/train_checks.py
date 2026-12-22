"""Independently verify completed cache chunks, input identity, updates and native score order."""
from pathlib import Path
from hashlib import sha256
import argparse
import json


STOCK='STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl'


def read(path):
    return json.loads(path.read_bytes())


def h(path):
    return sha256(path.read_bytes()).hexdigest()


def signature(raw):
    out=[]
    for row in map(json.loads,raw.splitlines()):
        out.append((row['image_id'],row['native_ranks'],[d['score'] for d in row['coco']]))
    return out


def run(a):
    result={}
    for s in ['5202','5203']:
        root=a.dest/s
        rec=dict(chunks={},training={},replays={})
        for split,n in [('dev',705),('rsdd',74),('fit',2937)]:
            base=root/'id'/split
            report=read(base/'cache.json')
            assert report['seed']==int(s) and report['images']==n
            assert all(h(base/name)==value['sha256'] for name,value in report['files'].items())
            assert sum(r['count'] for r in report['files'].values())==report['windows']
            rec['chunks'][split]={k:v for k,v in report.items() if k!='files'}
            if split=='fit':continue
            assert h(base/STOCK)==h(a.previous/s/'cf'/split/'boost_lower'/STOCK)==report['sha256']
            expected=signature((base/STOCK).read_bytes())
            assert len(expected)==n
            rec['replays'][split]={}
            for stage in ['patch','spin']:
                directory=root/stage/'id'/split
                arms=read(directory/'export.json')['arms']
                for tag,v in arms.items():
                    file=directory/tag/STOCK
                    assert h(file)==v['sha256'] and signature(file.read_bytes())==expected
                    if tag.endswith('_swap'):assert v['added']==v['deleted']
                    if tag in ('shuffle','image'):
                        assert h(root/'patch'/'id'/split/tag/STOCK)==v['sha256']
                rec['replays'][split][stage]=dict(arms=len(arms),exact_scores_and_rank=True)
        for name in ('image','shape','shuffle','combo','shift','lie'):
            folder=root/'heads'/name
            info=read(folder/'train.json')
            assert info['seed']==int(s) and info['kind']==name
            assert info['input_sha256']==h(root/'id/fit/cache.json')
            assert info['steps']==1200 and info['batch']==32 and min(info['grad1'],info['grad2'])>0
            assert info['sha256']==h(folder/'net.pt')
            rec['training'][name]=info
        result[s]=rec
    with a.out.open('x',encoding='utf8') as f:
        json.dump(result,f,allow_nan=False,indent=2)
        f.write('\n')
    print('verified 12 train runs, 136 exported candidate rosters')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('dest','previous','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
