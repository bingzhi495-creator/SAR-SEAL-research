"""Regenerate frozen candidate scores from the closed, non-oracle R50 or R50+101 proposals."""
from pathlib import Path
import argparse, sys
import numpy as np
HERE=Path(__file__).resolve().parent
PRE=HERE.parent/'sar_rebuild_20261223'
sys.path[:0]=[str(PRE),str(HERE.parent/'rfdetr_prompt_20261222')]
from query_data import read,save,Archive,digest,features,roster,NAMES

def check(folder,split,arm):
    record=read(folder/'boxes.json')
    f=read(folder/'main/fields.json')
    b=read(folder/'main_native/native.json')
    t=record['meta']
    assert not t['oracle'] and t['split']==split and t['roster']==NAMES[split]
    assert t['grid']==['mask']*(1 if arm=='mono' else 2)
    assert t['cut']==.02 and t.get('mask_shift',0)==0 and t['boxes']==b['boxes']
    assert f['tta']==4 and f['zoom']==.93 and f['size']==160
    assert digest(folder/'boxes.json')==f['proposals'] and digest(folder/'main/fields.json')==b['fields']
    w=read(HERE.parent/'sar_gain_20261223/results/locked_plan.json')['weights']
    assert f['weights']=={k:w[k] for k in (['m_iso_8113'] if arm=='mono' else ['m_iso_8113','m_iso_8112'])}
    assert b['weights']=={'b_edge_8302':w['b_edge_8302']}
    assert digest(folder/'main_native/x.npy')==b['sha256'] and digest(folder/'main_native/origin.npy')==b['origin']
    for name,val in f['cache'].items():assert digest(folder/'main'/name)==val
    return record

def main(a):
    import torch,cv2,query_net
    torch.set_num_threads(1);cv2.setNumThreads(1)
    boxes=check(a.folder,a.split,a.arm)['data']
    files=roster(a.root,a.work,a.split,a.manifest)
    assert set(boxes)==set(map(str,files)) and __debug__
    items=[];n=0
    reader=Archive(a.root)
    try:
        for iid,v in boxes.items():
            if not v:continue
            x,g,ii,r,m=features(reader.image(files[int(iid)]),np.asarray(v,'f'))
            items.append((x,g,ii+n,r,m));n+=len(v)
    finally:reader.close()
    src=read(PRE/'results/training.json')
    assert digest(PRE/'query_net.py')==src['source'] and digest(PRE/'query_data.py')==src['input_source']
    data={k:torch.from_numpy(np.concatenate(v)).cuda() for k,v in zip(('image','geom','neighbors','relation','valid'),zip(*items))}
    nets=[]
    for seed in query_net.SEEDS:
        name='11_'+str(seed)
        wt=a.model/(name+'.pt')
        assert digest(wt)==src['runs'][name]['weights']
        net=query_net.CandidateQuery('11')
        net.load_state_dict(torch.load(wt,weights_only=True,map_location='cpu'))
        nets.append(query_net.infer(net.to('cuda',memory_format=torch.channels_last),data))
    scores=np.mean(nets,axis=0)
    assert np.isfinite(scores).all() and len(scores)==n
    with a.out.open('xb') as stream:np.save(stream,scores)
    report=dict(count=n,arm=a.arm,split=a.split,sha256=digest(a.out),input=digest(a.folder/'boxes.json'),
        fields=digest(a.folder/'main/fields.json'),native=digest(a.folder/'main_native/native.json'),
        training=digest(PRE/'results/training.json'),source=digest(Path(__file__)))
    save(a.out.with_suffix('.json'),report)
    print(a.arm,a.split,n,digest(a.out),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','work','model','folder','manifest','out'):p.add_argument('--'+k,type=Path,required=k!='manifest')
    p.add_argument('--arm',choices=['mono','pair'],required=True)
    p.add_argument('--split',choices=['val','test'],required=True)
    main(p.parse_args())
