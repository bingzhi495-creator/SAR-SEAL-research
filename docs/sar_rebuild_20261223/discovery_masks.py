"""Recompute the whole downstream model with one additional self-trained discovery stream."""
import argparse,sys,json
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_gain_20261223'))
sys.path.insert(0,str(HERE))
import raster,query_data as q,query_net as net,query_masks as masks
from query_data import read,save,digest,roster,NAMES
import assemble,refined
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor

def prepare(a):
    src=a.disco/(a.arm+'_'+a.split)
    m=read(src/'infer.json')
    assert m['source']==digest(HERE/'discovery.py') and digest(src/'multi.json')==m['sha256']
    assert m['arm']==a.arm and m['roster']==NAMES[a.split]
    a.inputs=([a.night/'d_base_8201/multi.json',a.bank/'deep8201/multi.json'] if a.split=='val'
        else [a.cache/'det'/k/'multi.json' for k in ['d_base_8201','deep8201']])
    orig=(a.bank if a.split=='val' else a.cache)/'deep_pair/boxes.json'
    assert digest(orig)==q.PINS[a.split]
    frozen=read(orig)
    assert [digest(f) for f in a.inputs]==frozen['meta']['sources']
    a.grid=['mask']*2;a.weights=[1.]*2;a.cut=.02;a.oracle=False
    prior,_=assemble.collect(a)
    assert prior==frozen['data']
    a.folder=a.out/(a.arm+'_'+a.split)
    a.folder.mkdir()
    a.inputs.append(src/'multi.json')
    a.weights.append(1.);a.grid.append('mask')
    data,pins=assemble.collect(a)
    meta=dict(split=a.split,roster=NAMES[a.split],images=len(data),oracle=False,grid=a.grid,
        boxes=sum(map(len,data.values())),sources=pins,weights=a.weights,cut=a.cut)
    save(a.folder/'boxes.json',dict(meta=meta,data=data))
    print('proposals',a.arm,meta['boxes'],flush=True)
    return data

@torch.inference_mode()
def get_query(a,boxes):
    plan=read(HERE/'results/query_plan.json')
    assert digest(a.model/'training.json')==plan['training'] and plan['arm']=='11'
    trained=masks.hist(a)
    imgs=q.Archive(a.root)
    files=roster(a.root,a.work,a.split,a.manifest)
    arrays=[];start=0
    try:
        for i,v in boxes.items():
            if not v:continue
            pic=imgs.image(files[int(i)])
            pix,g,j,rel,valid=q.features(pic,np.asarray(v,dtype='f'))
            arrays.append((pix,g,j+start,rel,valid))
            start+=len(v)
    finally:imgs.close()
    d={k:torch.from_numpy(np.concatenate(v)).to('cuda') for k,v in zip(
        ['image','geom','neighbors','relation','valid'],zip(*arrays))}
    result=[]
    for seed in net.SEEDS:
        k='11_'+str(seed)
        f=a.model/(k+'.pt')
        assert digest(f)==trained['runs'][k]['weights']
        model=net.CandidateQuery('11').to('cuda',memory_format=torch.channels_last)
        model.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
        result.append(net.infer(model,d))
    return np.mean(result,axis=0)

def predict(a):
    boxes=prepare(a)
    a.heads=['m_iso_8113','m_iso_8112'];a.edges=['b_edge_8302'];a.zoom=.93;a.tta=4
    query=get_query(a,boxes)
    raster.generate(a)
    mat={'plain':('main_quality',2,None,0.),'joint':('main_quality',2,query,.60)}
    tasks=[];i=0
    for iid,rows in boxes.items():
        tasks.append((int(iid),i,rows))
        i+=len(rows)
    assert i==len(query)
    # None of the tensors in the private cache is needed after scoring.
    # A single CPU process avoids re-initializing the CUDA environment in child interpreters.
    masks.init(a.folder,mat)
    files={k:a.out/'pred'/(a.arm+'_'+k+'.jsonl') for k in mat}
    with ExitStack() as ctx:
        sinks={k:ctx.enter_context(f.open('x',encoding='utf8')) for k,f in files.items()}
        for task in tasks:
            for k,v in masks.one(task).items():sinks[k].write(v+'\n')
    save(a.folder/'receipt.json',dict(source=digest(Path(__file__)),boxes=digest(a.folder/'boxes.json'),
        fields=digest(a.folder/'main/fields.json'),native=digest(a.folder/'main_native/native.json'),
        assembly=digest(Path(assemble.__file__)),query=digest(HERE/'results/query_plan.json'),
        raster=digest(Path(raster.__file__)),refined=digest(Path(refined.__file__)),
        outputs={k:digest(f) for k,f in files.items()}))
    print('VERIFIED',a.arm,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','work','night','bank','model','cache','disco','out','manifest','plan'):
        p.add_argument('--'+k,type=Path,required=k not in ('plan','manifest'))
    p.add_argument('--pin')
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--arms',nargs='+',default=['old','00','01','10','11'])
    a=p.parse_args()
    assert __debug__
    if a.split=='test':
        assert digest(a.plan)==a.pin
        plan=read(a.plan)
        assert a.arms==[plan['arm']] and plan['mask_program']==digest(Path(__file__))
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.42)
    (a.out/'pred').mkdir(exist_ok=True,parents=True)
    for a.arm in a.arms:predict(a)
    print('COMPLETE',a.arms,flush=True)
