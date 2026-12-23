"""Evaluate locked COCO instance predictions. Fixed thresholds and foreground diagnostics."""
import sys,argparse,json,functools
from pathlib import Path
import cv2,numpy as np
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'sar_efficiency_20261223'
sys.path[:0]=[str(HERE),str(HERE.parent/'sar_transfer_20261223'),str(HERE.parent/'sar_rebuild_20261223')]
from assess import read,digest,save,evaluate,weights,version
from data import Archive
from diagnose import analyze
from shore_sources import groups

def document(file):
    rows=[json.loads(x) for x in file.read_bytes().splitlines()]
    table={r['image_id']:r['coco'] for r in rows}
    assert len(rows)==len(table)
    for k,z in table.items():
        assert len(z)<=100 and all(t['image_id']==k and t['category_id']==1 and 0<=t['score']<=1 for t in z)
    return table

def subset(db,keys):
    return dict(db,images=[r for r in db['images'] if r['id'] in keys],
        annotations=[r for r in db['annotations'] if r['image_id'] in keys])

def quality(db,obs,load_gray,shore,repeat=None):
    assert set(obs)==set(r['id'] for r in db['images'])
    stats,reps=evaluate(db,obs,repeat)
    diag=analyze(db,obs,load_gray,shore)
    assert max(abs(stats[k]-diag['all'][k]) for k in ('omission','spill','fgIoU'))<1.e-8
    # ID zero can be confused with unmatched by older COCO versions.
    if min(t['id'] for t in db['annotations'])>0:
        assert all(stats[k]==diag['all'][k] for k in ('TP','FP','FN'))
    sections={}
    if shore is not None:
        for name,ids in [('inshore',shore),('offshore',set(obs)-shore)]:
            s,_=evaluate(subset(db,ids),{i:obs[i] for i in ids})
            sections[name]=s
    return dict(metrics=stats,diagnosis=diag,by_site=sections),reps

def get(a):
    shore=None
    if a.data=='ssdd':
        label=a.dataset/(a.split+'.json')
        meta=read(HERE.parent/'sar_domain_train_20261223/results/split_ssdd.json')['splits'][a.split]
        assert digest(label)==meta['sha256']
        data=read(label)
        if a.split=='test':
            src=a.reference/'ssdd/test_inshore.json'
            assert digest(src)==read(HERE.parent/'sar_transfer_20261223/results/ssdd.json')['splits']['test_inshore']['sha256']
            names=set(r['file_name'] for r in read(src)['images'])
            shore={r['id'] for r in data['images'] if r['file_name'] in names}
            assert len(shore)==len(names)
        load=lambda name:cv2.imdecode(np.frombuffer((a.dataset/'images'/name).read_bytes(),'u1'),0)
        parent=a.previous/('ssdd_'+a.split+'_both')
        base=parent/'cal.jsonl'
        assert digest(base)==read(parent/'receipt.json')['outputs']['cal']
    else:
        if a.split=='val':
            label=a.cache/'hrs/val.json'
            assert digest(label)==read(HERE/'results/input.json')['val']['sha256']
            base=a.old/'outline_pair/adapt_diagonal_prev.jsonl'
            assert digest(base) in str(read(OLD/'results/outline_pair.json'))
        else:
            label=a.root/'annotations/test2017.json'
            ref=read(OLD/'results/test.json')
            assert digest(label)==ref['ground_truth']
            base=a.old/'test_pair/size.jsonl'
            assert digest(base)==ref['results']['pair_size']['sha256']
            shore=set(groups(a.root,a.metadata)[0]['inshore'])
        arc=Archive(a.root);load=arc.image
        data=read(label)
        for t in data['images']:t['acquisition_group']=t['file_name'].split('_')[0]
    names={r['id']:r['file_name'] for r in data['images']}
    @functools.lru_cache(maxsize=96)
    def load_gray(i):return load(names[i])
    data['info']={}
    return data,base,load_gray,shore,digest(label)

def run(a):
    cv2.setNumThreads(1)
    db,base,load,shore,pin=get(a)
    table=dict(base=base)
    for k,f in a.extra:
        assert k not in table
        table[k]=Path(f)
    if a.ssdd_folder:
        rec=read(a.ssdd_folder/'receipt.json')
        assert rec['split']==a.split and rec['source']==digest(HERE/'ssdd.py')
        for k,v in rec['outputs'].items():
            f=a.ssdd_folder/(k+'.jsonl')
            assert digest(f)==v
            if k=='base_base':
                assert document(f)==document(base)
                continue
            table[k]=f
    boot=weights(db,a.draws) if a.draws else None
    summary={};contrasts={};hashes={}
    for k,f in table.items():
        obs=document(f)
        hashes[k]=digest(f)
        summary[k],rep=quality(db,obs,load,shore,boot)
        if boot:
            if k=='base':first=rep
            else:
                delta=rep-first
                contrasts[k]=dict(delta=float(delta[0]),interval95=np.quantile(delta[1:],[.025,.975]).tolist())
        d=summary[k]['diagnosis'];v=summary[k]['metrics']
        print(k,*[round(v[j],3) if v[j]!=None else None for j in ('AP','APl','AP75','FP','FN','omission','spill')],
            d['weak']['TP'],d['large']['TP'],d['large']['low_recoverable'],flush=True)
    save(a.out,dict(data=a.data,split=a.split,labels=pin,hashes=hashes,results=summary,
         scoring=digest(Path(__file__)),diagnose=digest(HERE/'diagnose.py'),version=version('pycocotools'),
         bootstrap=a.draws,groups=boot[1].shape[1] if boot else None,contrasts=contrasts))

def parser():
    p=argparse.ArgumentParser()
    for k in ('cache','root','old','previous','dataset','metadata','reference','out'):
        p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--data',choices=['hrs','ssdd'],required=True)
    p.add_argument('--split',choices=['val','test'],required=True)
    p.add_argument('--draws',type=int,default=0)
    p.add_argument('--extra',nargs=2,action='append',default=[])
    p.add_argument('--ssdd-folder',type=Path)
    return p
if __name__=='__main__':run(parser().parse_args())
