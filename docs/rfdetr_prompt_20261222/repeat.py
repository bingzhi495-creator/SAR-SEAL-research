"""Paired equal-parameter VAL552 experiment, separate process per fit. See refine-logs/REPEAT_PLAN.md."""
import argparse
import sys
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))

def run(a):
    import torch
    import native_head as h
    from data import read,save,digest
    import refine
    tag=a.kind+'_'+str(a.seed)
    parent=a.work/'replicas'/tag
    cache=a.work/'fit'/'cache.json'
    primary=read(HERE/'results'/'native_train.json')
    assert primary['cache_sha256']==digest(cache)
    assert primary['source_sha256']==digest(Path(h.__file__))
    assert tag!='spatial_5281'
    val=a.work/'val_rr'
    assert read(val/'proposals.json')['meta']['split']=='val'
    assert digest(val/'proposals.json')==read(a.work/'lock_val'/'receipt.json')['proposal']
    assert digest(a.root/'annotations/train2017.json')==read(HERE/'results'/'lock_val.json')['gt_sha256']
    assert a.seed in (5281,5282)
    class Pointwise(h.LocalContrast):
        def forward(self,gray,prompt):
            y=torch.log1p(gray*8.)
            c=torch.cat((gray.square(),gray.sqrt(),gray/(gray+.2),prompt),dim=1)
            z=self.local(c)
            return torch.cat((c,gray,y,prompt.square(),gray*prompt,self.horizontal(z),self.vertical(z)),dim=1)
    if a.kind=='point':h.LocalContrast=Pointwise
    h.SEED=a.seed
    # Preserve an incomplete first execution and rerun from seed in a new directory.
    if parent.exists() and not (parent/'native1'/'train.json').exists():
        parent=parent/'retry'
    parent.mkdir(parents=True)
    shutil.copytree(cache.parent,parent/'fit')
    assert digest(parent/'fit'/'cache.json')==primary['cache_sha256']
    h.train(parent)
    train=read(parent/'native1'/'train.json')
    assert train['parameters']==primary['parameters'] and train['seed']==a.seed
    assert train['steps']==2400 and train['batch']==32 and train['probe_initial']!=train['probe_final']
    torch.cuda.empty_cache()
    folder=parent/'val'
    folder.mkdir()
    for file in val.iterdir():
        if file.is_file() and not file.name.startswith('local'):
            shutil.copyfile(file,folder/file.name)
    for name in ('rs_train.txt','rs_val.txt'):shutil.copyfile(a.work/name,parent/name)
    cfg=argparse.Namespace(root=a.root,work=parent,folder=folder,nets=['local'],tta=4,batch=32,manifest=None)
    refine.run(cfg)
    save(a.out,dict(tag=tag,split='val',variant=a.kind,training=train,source_sha256=digest(Path(__file__)),
        validation=read(folder/'local.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','root','out'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--kind',choices=['spatial','point'],required=True)
    p.add_argument('--seed',choices=[5281,5282],required=True,type=int)
    run(p.parse_args())
