"""Audit archived *native semantic* boundary controls; no weights are deserialized."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from statistics import mean,stdev
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rfdetr_prompt_20261222'))
from evaluate import JPG_TEST,JPG_TRAIN,digest,unique


def load(p):
    return json.loads(p.read_bytes(),object_pairs_hook=unique)


def check(folder,variant,seed):
    key='hrsid_'+variant+'_unetpp400_full'+('_seed'+str(seed) if seed!=42 else '')
    train=folder/'runs/logs'/(key+'_train.json')
    test=folder/'runs/metrics'/(key+'_eval.json')
    weights=folder/'runs/checkpoints'/(key+'_latest.pth')
    t,v=load(train),load(test)
    a,b=t['run_metadata'],v['run_metadata']
    assert datetime.fromisoformat(a['generated_utc'])<=datetime.fromisoformat(b['generated_utc'])
    assert t['seed']==a['seed']==seed and t['epochs']==50 and not t['loaded_checkpoint']
    assert len(t['history'])==50 and all(row['num_batches']==1821 for row in t['history'])
    assert a['model']['checkpoint']['sha256']==b['model']['checkpoint']['sha256']==digest(weights)
    assert a['config']['sha256']==b['config']['sha256']
    assert a['train_dataset']['json_file']['sha256']==JPG_TRAIN
    assert a['dataset']['json_file']['sha256']==b['dataset']['json_file']['sha256']==JPG_TEST
    assert a['model']['class_name']==b['model']['class_name']=={'clean':'CleanUNetPlusPlus','boundary':'BoundaryUNetPlusPlus'}[variant]
    assert v['threshold']==.5 and v['num_images']==1962
    tp,fp,fn,tn=[v[k] for k in ['tp','fp','fn','tn']]
    assert tp+fp+fn+tn==1962*400*400 and tp+fn==1407323
    dice=2*tp/(2*tp+fp+fn)
    assert abs(v['dice']-dice)<1.e-10
    return dict(train_log_sha256=digest(train),eval_log_sha256=digest(test),
                config_at_training=a['config']['sha256'],weight_sha256=digest(weights),
                trained_utc=a['generated_utc'],evaluated_utc=b['generated_utc'],
                tp=tp,fp=fp,fn=fn,tn=tn,dice=100*dice,foreground_iou=100*tp/(tp+fp+fn))


def main(a):
    assert __debug__ and not a.out.exists()
    rows=[]
    for seed in [42,43,44]:
        row={tag:check(a.project,tag,seed) for tag in ('clean','boundary')}
        row.update(seed=seed,delta=row['boundary']['dice']-row['clean']['dice'])
        rows.append(row)
        print(seed,row['clean']['dice'],row['boundary']['dice'],row['delta'])
    stats={}
    for key in ['clean','boundary','delta']:
        values=[r[key] if key=='delta' else r[key]['dice'] for r in rows]
        stats[key]=dict(mean=mean(values),sample_sd=stdev(values))
    item=dict(source_sha256=digest(Path(__file__)),split='test',train_gt=JPG_TRAIN,test_gt=JPG_TEST,
              protocol='Archived 400-pixel per-pixel Dice in percent, threshold 0.50, 1962 test images, 50 epochs, 1821 batches per epoch. Derived from native confusion counts. No inference by this script. Delta is boundary minus clean in points.',
              seeds=rows,stats=stats)
    with a.out.open('x',encoding='utf8',newline='\n') as f:
        json.dump(item,f,indent=2,allow_nan=False)
    print('VERIFIED',stats)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args())
