"""Two co-located early-domain supervision choices with three sealed external-source initializations."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True

import numpy as np
from scipy.spatial import cKDTree
import torch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'ossdd_source_transfer'))
from transfer import MODES,SEEDS,Net,assess,fit_model,init_digest,predict,ranks,read,sha,threshold,write
from fit import schedule

DATA=Path('D:/SAR_PUBLIC_RD_CONTINUATION_20261201');CACHE=DATA/'ossdd_adaptation/private'
SOURCE=DATA/'ossdd_source_transfer/private';OLD=DATA/'subaperture_comparison/private'
PRIOR=ROOT/'gfw_candidate_transfer/private';EARLY=('20200407','20200421','20200511');HELD=('20200514','20200630')
BRANCHES=('early_focused','early_rd')


def table(days):
    fields={k:[] for k in ('focused','rd','y','base','day')}
    for day in days:
        with np.load(PRIOR/(day+'.npz'),allow_pickle=False) as f:
            for k in ('focused','rd'):fields[k].append(ranks(f[k]));assert np.array_equal(fields[k][-1],f[k])
            for k in ('y','base'):fields[k].append(f[k])
            fields['day'].append(np.full(len(f['y']),day))
    result={k:np.concatenate(v) for k,v in fields.items()}
    with np.load(OLD/'windows.npz',allow_pickle=False) as f:
        select=np.isin(f['day'],days)
        for k in ('y','base','day'):assert np.array_equal(result[k],f[k][select])
        assert np.array_equal(result['rd'],f['prior_stft_power'][select])
        result['near_m']=f['nearest_training_m'][select]
    return result


def load_source(mode,seed,record):
    name=f'{mode}_{seed}.pt';p=SOURCE/'weights'/name;assert sha(p)==record['weight_digests'][name]
    net=Net();net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True));return net


def training():
    q=table(EARLY);y=q['y'];assert (len(y),int(y.sum()))==(174,104)
    src=read(ROOT/'ossdd_source_transfer/training_lock.json');old=read(ROOT/'subaperture_comparison/results.json');weights=CACHE/'weights';weights.mkdir(exist_ok=True,parents=True)
    cuts={};train_pred={};replay={};digests={};check=None
    with np.load(OLD/'scores.npz',allow_pickle=False) as past:
        for seed in SEEDS:
            order=schedule(y,np.arange(len(y)),seed)
            order_hash=hashlib.sha256(b''.join(np.r_[ix,n].astype('<i8').tobytes() for ix,n in order)).hexdigest()
            assert order_hash==old['shared_initialization_and_sampling'][str(seed)]['batch_and_augmentation_indices'];replay[str(seed)]=order_hash
            for mode in MODES:
                model=load_source(mode,seed,src);key=f'{mode}_zero_{seed}';train_pred[key]=predict(model,q['rd'])
                for branch,channel in zip(BRANCHES,('focused','rd')):
                    key=f'{mode}_{branch}_{seed}';model=load_source(mode,seed,src)
                    if mode=='random_initialization' and branch=='early_rd':
                        torch.manual_seed(seed);fresh=Net();assert init_digest(model)==init_digest(fresh)
                        v=past[f'prior_stft_power_{seed}'][:len(y)]
                        if seed==SEEDS[0]:
                            fit_model(model,q[channel],y,order);p=predict(model,q['rd']);check=float(np.max(np.abs(p-v)));assert check<2e-6
                            torch.save(model.state_dict(),weights/'random_rd_replay11.pt')
                        train_pred[key]=v
                    else:
                        fit_model(model,q[channel],y,order)
                        file=weights/(key+'.pt');torch.save(model.state_dict(),file);digests[file.name]=sha(file)
                        # Calibration uses only the same representation that supplied this branch's supervision.
                        train_pred[key]=predict(model,q[channel])
    for mode in MODES:
        for stage in ('zero',*BRANCHES):
            keys=[f'{mode}_{stage}_{s}' for s in SEEDS]
            for key in keys:cuts[key]=threshold(y,train_pred[key])
            cuts[f'{mode}_{stage}']=threshold(y,np.mean([train_pred[k] for k in keys],axis=0))
    np.savez_compressed(CACHE/'training_scores.npz',**train_pred)
    write(HERE/'training_lock.json',dict(source_commitment=sha(ROOT/'ossdd_source_transfer/training_lock.json'),source_days=list(EARLY),
        train_ships=int(y.sum()),train_explicit_nonship=int((y==0).sum()),seeds=SEEDS,trainable_parameters=22345,
        updates=96,batch_size=32,each_batch_ship=16,threshold_representation='own early training view per adaptation branch; early RD in zero-step diagnostic',
        label_and_augmentation_schedule_matches_older_RD_experiment=replay,weight_digests=digests,thresholds=cuts,
        reused_random_early_rd_rows_for_seeds=list(SEEDS),first_seed_training_replay_max_abs=check,
        reused_earlier_result_sha256=sha(ROOT/'subaperture_comparison/results.json'),new_models_fitted=15,
        additional_exact_recipe_replay=1,used_heldout_labels_for_training_or_selection=False))


def evaluate():
    lock=read(HERE/'training_lock.json');src=read(ROOT/'ossdd_source_transfer/training_lock.json');cuts=lock['thresholds']
    q=table(HELD);day,y=q['day'],q['y'];masks={d:day==d for d in HELD};masks['pooled']=np.ones(len(y),bool);masks['at_least_1km']=q['near_m']>=1000
    assert (len(y),int(y.sum()),int(masks['at_least_1km'].sum()),int(y[masks['at_least_1km']].sum()))==(203,104,107,71)
    run={};avg={};scores={};err=0.;before=0.;seen=table(EARLY);n=len(seen['y'])
    def metrics(p,c):return {k:assess(y[v],p[v],c) for k,v in masks.items()}
    with np.load(OLD/'scores.npz',allow_pickle=False) as previous,np.load(SOURCE/'target_scores.npz',allow_pickle=False) as zero:
        for mode in MODES:
            run[mode]={};avg[mode]={}
            for stage in ('zero',*BRANCHES):
                outputs=[];info={}
                for seed in SEEDS:
                    key=f'{mode}_{stage}_{seed}'
                    if stage=='zero':
                        p=predict(load_source(mode,seed,src),q['rd']);v=zero[f'prior_stft_power_{mode}_{seed}'];before=max(before,float(np.max(np.abs(p-v))));assert np.array_equal(p,v)
                    elif mode=='random_initialization' and stage=='early_rd':
                        p=previous[f'prior_stft_power_{seed}'][n:];assert len(p)==len(y)
                        if seed==SEEDS[0]:
                            net=Net();net.load_state_dict(torch.load(CACHE/'weights/random_rd_replay11.pt',map_location='cpu',weights_only=True))
                            both=np.concatenate([seen['rd'],q['rd']]);z=predict(net,both);err=float(np.max(np.abs(z-previous[f'prior_stft_power_{seed}'])));assert err<2e-6
                    else:
                        file=CACHE/'weights'/(key+'.pt');assert sha(file)==lock['weight_digests'][file.name]
                        net=Net();net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True));p=predict(net,q['rd'])
                    outputs.append(p);scores[key]=p;info[str(seed)]=metrics(p,cuts[key])
                avg[mode][stage]=metrics(np.mean(outputs,axis=0),cuts[f'{mode}_{stage}']);run[mode][stage]=info
    np.savez_compressed(CACHE/'target_scores.npz',**scores)
    write(HERE/'results.json',dict(lock_sha256=sha(HERE/'training_lock.json'),all_inputs_at_evaluation='VH real-valued 64-pulse RD power projection',
        full_zero_step_replay_max_abs=before,prior_random_rd_complete_first_seed_replay_max_abs=err,
        per_seed=run,average_probability=avg,original_proposal=metrics(q['base'],None),constant=metrics(np.full(len(y),.5),None),
        complete_scene_detection_scored=False,october_used=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('train','evaluate'))
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);args=parser.parse_args()
    training() if args.stage=='train' else evaluate()
