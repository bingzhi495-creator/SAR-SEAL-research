"""Post-hoc: keep the models fixed and substitute measured SLC for the same target candidates."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from transfer import CACHE,DAYS,HERE,MODES,ROOT,SEEDS,TARGET,VIEWS,Net,assess,predict,ranks,read,sha,source_table,write


def central_rank(x):
    # Four central cells span 80 m on each side. Input is already normalized within each window.
    return (x[:,14:18,14:18].mean(axis=(1,2))+1)/2


def main(src):
    source=read(HERE/'source_results.json');x,y,days,tr,held,_,_=source_table(src,'acquisitions')
    assert source['source_file_sha256']==sha(src)
    arrays=[];ys=[];bases=[];dates=[]
    for d in DAYS:
        with np.load(ROOT/'gfw_candidate_transfer/private'/(d+'.npz'),allow_pickle=False) as f:
            arrays.append(ranks(f['focused']));ys.extend(f['y']);bases.extend(f['base']);dates.extend([d]*len(f['y']))
    ty=np.asarray(ys);td=np.asarray(dates);focus=np.concatenate(arrays)
    with np.load(TARGET,allow_pickle=False) as prev:
        keep=np.isin(prev['day'],DAYS)
        assert np.array_equal(ty,prev['y'][keep]) and np.array_equal(bases,prev['base'][keep]) and np.array_equal(td,prev['day'][keep])
        targets={m:prev[m][keep] for m in VIEWS}
    subsets={d:td==d for d in DAYS};subsets['pooled']=np.ones(len(ty),dtype=bool)
    def score(p,cut):return {d:assess(ty[s],p[s],cut) for d,s in subsets.items()}
    output={}
    for k in MODES:
        values=[]
        for seed in SEEDS:
            file=CACHE/'weights'/f'{k}_{seed}.pt';assert sha(file)==source['weight_digests'][file.name]
            net=Net();net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True));values.append(predict(net,focus))
        output[k]=score(np.mean(values,axis=0),source['ensemble'][k]['cut'])
    allgroups={}
    for p,label in zip(x[tr],y[tr]):
        h=hashlib.sha256(p.tobytes()).digest();allgroups.setdefault(h,[]).append(int(label))
    diagnostic=dict(source_held=assess(y[held],central_rank(x[held]),None),
        target={k:score(central_rank(arr),None) for k,arr in dict(focused=focus,**targets).items()})
    write(HERE/'paired_focus_check.json',dict(posthoc=True,source_weights_and_thresholds_frozen=True,
          target_candidates=len(ty),full_row_labels_original_scores_and_order_equal=True,
          external_source_ensemble_on_official_focused_vh=output,central_80m_mean_rank=diagnostic,
          source_training_exact_duplicate_clusters=sum(len(v)>1 for v in allgroups.values()),
          source_training_exact_duplicate_clusters_with_disagreeing_labels=sum(len(set(v))>1 for v in allgroups.values())))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,required=True)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);main(ap.parse_args().source)
