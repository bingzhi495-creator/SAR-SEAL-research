"""Deploy the source-fitted heads on the archived April phase-union positions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely import covers,from_wkb,points,prepare

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"candidate_suppression_scale"))
import external as ex
from score_stage import assign,matching_graph

DAY="20240403"
CACHE=ex.DATA/HERE.name
PRIOR=ex.DATA/"april_staggered_cnn"
PREVIOUS=HERE.parent/"april_staggered_cnn"
HEADS=("anchor_logit_cubic","consensus_logit")
HASH="3b596f00e30a8cd88a82d975efc0eddcb072dc85e5139a097817ac10db4aca2d"
CUTS={"old_probability":0.5868316292762756,"anchor_logit_cubic":0.712481854655077,"consensus_logit":0.7370957334886284}


def collect_votes(meta,original):
    sys.path.insert(0,str(HERE.parent/"october_phase_consensus"))
    import phase_vote as voting
    model=voting.prior
    model.torch.set_num_threads(2)
    model.torch.use_deterministic_algorithms(True)
    net,relative,scores,_,_,_,_=model.bind(ex.PROJECT)
    nets,registration=model.checkpoints(ex.PROJECT,net)
    assert json.loads(json.dumps(registration))==ex.read(ex.PROJECT/"october_model_transfer/registration.json")
    observed=np.full((len(original),4),np.nan)
    seen=np.zeros(len(original),bool)
    checked=0
    direct_error=0.
    for group,entry in zip(meta["groups"],meta["parts"]):
        ids=np.flatnonzero(original[:,0]==group)
        geom=from_wkb((ex.PROJECT/f"denmark_rd_blind_search/private/new/domain_{group}.wkb").read_bytes())
        prepare(geom)
        for part in entry["parts"]:
            suffix=part["part"]
            with np.load(PRIOR/str(group)/f"means_{suffix}.npz",allow_pickle=False) as arr:
                power,valid,eligible,xy=(arr[x] for x in ("power","valid","eligible","xy"))
            rr,cc=np.nonzero(eligible)
            distance,where=cKDTree(xy[rr,cc]).query(original[ids,1:3])
            chosen=distance==0
            index=ids[chosen]
            r,c=rr[where[chosen]],cc[where[chosen]]
            assert len(set(index))==len(index) and not seen[index].any()
            seen[index]=True
            for j,phase in enumerate(model.PHASES):
                dy,dx=map(int,phase)
                p,v,allowed,coords=(z[dy::2,dx::2] for z in (power,valid,eligible,xy))
                core=model.center_mask(v,allowed)
                a,b=np.nonzero(core)
                core[a,b]=covers(geom,points(coords[a,b]))
                field=model.surface(p,core,relative,scores,nets["sea_background"])
                dense=np.full(power.shape,-np.inf)
                dense[dy::2,dx::2]=field
                val,n=voting.nearest_phase_readout(dense,(r,c))
                observed[index,j]=val
                own=(r%2==dy)&(c%2==dx)
                np.testing.assert_array_equal(val[own],original[index[own],3])
                assert np.all(n[own]==1)
                peaks=field==ndimage.maximum_filter(field,3,mode="constant",cval=-np.inf)
                assert peaks[r[own]//2,c[own]//2].all()
                for k in np.unique(np.linspace(0,len(index)-1,min(16,len(index)),dtype=int)):
                    ref,nref=voting.direct_neighbor_check(dense,r[k],c[k])
                    assert nref==n[k]
                    checked+=1
                    if nref:
                        direct_error=max(direct_error,abs(ref-val[k]))
    assert seen.all() and direct_error<1e-12
    return observed,checked,direct_error


def freeze():
    sys.path.insert(0,str(HERE.parent/"focused_source_consensus"))
    from calibrate import apply
    model_path=ex.DATA/"focused_source_consensus/readout.json"
    assert ex.sha(model_path)==HASH
    artifact=ex.read(model_path)
    source=artifact["readouts"]["ensemble"]
    assert not artifact["uses_target_labels"] and artifact["source_date_split"]==["20200427","20200527","20200620"]
    for head in HEADS:
        assert abs(source["thresholds"][head]-CUTS[head])<1e-15
    previous=ex.read(PREVIOUS/"blind.json")
    assert ex.sha(PRIOR/"ranked.npz")==previous["sha256"] and not previous["uses_broadcast"]
    with np.load(PRIOR/"ranked.npz",allow_pickle=False) as z:
        original=z["union"]
    meta,_=ex.domain(DAY)
    assert len(original)==83638 and len(set(map(tuple,original[:,:3])))==len(original)
    votes,checked,diff=collect_votes(meta,original)
    count=np.isfinite(votes).sum(1)
    full=count==4
    raw=np.repeat(original[:,3,None],3,axis=1)
    raw[full,1]=votes[full].mean(1)
    raw[full,2]=np.sort(votes[full],axis=1)[:,-2]
    np.testing.assert_array_equal(raw[~full],np.repeat(original[~full,3,None],3,axis=1))
    outs={"old_probability":original.copy()}
    for head in HEADS:
        p=apply(raw,head,source["models"][head])
        assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
        order=np.argsort(-p,kind="stable")
        outs[head]=np.column_stack((original[order,:3],p[order]))
    CACHE.mkdir(parents=True,exist_ok=True)
    path=CACHE/"ranked.npz"
    np.savez_compressed(path,**outs)
    # Used only for an independent algebra check; neither cube nor row scores are published.
    np.save(CACHE/"features.npy",raw)
    ex.save(HERE/"blind.json",dict(uses_target_reference=False,sha256=ex.sha(path),feature_sha256=ex.sha(CACHE/"features.npy"),
            source_readout_sha256=HASH,upstream_candidate_sha256=previous["sha256"],candidates=len(original),
            area_km2=meta["combined_exposure_km2"],vote_counts={str(k):int(v) for k,v in sorted(Counter(count).items())},
            all_original_own_probabilities_and_peak_positions_exact=True,source_thresholds=CUTS,
            count_above_source_threshold={k:int(np.sum(a[:,3]>=CUTS[k])) for k,a in outs.items()},
            budgets=previous["area_caps"],direct_checks=checked,direct_max_abs_difference=diff))


def evaluate():
    reg=ex.read(HERE/"blind.json")
    path=CACHE/"ranked.npz"
    assert ex.sha(path)==reg["sha256"] and not reg["uses_target_reference"] and reg["source_readout_sha256"]==HASH
    refs=ex.ordinary_references(DAY)
    results={}
    by_id={}
    positions={}
    old=ex.read(PREVIOUS/"results.json")["methods"]["union"]
    with np.load(path,allow_pickle=False) as arch:
        for key in ("old_probability",*HEADS):
            a=arch[key]
            edges,_=matching_graph(a[:,:3],refs)
            cuts={**reg["budgets"],"source_threshold":int(np.count_nonzero(a[:,3]>=CUTS[key])),"full":len(a)}
            results[key],by_id[key],positions[key]={},{},{}
            for mode,n in cuts.items():
                eligible={e:d for e,d in edges.items() if e[1]<n}
                assigned={str(rad):assign(a[:n,:3],eligible,len(refs),rad,False) for rad in ex.GATES}
                results[key][mode]=dict(alarms=n,by_radius_m={g:m[0] for g,m in assigned.items()})
                by_id[key][mode]={g:m[1] for g,m in assigned.items()}
                if mode!="full":
                    positions[key][mode]=set(map(tuple,a[:n,:3]))
                if key=="old_probability":
                    assert results[key][mode]["by_radius_m"]==old[mode]["by_radius_m"] and old[mode]["alarms"]==n
    paired={}
    for base in ("old_probability",HEADS[0]):
        left,right=base,HEADS[1]
        paired[base]={}
        for mode in ("low","medium","source_threshold","full"):
            matched={}
            for rad in map(str,ex.GATES):
                x,y=by_id[left][mode][rad],by_id[right][mode][rad]
                uq=all(results[k][mode]["by_radius_m"][rad]["ambiguous_matched_identity_count"]==0 for k in (left,right))
                matched[rad]=dict(both=len(x&y),base_only=len(x-y),consensus_only=len(y-x),neither=len(refs)-len(x|y),
                                  matched_reference_sets_unique=uq)
            paired[base][mode]=dict(shared_candidate_positions=(len(positions[left][mode]&positions[right][mode])
                                            if mode!="full" else len(a)),matched=matched)
    ex.save(HERE/"results.json",dict(eligible_reference_count=len(refs),blind_sha256=ex.sha(HERE/"blind.json"),
                     fixed_positions=len(a),rows=results,overlap_vs_consensus=paired,operational_precision=None,
                     operational_false_alarm_density=None))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("freeze","evaluate"))
    (freeze if parser.parse_args().stage=="freeze" else evaluate)()
