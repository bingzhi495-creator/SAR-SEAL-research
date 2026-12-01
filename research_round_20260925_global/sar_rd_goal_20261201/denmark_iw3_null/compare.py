"""Match unlabeled ocean controls to per-burst counts using published historical aggregate summaries only."""
import argparse
import numpy as np
from background import ROOT,OUT,PRIVATE,OLD,NEW,OPS,read,save,stats


def records(indices):
    if tuple(indices)==OLD:
        old=read(ROOT/"marine_observability/result.json")
        known={}
        for i in indices:
            scope=old["scopes"][f"{i}_120"]
            known[i]=dict(nominal=scope["candidates_bracketed_in_official_focused_polygon"],exclusions=scope["exclusions"],operators={})
            for op in OPS:
                p=scope["results"]["power"][op]
                f=scope["results"]["reference"][op]
                n=scope["paired"][op+"_paired"]
                if p["evaluable"]!=n or f["evaluable"]!=n:
                    raise ValueError("Old channel counts differ from the common eval population")
                known[i]["operators"][op]=dict(evaluable=n,rd=p,focused=f,
                    high_at_both=scope["paired"].get(op+"_both_high",0))
        repeat=dict(unique_known=old["across_two_bursts_unique_candidates"],segment_pairs=old["candidate_burst_pairs"],
            repeated_candidates=old["repeated_candidate_ids_across_bursts"],first_evaluable=None)
        return known,repeat
    new=read(ROOT/"denmark_iw3_repeat/results.json")
    if tuple(new["iw3_groups"])!=NEW:
        raise ValueError("Unexpected new-segment roster")
    known={int(r["group"]):dict(nominal=r["nominal_bracketed"],exclusions=r["exclusions"],operators=r["paired"]) for r in new["group_records"]}
    repeat=dict(unique_known=new["unique_bracketed_in_nominal_footprints"],segment_pairs=new["overlap_candidate_burst_pairs"],
        repeated_candidates=new["candidates_in_multiple_bursts"],first_evaluable=new["first_evaluable_per_unique_candidate"])
    return known,repeat


def draw_controls(pair,block,how_many,rng):
    if how_many==0:
        return np.zeros((2000,3),int)
    if len(pair)<how_many:
        raise ValueError("Insufficient control cells for same-size resampling")
    pools={k:np.flatnonzero(block==k) for k in np.unique(block)}
    output=np.empty((2000,3),int)
    for rep in range(2000):
        picks=[]
        chosen=set()
        while len(picks)<how_many:
            before=len(picks)
            for k in rng.permutation(list(pools)):
                available=pools[k]
                if chosen:
                    available=available[[v not in chosen for v in available]]
                if len(available):
                    ix=int(rng.choice(available))
                    picks.append(ix)
                    chosen.add(ix)
                if len(picks)==how_many:
                    break
            if len(picks)==before:
                raise ValueError("No eligible spatial blocks remaining")
        high=pair[picks]>=.95
        output[rep]=[high[:,0].sum(),high[:,1].sum(),high.all(axis=1).sum()]
    return output


def calculate(idx):
    known,repeat=records(idx)
    report=dict(groups=list(idx),historical_position_reporting=repeat,channels=["RD","focused","both"],
        resamples=2000,bootstrap_interpretation="conditional descriptive matched-control replay; no independence claim",
        strata={},operators={})
    for op in OPS:
        obs=np.zeros(3,int)
        bgs=[]
        denominator=0
        weighted=np.zeros(3,float)
        census=np.zeros(4,int)
        census_weighted=np.zeros(3,float)
        sims=np.zeros((2000,3),int)
        autos={c:[] for c in ("power","reference")}
        for i in idx:
            meta=read(OUT/f"background_{i}.json")
            with np.load(PRIVATE/f"ranks_{i}.npz",allow_pickle=False) as data:
                pair=data[op]
                block=data[op+"_block"]
            s=meta["operators"][op]
            complete=read(OUT/f"census_{i}.json")["operators"][op]
            census+=np.asarray([complete["evaluable"],*complete["high_counts"]],int)
            z=known[i]["operators"][op]
            assert z["evaluable"]==z["rd"]["evaluable"]==z["focused"]["evaluable"]
            n=z["evaluable"]
            highs=np.asarray([z["rd"]["at_or_above_p95"],z["focused"]["at_or_above_p95"],z["high_at_both"]])
            denominator+=n
            obs+=highs
            bgs.append(pair)
            r=report["strata"].setdefault(i,dict(nominal_known=known[i]["nominal"],known_exclusions=known[i]["exclusions"],operators={}))
            r["operators"][op]=dict(known=z,sampled_background=s["sea"],equal_spatial_block=s["spatial_blocks"]["equal_block_mean_fraction"])
            if n:
                if not len(pair):
                    raise ValueError("Missing control for a nonempty known stratum")
                weighted+=n*np.array(s["sea"]["fraction"])
                census_weighted+=n*np.array(complete["fraction"])
                sims+=draw_controls(pair,block,n,np.random.default_rng(137*(i+1)+42+OPS.index(op)))
            for c in autos:
                entry=s["near_neighbour"].get(c,{})
                if entry.get("rho") is not None:
                    autos[c].append((entry["rho"],entry["shuffled_rho"]))
        src=dict(known_segment_pairs=denominator,observed_high=obs.tolist(),sampled_background_pooled=stats(np.concatenate(bgs)),
                 median_of_segment_neighbour_rho_and_shuffled_rho={c:np.median(vals,axis=0).tolist() if vals else None for c,vals in autos.items()})
        src["matched_expected_high_from_cell_weighted_segments"]=weighted.tolist()
        src["entire_lattice"]=dict(evaluable=int(census[0]),high=census[1:].tolist(),
            fraction=(census[1:]/census[0]).tolist() if census[0] else None,
            expected_high_after_matching_known_counts_by_segment=census_weighted.tolist())
        src["observed_minus_matched_high_fraction"]=((obs-weighted)/denominator).tolist() if denominator else None
        src["spatially_balanced_same_size_replay"]=dict(mean=sims.mean(0).tolist(),
            central_95pct_counts=np.percentile(sims,[2.5,97.5],axis=0,method="nearest").tolist(),
            repetitions_at_or_above_observed=(sims>=obs).sum(0).tolist(),
            smoothed_tail_fraction=((1+(sims>=obs).sum(0))/2001).tolist()) if denominator else None
        report["operators"][op]=src
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cohort",choices=("old","new"))
    key=p.parse_args().cohort
    save(OUT/("comparison_"+key+".json"),calculate(OLD if key=="old" else NEW))
