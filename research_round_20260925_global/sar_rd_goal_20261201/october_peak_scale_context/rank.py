"""Measure true metric annuli on legacy CNN peaks. No broadcast observations or coordinates enter ranking."""
from collections import Counter,defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
DATA=Path(os.environ.get("SAR_RD_DATA_ROOT","D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
STUDY=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
WORK=DATA/HERE.name
DAY="20241026"
NAMES=("cnn","original_z","coverage","point_near","point_far","area_near","area_far")
RADII=(360.,840.,1680.)
CAPS=(56,280)

def get(p):
    return json.loads(p.read_bytes())

def put(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def box(a,n):
    a=np.pad(a,((n//2+1,n//2),(n//2+1,n//2))).cumsum(0).cumsum(1)
    return a[n:,n:]+a[:-n,:-n]-a[n:,:-n]-a[:-n,n:]

def ring(a):
    return box(a,13)-box(a,5)

def z_at(target,vals):
    return (target-vals.mean())/max(vals.std(),.25)

def run(support_only=False):
    src=DATA/"scandinavia_candidate_context"/f"pool_{DAY}.npz"
    old=get(HERE.parent/"scandinavia_candidate_context/blind.json")["dates"][DAY]
    assert digest(src)==old["pool_hash"]
    with np.load(src) as pool:
        xy,scores=pool["locations"],pool["scores"]
    assert len(xy)==old["retained_proposals"]==42886
    oldz=scores[:,3]
    data=np.tile(oldz[:,None],(1,len(NAMES)))
    data[:,0]=scores[:,0]
    data[:,2]=0
    meta=get(STUDY/"october_independent_pass/domain.json")
    per_part={}; assigned=Counter()
    matches=defaultdict(list); check_error=0.;numeric_checks=0
    for group in meta["parts"]:
        g=group["group"]
        in_group=np.flatnonzero(xy[:,0]==g)
        for part in group["parts"]:
            suffix=part["suffix"]
            raw=DATA/"october_independent_pass/private"/str(g)/f"sea_{suffix}.npz"
            with np.load(raw) as arr:
                m,power,focus=arr["mask"],arr["power"],arr["reference"]
                points=np.full((*m.shape,2),np.nan)
                points[m]=arr["xy"]
            valid=m&np.isfinite(power)&np.isfinite(focus)&(power>0)&(focus>0)
            n=ring(valid.astype(int))
            core=ndimage.binary_erosion(valid,structure=np.ones((3,3)))&(n>=100)
            assert int(core.sum())==part["searched_cells"]
            if not core.any():
                continue
            db=np.zeros(valid.shape)
            db[valid]=10*np.log10(power[valid])
            db[valid]-=np.median(db[valid])
            mean=ring(db)/np.maximum(n,1)
            var=np.maximum(ring(db**2)/np.maximum(n,1)-mean**2,0)
            native_xy=points[valid]
            tree=cKDTree(native_xy)
            dist,ix=tree.query(xy[in_group,1:],distance_upper_bound=1e-6)
            rc=np.column_stack(np.nonzero(valid))
            hit=dist<1e-6
            candidates,local_indices=in_group[hit],ix[hit]
            rows,cols=rc[local_indices].T
            preferred=core[rows,cols]
            candidates,local_indices=candidates[preferred],local_indices[preferred]
            rows,cols=rows[preferred],cols[preferred]
            check=(db[rows,cols]-mean[rows,cols])/np.sqrt(var[rows,cols])
            errs=np.abs(check-oldz[candidates])
            part_matches=0;part_usable=0
            corrected=errs<2e-5
            candidates,local_indices=candidates[corrected],local_indices[corrected]
            rows,cols=rows[corrected],cols[corrected]
            areas=np.pi*np.diff(np.array(RADII)**2)
            expected=areas/(part["projected_km2"]*1e6/core.sum())
            db_true=10*np.log10(power[valid].astype(float))
            for ix_start in range(0,len(candidates),512):
                chunk=slice(ix_start,ix_start+512)
                neighborhoods=tree.query_ball_point(xy[candidates[chunk],1:],RADII[-1])
                for j,(k,r,c,inds) in enumerate(zip(candidates[chunk],rows[chunk],cols[chunk],neighborhoods)):
                    center=xy[k,1:]
                    distances=np.linalg.norm(native_xy[inds]-center,axis=1)
                    sample=np.asarray(inds)
                    vals=[db_true[sample[(distances>lo)&(distances<=hi)]] for lo,hi in zip(RADII,RADII[1:])]
                    coverage=min(1.,min(len(v)/n for v,n in zip(vals,expected)))
                    card=tuple(len(v) for v in vals)
                    usable=coverage>=.70
                    point=db_true[local_indices[ix_start+j]]
                    level=10*np.log10(power[r-1:r+2,c-1:c+2].astype(float).mean())
                    levels=np.array([z_at(value,sea) for value in (point,level) for sea in vals]) if usable else np.repeat(oldz[k],4)
                    matches[k].append((coverage,usable,levels))
                    part_usable+=usable;part_matches+=1
                    if j==0 and ix_start%2048==0:
                        distances=np.sqrt(np.sum((native_xy-center)**2,axis=1))
                        reference=[db_true[(distances>lo)&(distances<=hi)] for lo,hi in zip(RADII,RADII[1:])]
                        assert card==tuple(len(v) for v in reference)
                        if usable:
                            checked=[(value-v.mean())/max(.25,float(np.sqrt(((v-v.mean())**2).mean())))
                                     for value in (point,level) for v in reference]
                            check_error=max(check_error,float(np.max(np.abs(levels-checked))))
                        numeric_checks+=1
            per_part[f"{g}_{suffix}"]=dict(geometry_and_prior_score_matches=part_matches,
                sufficient_two_rings=int(part_usable),mean_cell_area_m2=float(part["projected_km2"]*1e6/core.sum()))
    admitted=np.zeros(len(xy),bool)
    for i in range(len(xy)):
        recs=matches[i]
        if len(recs)!=1:
            assigned["ambiguous" if recs else "unassigned"]+=1
            continue
        coverage,ok,values=recs[0]
        data[i,2]=coverage;data[i,3:]=values;admitted[i]=ok
        assigned["both_rings" if ok else "insufficient"]+=1
    assert numeric_checks>=7 and check_error<1e-7 and np.isfinite(data).all()
    assert sum(assigned.values())==len(xy)
    ranks=np.stack([np.argsort(-a,kind="stable") for a in data.T])
    cuts={}
    for j,key in enumerate(NAMES):
        cuts[key]={}
        for cap in CAPS:
            accepted=ranks[j,:cap]
            cuts[key][str(cap)]=dict(insufficient_ring_or_assignment=int((~admitted[accepted]).sum()),
                tied_across_pool_at_last_selected_score=int((data[:,j]==data[accepted[-1],j]).sum()))
    assert np.array_equal(ranks[0],np.arange(len(xy)))
    assert not cKDTree(xy[:,1:]).query_pairs(240)
    out=WORK/"ranking.npz"
    if support_only:
        receipt=get(HERE/"blind.json")
        assert digest(out)==receipt["rank_file_digest"]
        with np.load(out) as original:
            assert np.array_equal(original["locations"],xy) and np.array_equal(original["ranks"],ranks)
        target=WORK/"common_support.npy"
        np.save(target,admitted)
        put(HERE/"support_blind.json",dict(source_receipt=digest(HERE/"blind.json"),support_digest=digest(target),
            admitted=int(admitted.sum()),excluded=int((~admitted).sum()),all_primary_orderings_and_locations_unchanged=True))
        return
    np.savez_compressed(out,locations=xy,ranks=ranks)
    put(HERE/"blind.json",dict(date=DAY,groups=meta["groups"],area_km2=meta["combined_exposure_km2"],
        cells=meta["summed_searched_native_cells"],fixed_candidates=len(xy),methods=NAMES,
        actual_alarm_counts=CAPS,original_pool_digest=digest(src),rank_file_digest=digest(out),
        coverage=assigned,by_part=per_part,score_cut_diagnostics=cuts,ranking_without_broadcast_references=True,
        checked_direct_annuli=numeric_checks,maximum_direct_score_error=check_error))
    print(assigned,"directions",numeric_checks,flush=True)

if __name__=="__main__":
    WORK.mkdir(exist_ok=True)
    run("--support-only" in sys.argv)

