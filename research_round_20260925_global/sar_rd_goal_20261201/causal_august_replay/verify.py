"""Reconstruct the August bank, coverage, score groups and September matching independently."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "older_rd_candidate_replay"))
from replay import core, grid

AUG, SEP = "20200824", "20200910"
R = 6371008.8
SHIFTS = {"historical": 0, "east": 30, "west": -30}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tiles(data, day, sub=False):
    if sub:
        with np.load(data / "multidate_dense_control" / (day + "_domain.npz")) as archive:
            for name in archive.files:
                yield tuple(map(int, name.split("_"))), archive[name]
        return
    folder = data / "dense_polar_channels" / day
    for name in read(folder / "grid.json")["files"]:
        with np.load(folder / name) as entry:
            y, x = entry["offset"]
            r, c, h, w = entry["core"]
            yield (y + r, x + c), entry["domain"][r:r+h, c:c+w]


def plane(tiles_):
    pieces = list(tiles_)
    h = max(r+t.shape[0] for (r,c), t in pieces)
    w = max(c+t.shape[1] for (r,c), t in pieces)
    mask = np.zeros((h,w), dtype=bool)
    for (r,c), block in pieces:
        mask[r:r+block.shape[0],c:c+block.shape[1]] = block
    return mask


def pixel_lookup(mask, r, c):
    within = (r >= 0) & (c >= 0) & (r < mask.shape[0]) & (c < mask.shape[1])
    return within & mask[np.clip(r,0,mask.shape[0]-1), np.clip(c,0,mask.shape[1]-1)]


def angles(calls, affine, inverse, shift_cols=0):
    x = affine.c + affine.a * (calls[:,2] + .5 + shift_cols)
    y = affine.f + affine.e * (calls[:,1] + .5)
    return np.deg2rad(inverse.transform(x,y))


def direct_scores(current, common, affine, inverse, shift, archive_angles, old_logits, lock):
    scores = current[:,0].copy()
    lon, lat = archive_angles
    current_lon, current_lat = angles(current[common], affine, inverse, shift)
    # For a positive penalty only the 207 old scores above the threshold matter.
    for i,lo,la in zip(np.flatnonzero(common), current_lon, current_lat):
        haversine = np.sin(.5*(la-lat))**2 + np.cos(la)*np.cos(lat)*np.sin(.5*(lo-lon))**2
        selected = old_logits[4 * R**2 * haversine <= 200**2]
        if len(selected):
            scores[i] -= min(1., (selected.max()-lock)/1.25)
    order = np.argsort(-scores, kind="stable")
    return np.column_stack([scores,current[:,1:]])[order]


def classify(calls, affine, inverse, refs):
    lon,lat=angles(calls,affine,inverse)
    xyz=R*np.stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)),axis=1)
    positions=np.stack([p for _,p in refs])
    kinds=np.array([kind for kind,_ in refs])
    seen=set()
    labels=[]
    for center,near in zip(xyz,cKDTree(positions).query_ball_point(xyz,200)):
        if not len(near):
            labels.append("unmatched")
            continue
        ships=[i for i in near if kinds[i]=="ship"]
        new=[i for i in ships if i not in seen]
        if new:
            hit=min(new,key=lambda k:np.linalg.norm(center-positions[k]))
            seen.add(hit)
            labels.append("tp")
        elif ships:
            labels.append("duplicate")
        elif "uncertain" in kinds[near]:
            labels.append("ignored")
        else:
            assert "nonship" in kinds[near]
            labels.append("explicit_nonship")
    return np.array(labels)


def check_metrics(row,counts,ships,area):
    tp=counts["tp"]
    fp=counts["explicit_nonship"]+counts["duplicate"]+counts["unmatched"]
    assert counts==Counter(row["breakdown"])
    assert (tp,fp,ships-tp)==(row["tp"],row["fp"],row["fn"])
    assert row["precision"]==(tp/(tp+fp) if tp+fp else None)
    assert row["recall"]==tp/ships and np.isclose(row["fp_per_1000_km2"],1000*fp/area)


def metrics(calls,roles,ref,area,n,locks):
    scores=calls[:,0]
    for name,cut in locks.items():
        row=ref["locked"][name]
        assert row["threshold"]==cut
        check_metrics(row,Counter(roles[scores>=cut]),n,area)
    endpoints=np.r_[np.flatnonzero(np.diff(scores)!=0),len(scores)-1]
    tp=np.cumsum(roles=="tp")[endpoints]
    fp=np.cumsum(np.isin(roles,["unmatched","explicit_nonship","duplicate"]))[endpoints]
    rank=ref["ranking"]
    budget=fp<=np.floor(area/1000)
    pr=tp/np.maximum(tp+fp,1)
    assert rank["candidates"]==len(calls)
    assert rank["maximum_possible_hits_at_all_emitted_calls"]==tp[-1]
    assert rank["max_tp_at_area_budget"]==np.max(tp[budget],initial=0)
    assert rank["largest_recall_at_precision90_density1"]==np.max(tp[budget&(pr>=.9)],initial=0)/n
    assert rank["any_joint_p90_r80_d1"]==bool(np.any(budget&(pr>=.9)&(tp/n>=.8)))
    ap=np.dot(np.diff(np.r_[0,tp])/n,pr)
    assert abs(ap-rank["ap_step_noninterpolated"])<1e-12
    if tp[-1]>=.8*n:
        j=endpoints[np.flatnonzero(tp>=.8*n)[0]]
        row=rank["first_group_at_recall80"]
        assert scores[j]==row["threshold"]
        check_metrics(row,Counter(roles[:j+1]),n,area)
    else:
        assert rank["first_group_at_recall80"] is None
    return {"candidates":len(calls),"distinct_score_groups":len(endpoints),"locked_points":len(locks),
            "equal_recall_tp":(rank["first_group_at_recall80"] or {}).get("tp"),
            "equal_recall_extra":(rank["first_group_at_recall80"] or {}).get("fp"),
            "max_tp_area_budget":rank["max_tp_at_area_budget"],"max_tp_area_and_p90":int(np.max(tp[budget&(pr>=.9)],initial=0))}


def verify(data):
    records=read(HERE/"results.json")
    lockfile=HERE.parent/"dense_polar_channels"/"thresholds.json"
    assert hashlib.sha256(lockfile.read_bytes()).hexdigest()==records["july_thresholds_sha256"]
    locks=read(lockfile)["locks"]["aligned"]
    assert locks==records["thresholds"]
    cutoff=locks["cal_recall80"]
    source=data/"older_rd_candidate_replay"
    with np.load(source/(AUG+"_full.npz")) as z:
        old=z["ordinary"]
    high=old[old[:,0]>cutoff]
    assert len(high)==records["source_high_count"] and len(old)==records["source_candidate_count"]
    aug_grid, aug_inv=grid(AUG)
    sep_grid, sep_inv=grid(SEP)
    assert aug_grid.a==sep_grid.a==20 and aug_grid.e==sep_grid.e==-20
    assert aug_inv.source_crs==sep_inv.source_crs
    dr=(aug_grid.f-sep_grid.f)/20
    dc=(sep_grid.c-aug_grid.c)/20
    assert dr==round(dr) and dc==round(dc)
    dr,dc=int(dr),int(dc)
    aug=plane(tiles(data,AUG))
    assert np.isclose(aug.sum()*.0004,records["source_area_km2"])
    assert pixel_lookup(aug,old[:,1].astype(int),old[:,2].astype(int)).all()
    old_angles=angles(high,aug_grid,aug_inv)
    references,_,_=core.reference_sets(SEP,data)
    verified={}
    for scope,key in (("full","full_supported"),("sub","external_supported")):
        archive=records["scopes"][scope]
        coverage=records["coverage"][scope]
        refs,area=references[key]
        n=sum(kind=="ship" for kind,_ in refs)
        assert np.isclose(area,archive["area_km2"]) and n==archive["ships"]
        assert Counter(k for k,p in refs)==archive["reference_roles"]
        counts=np.zeros(3,int)
        for (r,c),arr in tiles(data,SEP,scope=="sub"):
            rr,cc=np.nonzero(arr)
            hit=[pixel_lookup(aug,rr+r+dr,cc+c+dc+shift) for shift in SHIFTS.values()]
            counts+=[len(rr),hit[0].sum(),np.logical_and.reduce(hit).sum()]
        for field,count in zip(("total","historical_center","all_three"),counts):
            item=records["areas"][scope][field]
            assert item["cells"]==count and np.isclose(item["km2"],count*.0004)
        with np.load(source/f"{SEP}_{scope}.npz") as z:
            base=z["ordinary"]
        rr,cc=base[:,1:].astype(int).T
        admitted={k:pixel_lookup(aug,rr+dr,cc+dc+s) for k,s in SHIFTS.items()}
        fair=np.logical_and.reduce(list(admitted.values()))
        assert fair.sum()==coverage["common_coverage"] and len(base)==coverage["candidates"]
        assert (base[:,0]>=cutoff).sum()==coverage["current_high_total"]
        assert (fair&(base[:,0]>=cutoff)).sum()==coverage["current_high_at_triple_supported"]
        checked={}
        with np.load(data/HERE.name/(scope+".npz")) as local:
            for arm in ("ordinary",*SHIFTS):
                target=local[arm]
                if arm=="ordinary":
                    check=base
                else:
                    detail=coverage["by_displacement"][arm]
                    assert admitted[arm].sum()==detail["coverage_centered"]
                    check=direct_scores(base,fair,sep_grid,sep_inv,SHIFTS[arm],old_angles,high[:,0],cutoff)
                    by_pos={tuple(x[1:]):x[0] for x in check}
                    changed=sum(by_pos[tuple(x[1:])]!=x[0] for x in base)
                    assert changed==detail["changed_candidates"]
                np.testing.assert_array_equal(check,target)
                roles=classify(check,sep_grid,sep_inv,refs)
                checked[arm]=metrics(check,roles,archive["methods"][arm],area,n,locks)
        verified[scope]={"candidate_rows_per_arm":len(base),"common_history_supported_candidates":int(fair.sum()),
                         "recomputed_measured_sea_cells":int(counts[0]),"arms":checked}
    return {"july_threshold_hash_matches":True,"score_geometry":"true spherical chord via half-angle differences",
            "position_and_score_arrays_bitwise_equal":True,"independent_role_assignment":True,"scopes":verified}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    out=verify(parser.parse_args().data)
    (HERE/"verification.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")

