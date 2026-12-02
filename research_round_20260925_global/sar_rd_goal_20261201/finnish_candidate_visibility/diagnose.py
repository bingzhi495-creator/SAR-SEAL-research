"""Associate the already sealed diagnostic rankings and export anonymous summaries."""
from collections import defaultdict
import sys

import numpy as np
from shapely import from_wkb

from replay import ARMS, OLD, FULL, CACHE, HERE, DATA, WORK, PROJECT, read, write, sha, tiles


def close_indices(rows, reference, tol):
    near = np.zeros(len(rows), dtype=bool)
    for sites in reference.values():
        for group, xy in sites.items():
            ix = np.flatnonzero(rows[:,1] == group)
            near[ix] |= np.linalg.norm(rows[ix,5:7]-xy, axis=1) <= tol
    return np.flatnonzero(near)


def trace(archive, reference, tol):
    details, first, sets = {}, {}, {}
    for arm in ARMS:
        res = {}
        for label in ("before","after"):
            array = archive[f"{arm}__{label}"]
            hits = close_indices(array, reference, tol)
            res[label] = dict(count=len(hits), first_rank=int(hits[0]+1) if len(hits) else None,
                              score=float(array[hits[0],0]) if len(hits) else None)
            if label=="after":
                first[arm] = array[hits[0]] if len(hits) else None
                sets[arm] = {tuple(array[i,1:5]) for i in hits}
        details[arm] = res
    same = len(sets[OLD[0]] & sets[OLD[1]])
    return details, first, same


def selected_details(first,archive,groups):
    rows = {}
    for arm in OLD:
        site = first[arm]
        if site is None:
            continue
        group, part, r, c = site[1:5].astype(int)
        path = list(tiles(group))[part][1]
        with np.load(path) as z, np.load(WORK/f"map_{group}_{part}.npz") as fields:
            db = 10*np.log10(z["power"][r-1:r+2,c-1:c+2].astype(float))
            center = db[1,1]
            local_median = np.median(db)
            window = np.s_[r-6:r+7,c-6:c+7]
            outer = z["power"][window].astype(float)
            ok = z["mask"][window].copy()
            ok[4:9,4:9] = False
            ring = 10*np.log10(outer[ok])
            mean, std = ring.mean(), ring.std()
            assert abs((center-mean)/std-fields[OLD[0]][r,c]) < 1e-4
            out = dict(center_minus_ring_db=float(center-mean), center_minus_median_db=float(center-local_median),
                       median_minus_ring_db=float(local_median-mean), ring_sd_db=float(std), valid_ring_cells=len(ring),
                       clipped_local_entries=int((np.abs(db-local_median)>12).sum()),
                       clipped_ring_entries=int((np.abs(db-mean)>12).sum()), methods={})
            for method in ARMS:
                score = float(fields[method][r,c])
                records = {}
                for stage in ("before","after"):
                    arr = archive[f"{method}__{stage}"]
                    same = np.flatnonzero(np.all(arr[:,1:5]==site[1:5],axis=1))
                    assert len(same)<=1
                    records[stage+"_rank"] = int(same[0]+1) if len(same) else None
                records["score"] = score
                out["methods"][method] = records
        rows[arm]=out
    # Pool all core-cell scores separately from the local or post-NMS ranks.
    for sub in rows.values():
        for method, rec in sub["methods"].items():
            rec["all_core_rank_min"] = 1
            rec["all_core_ties"] = 0
    for g in groups:
        for pi, _, _ in tiles(g):
            with np.load(WORK/f"map_{g}_{pi}.npz") as field:
                for method in ARMS:
                    vals = field[method]
                    for sub in rows.values():
                        rec = sub["methods"][method]
                        rec["all_core_rank_min"]+=int(np.count_nonzero(vals>rec["score"]))
                        rec["all_core_ties"]+=int(np.count_nonzero(vals==rec["score"]))
    return rows


def main():
    sys.path.insert(0, str(FULL))
    sys.path.insert(0, str(PROJECT/"denmark_rd_blind_search"))
    from match_water import build_reference, trim, candidates_near
    from associate import associate
    diag = read(HERE/"blind_diagnostic.json")
    original = read(FULL/"blind.json")
    old_results = read(FULL/"results.json")
    domains = {}
    for g, row in original["by_group"].items():
        path = CACHE/f"domain_{g}.wkb"
        assert sha(path)==row["domain_sha256"]
        domains[int(g)] = from_wkb(path.read_bytes())
    for scope,row in diag["scopes"].items():
        assert sha(WORK/f"peaks_{scope}.npz")==row["local_commitment"]
        assert sha(CACHE/f"blind_{scope}.npz")==original["cohorts"][scope]["blind_sha256"]
    allrefs, _, facilities = build_reference(DATA, domains)
    out = {}
    checked = 0
    for scope, record in diag["scopes"].items():
        groups = set(original["cohorts"][scope]["groups"])
        ref = trim(allrefs["receiver",30],groups)
        fac = trim(facilities,groups)
        table = {}
        with np.load(WORK/f"peaks_{scope}.npz") as stored:
            archive = {k:stored[k] for k in stored.files}
        old = old_results["cohorts"][scope]["results"]["receiver_30"]
        for arm in ARMS:
            after = archive[f"{arm}__after"]
            budgets = {str(i):after[:i] for i in record["budgets"]}
            if arm in OLD:
                rules = original["cohorts"][scope]["reports"][arm]["thresholds"]
                budgets.update({nm:after[after[:,0]>=x] for nm,x in rules.items() if x is not None})
            arm_rows={}
            for cap,chosen in budgets.items():
                pts = chosen[:,[1,5,6]]
                metrics={}
                for radius in (120,200,240):
                    n = len(associate(pts,ref,radius)[0])
                    nf = len(associate(pts,fac,radius)[0])
                    neither = ~(candidates_near(pts,ref,radius)|candidates_near(pts,fac,radius))
                    metrics[str(radius)] = dict(known_civilian_matches=n, dated_facility_matches=nf,
                                                 near_neither=int(neither.sum()))
                    if arm in OLD:
                        name = {str(original["cohorts"][scope]["caps"][0]):"low",
                                str(original["cohorts"][scope]["caps"][1]):"medium"}.get(cap,cap)
                        if name.isdecimal() and arm==OLD[1]:
                            name="source"
                        if arm+"__"+name in old:
                            comparable = old[arm+"__"+name]
                            base = next(k for k in comparable["radii"] if k["radius_m"]==radius)
                            assert len(pts)==comparable["total_alarms"]
                            assert (n,nf,int(neither.sum())) == (base["broadcast_matches"],base["facility_matches"],base["near_neither_known_category"])
                            checked+=1
                arm_rows[cap] = dict(n=len(chosen), cutoff=float(chosen[-1,0]) if len(chosen) else None,
                                     radii=metrics)
            table[arm] = arm_rows
        item = dict(eligible_known_vessels=len(ref), eligible_facilities=len(fac), measures=table)
        if ref:
            assert len(ref)==1
            details,clock = {},{}
            for radius in (120,200,240):
                t,first,common=trace(archive,ref,radius)
                details[str(radius)]=dict(methods=t,common_retained_grid_points_both_originals=common)
                if radius==240:
                    item["cross_scored_first_retained"]=selected_details(first,archive,groups)
                    a,b = first[OLD[0]],first[OLD[1]]
                    item["same_first_grid_point"]=bool(np.array_equal(a[1:5],b[1:5])) if a is not None and b is not None else None
            for (source,seconds), bucket in allrefs.items():
                adm = trim(bucket,groups)
                t,_,_= trace(archive,adm,240)
                clock[source+"_"+str(seconds)] = dict(n=len(adm),ranks={k:t[k]["after"]["first_rank"] for k in OLD})
            item["local_trace"],item["clock_sensitivity_240m"]=details,clock
        out[scope]=item
    write(HERE/"results.json",dict(original_budget_radius_checks=checked,score_scope="historical single pass",
            unassociated_identity="unknown",whole_water_precision=None,scopes=out))


if __name__ == "__main__":
    main()

