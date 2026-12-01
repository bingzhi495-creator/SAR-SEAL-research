"""Evaluate three previously fitted civilian RD models on two fixed geographic subdomains."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
CONTROL=Path(os.environ.get("SAR_RD_DUAL_SOURCE_ROOT",HERE.parent/"dual_source_control")).resolve()
sys.path.insert(0,str(CONTROL))
import run as control
from run import BASE,STUDY,LATER,SEEDS,adapt,init_model,peak_indices,suppress,get,put

ARMS=("position","random","vh_copy")
GEOGRAPHY=STUDY/"multidate_dense_control"


def threshold_table():
    source=get(CONTROL/"thresholds.json")["locks"]
    power=get(BASE/"thresholds.json")["locks"]
    assert source["position"]==power["aligned"]
    return {"position":source["position"],"random":source["random"],"vh_copy":power["vh_copy"]}


def suppress_checked(tab):
    inp=[("sea",float(s),0,0,int(r),int(c),c*20.,r*20.) for s,r,c in tab]
    result=np.array([(p[1],p[4],p[5]) for p in suppress(inp)]).reshape(-1,3)
    # Independent integer-grid radius graph: only retained centers can suppress.
    ix=np.lexsort((tab[:,2],tab[:,1],-tab[:,0]))
    ordered=tab[ix]
    tree=cKDTree(ordered[:,1:])
    active=np.ones(len(ix),bool)
    accepted=[]
    for j,p in enumerate(ordered):
        if active[j]:
            accepted.append(j)
            active[tree.query_ball_point(p[1:],12.)]=False
    assert np.array_equal(ordered[accepted],result)
    return result


def inside_saved(rows,subset):
    selected=np.zeros(len(rows),bool)
    r=rows[:,1].astype(int);c=rows[:,2].astype(int)
    keys=np.stack((r//512*512,c//512*512),axis=1)
    for r0,c0 in np.unique(keys,axis=0):
        name=f"{r0}_{c0}"
        if name in subset:
            take=(keys[:,0]==r0)&(keys[:,1]==c0)
            selected[take]=subset[name][r[take]-r0,c[take]-c0]
    return rows[selected]


def scan(data,day):
    torch=adapt.gpu_setup()
    geo=data/"multidate_dense_control"
    tiles=data/"dense_polar_channels"/day
    oldtiles=data/"dense_later_replay"/day
    dst=data/HERE.name
    dst.mkdir(exist_ok=True,parents=True)
    nets=defaultdict(list)
    for arm in ARMS:
        owner="dense_polar_channels" if arm=="vh_copy" else "dual_source_control"
        for seed in SEEDS:
            _,model=init_model(data,"random",seed,torch)
            model.load_state_dict(torch.load(data/owner/f"{arm}_{seed}.pt",map_location="cpu"))
            nets[arm].append(model.cuda().eval())
    peaks=defaultdict(list)
    cells=0; full_cells=0; blocks=0; covered=0
    files=get(tiles/"grid.json")["files"]
    with np.load(geo/f"{day}_domain.npz",allow_pickle=False) as subset:
        assert set(p[:-4] for p in files)==set(subset.files)
        for name in files:
            with np.load(tiles/name,allow_pickle=False) as z,np.load(oldtiles/name,allow_pickle=False) as old,torch.inference_mode():
                r0,c0=z["offset"]; sr,sc,h,w=z["core"]
                assert np.array_equal(z["core"],old["core"]) and np.array_equal(z["offset"],old["offset"])
                domain=z["domain"]; core=domain[sr:sr+h,sc:sc+w]
                m=subset[name[:-4]]
                assert m.shape==core.shape and np.array_equal(core,old["domain"][sr:sr+h,sc:sc+w]) and not np.any(m&~core)
                assert name==f"{r0+sr}_{c0+sc}.npz"
                full_cells+=int(core.sum()); cells+=int(m.sum()); blocks+=1
                if not m.any():
                    continue
                covered+=1
                mask=np.zeros_like(domain)
                mask[sr:sr+h,sc:sc+w]=m
                vh=torch.from_numpy(z["vh"][None,None]).cuda()
                vv=torch.from_numpy(z["vv"][None,None]).cuda()
                for arm,models in nets.items():
                    x=torch.cat((vh,vh if arm=="vh_copy" else vv),dim=1)
                    f=torch.stack([net(x) for net in models]).mean(0)[0,0].cpu().numpy()
                    rr,cc=peak_indices(f,domain)
                    inside=mask[rr,cc]
                    rr,cc=rr[inside],cc[inside]
                    peaks[arm].append(np.column_stack((f[rr,cc],r0+rr,c0+cc)))
        expected=get(GEOGRAPHY/"geography.json")["later_subdomains"][day]
        assert cells==expected["cells"] and full_cells==expected["full_cells"]
        result={}; details={}
        for arm,rows in peaks.items():
            tab=np.concatenate(rows)
            selected=suppress_checked(tab)
            assert np.array_equal(inside_saved(selected,subset),selected)
            oldkey="aligned" if arm=="position" else arm
            folder="dual_source_control" if arm=="random" else "dense_polar_channels"
            with np.load(data/folder/f"{day}_calls.npz",allow_pickle=False) as a:
                old=inside_saved(a[oldkey],subset)
            actual={tuple(row) for row in selected}
            legacy={tuple(row) for row in old}
            assert len(actual)==len(selected) and len(legacy)==len(old)
            result[arm]=selected
            details[arm]=dict(local_peaks_before_suppression=len(tab),after_domain_first_suppression=len(actual),
                if_full_domain_suppressed_then_clipped=len(legacy),new_only_candidates=len(actual-legacy),
                full_clipped_only_candidates=len(legacy-actual),independent_radius_graph_exact=True)
    np.savez_compressed(dst/f"{day}_calls.npz",**result)
    put(HERE/f"scan_{day}.json",dict(cells=cells,area_km2=cells*.0004,full_common_cells=full_cells,
        complete_common_grid_blocks_checked=blocks,blocks_with_subdomain=covered,model_counts=details))
    print(day,cells,details,flush=True)


def rank_check(marks,n,item):
    counts=Counter()
    ap=0; prev=0; at=None; zero=0
    for j,(s,role) in enumerate(marks):
        counts[role]+=1
        if j+1<len(marks) and marks[j+1][0]==s:
            continue
        hits=counts["tp"]
        extra=sum(counts[r] for r in ("explicit_nonship","duplicate","unmatched"))
        ap+=(hits-prev)/n*hits/max(1,hits+extra);prev=hits
        if not extra:
            zero=max(hits,zero)
        if at is None and hits*5>=4*n:
            at=hits,extra
    ranked=item["ranking"];point=ranked["first_group_at_recall80"]
    assert np.isclose(ap,ranked["ap_step_noninterpolated"],rtol=0,atol=1e-12)
    assert zero==ranked["max_tp_at_area_budget"] and at==(None if point is None else (point["tp"],point["fp"]))


def evaluate(data):
    control.prior.scan.geolibs()
    from assess import reference_sets,mark,summaries
    locks=threshold_table()
    if (HERE/"july_thresholds.json").exists():
        assert get(HERE/"july_thresholds.json")==locks
    else:
        put(HERE/"july_thresholds.json",locks)
    pooled=defaultdict(lambda:defaultdict(list))
    totals=defaultdict(lambda:[0,0.])
    perdate={}; checks=0; summed=0
    world_cells=[]; areas=[]
    for day in LATER:
        refs,aff,inv=reference_sets(day,data)
        expected=get(GEOGRAPHY/f"scores_equal_{day}.json")["scopes"]
        import shapely
        domains=data/"multidate_dense_control"
        areas.append(shapely.from_wkb((domains/f"{day}_subdomain.wkb").read_bytes()))
        assert (aff.a,aff.b,aff.d,aff.e)==(20,0,0,-20) and aff.c%20==0 and aff.f%20==0
        parts=[]
        with np.load(domains/f"{day}_domain.npz",allow_pickle=False) as masks:
            for k in masks.files:
                r0,c0=map(int,k.split("_"))
                r,c=np.nonzero(masks[k])
                x=int(aff.c/20)+c0+c.astype(np.int64)
                y=int(aff.f/20)-r0-r.astype(np.int64)
                parts.append((y<<32)|(x&0xffffffff))
        keys=np.concatenate(parts)
        assert len(keys)==len(np.unique(keys))==get(HERE/f"scan_{day}.json")["cells"]
        world_cells.append(keys)
        stats={}; models=defaultdict(dict)
        with np.load(data/HERE.name/f"{day}_calls.npz",allow_pickle=False) as z:
            for scope in ("external_supported","external_nominal"):
                events,area=refs[scope]; counts=Counter(k for k,_ in events)
                assert dict(counts)==expected[scope]["roles"] and area==expected[scope]["area_km2"] and area<1000
                stats[scope]=dict(roles=counts,area_km2=area,integer_budget=0)
                n=counts["ship"];totals[scope][0]+=n;totals[scope][1]+=area
                for arm in ARMS:
                    marks=mark(z[arm],events,aff,inv)
                    item=summaries(marks,n,area,locks[arm])
                    rank_check(marks,n,item);checks+=1
                    models[arm][scope]=item;pooled[scope][arm].extend(marks)
        perdate[day]=dict(models=models,scopes=stats)
        put(HERE/f"scores_{day}.json",perdate[day])
    result={}
    for scope,arms in pooled.items():
        n,area=totals[scope]
        assert area<1000
        result[scope]=dict(ships=n,area_km2=area,integer_budget=0,models={})
        for arm,marks in arms.items():
            marks.sort(key=lambda p:-p[0])
            item=summaries(marks,n,area,locks[arm])
            rank_check(marks,n,item);checks+=1
            for key,point in item["locked"].items():
                chunks=[perdate[d]["models"][arm][scope]["locked"][key] for d in LATER]
                if point is None:
                    assert all(p is None for p in chunks)
                else:
                    together=Counter()
                    for p in chunks:together.update(p["breakdown"])
                    assert together==point["breakdown"]
                    summed+=1
            result[scope]["models"][arm]=item
    assert result["external_supported"]["ships"]==32 and np.isclose(result["external_supported"]["area_km2"],410.9172)
    put(HERE/"pooled.json",result)
    shared=len(np.intersect1d(*world_cells,assume_unique=True))
    overlap=dict(shared_measured_cells=shared,shared_measured_area_km2=shared*.0004,
        unique_measured_area_km2=(sum(map(len,world_cells))-shared)*.0004,
        nominal_polygon_intersection_km2=areas[0].intersection(areas[1]).area/1e6)
    put(HERE/"verification.json",dict(rankings_recomputed=checks,nonempty_fixed_points_summed=summed,
        accepted_candidates_all_independently_reproduced=True,late_date_spatial_overlap=overlap,
        thresholds=locks,formal_confirmation="unscored"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("scan","evaluate"));parser.add_argument("data",type=Path)
    parser.add_argument("--day",choices=LATER)
    args=parser.parse_args()
    if args.stage=="scan" and args.day:
        scan(args.data,args.day)
    elif args.stage=="evaluate":
        evaluate(args.data)
    else:
        parser.error("scan requires --day")
