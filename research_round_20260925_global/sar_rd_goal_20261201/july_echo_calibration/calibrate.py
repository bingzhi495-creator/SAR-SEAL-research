"""Rebuild dual-pol July calibration from the historical RD-only raster."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
DAYS = ("20200719", "20200724")
REGIMES = ("archived_pair_mask", "rd_only_mask")
AREA_CELL = 0.0004


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def bootstrap(project):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/"denmark_sar_teacher/private/geodeps"),
                    str(HERE.parent/"dense_polar_channels"),
                    str(HERE.parent/"west_selective_focus_route")]
    import train_scan as source

    source.scan.geolibs()
    return source


def weights(source, data):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    for seed in source.SEEDS:
        model = source.CenterModel()
        old = model.net[0]
        model.net[0] = nn.Conv2d(2, old.out_channels, old.kernel_size,
                                padding=old.padding, dilation=old.dilation)
        state = torch.load(data/"dense_polar_channels"/f"aligned_{seed}.pt",
                           map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        models.append(model.to(device).eval())
    return models, device


def tiles(day, sea, base, shapes, source):
    _, _, _, box, _, _, prep = source.scan.geolibs()
    chunk, halo = source.scan.CHUNK, source.scan.HALO
    west, south, east, north = sea.bounds
    left, top = (~base)*(west,north)
    right, bottom = (~base)*(east,south)
    h,w = (length//2 for length in shapes)
    interior = prep(sea)
    for row in range(max(0,int(top)//chunk)*chunk, min(h,int(np.ceil(bottom))), chunk):
        for col in range(max(0,int(left)//chunk)*chunk, min(w,int(np.ceil(right))), chunk):
            if source.split(day,row,col) != "cal":
                continue
            rend,cend = min(row+chunk,h),min(col+chunk,w)
            if not interior.intersects(box(*(base*(col,rend)),*(base*(cend,row)))):
                continue
            r0,c0 = max(0,row-halo),max(0,col-halo)
            r1,c1 = min(h,rend+halo),min(w,cend+halo)
            yield row,col,rend,cend,r0,c0,r1,c1


def pack_peaks(source, rows):
    bank = [("sea",float(s),0,0,int(r),int(c),c*20.,r*20.) for s,r,c in rows]
    return np.array([(p[1],p[4],p[5]) for p in source.suppress(bank)]).reshape(-1,3)


def ground_refs(events, forward, base, support, chunk):
    refs, centers = [], []
    for role,p in events:
        a,b,c = p
        lon,lat = np.rad2deg([np.arctan2(b,a),np.arctan2(c,np.hypot(a,b))])
        col,row = np.floor((~base)*forward.transform(lon,lat)).astype(int)
        start = (row//chunk*chunk,col//chunk*chunk)
        here = support.get(start)
        if here is not None and here[row-start[0],col-start[1]]:
            refs.append((role,p))
            centers.append((role,int(row),int(col)))
    return refs,centers


def route_coverage(calls, support, centers, cut):
    from route import area_prefix, group_ends

    width = 512
    first = {key:np.zeros(v.shape,np.int32) for key,v in support.items()}
    unique = np.zeros(len(calls)+1,np.int64)
    for rank, (_, r, c) in enumerate(calls,1):
        r,c = int(r),int(c)
        for sr in range((r-10)//width*width,(r+10)//width*width+1,width):
            for sc in range((c-10)//width*width,(c+10)//width*width+1,width):
                key = (sr,sc)
                if key not in first:
                    continue
                h,w = first[key].shape
                index = np.s_[max(0,r-10-sr):min(h,r+11-sr),max(0,c-10-sc):min(w,c+11-sc)]
                part = first[key][index]
                new = (part==0) & support[key][index]
                part[new] = rank
                unique[rank] += np.count_nonzero(new)
    np.cumsum(unique,out=unique)
    total = sum(int(v.sum()) for v in support.values())
    ends = group_ends(calls[:,0])
    prefix = {"area_2_5_percent":area_prefix(unique,ends,total//40),
              "prior_rd_recall_lock":int(np.searchsorted(-calls[:,0],-cut,side="right"))}
    covered = []
    for role,row,col in centers:
        if role=="ship":
            sr,sc = row//width*width,col//width*width
            covered.append(first[sr,sc][row-sr,col-sc])
    covered = np.asarray(covered)
    result = {key:prefix_row(unique,covered,n) for key,n in prefix.items()}
    return result,(calls,unique,covered,support,centers)


def prefix_row(unique,covered,n):
    return dict(windows=n, unique_sea_cells=int(unique[n]), sea_area_km2=unique[n]*AREA_CELL,
                reference_centers=int(np.count_nonzero((covered>0)&(covered<=n))))


def calibrate_joint_route(routes, model, n):
    target = (4*n+4)//5
    available = []
    for day in DAYS:
        calls,_,ranks,_,_ = routes[day][model]
        available.extend(calls[ranks[ranks>0]-1,0])
    if len(available)<target:
        return None
    cut = float(sorted(available,reverse=True)[target-1])
    days = {}
    strictly_above = current = area_cells = windows = 0
    for day in DAYS:
        calls,unique,ranks,support,centers = routes[day][model]
        prefix = int(np.searchsorted(-calls[:,0],-cut,side="right"))
        tighter = int(np.searchsorted(-calls[:,0],-cut,side="left"))
        row = prefix_row(unique,ranks,prefix)
        verify_route(calls,support,centers,{"common":row})
        days[day] = row
        strictly_above += prefix_row(unique,ranks,tighter)["reference_centers"]
        current += row["reference_centers"]
        area_cells += row["unique_sea_cells"]
        windows += row["windows"]
    assert strictly_above<target<=current
    return dict(threshold=cut, goal_reference_centers=target,
                reference_centers_strictly_above_threshold=strictly_above,
                retained_reference_centers=current, route_windows=windows,
                unique_sea_cells=area_cells, area_km2=area_cells*AREA_CELL, dates=days,
                uses_late_days=False)


def verify_route(calls, support, centers, out):
    # Independent explicit union of land-grid positions, restricted to valid cells.
    size = 512
    gy,gx = np.mgrid[-10:11,-10:11]
    deltas = np.column_stack((gy.ravel(),gx.ravel()))
    width = max(key[1]+mask.shape[1] for key,mask in support.items())+32
    ships = [r*width+c for role,r,c in centers if role=="ship"]
    for row in out.values():
        selected = calls[:row["windows"],1:].astype(int)
        unique = np.unique((selected[:,None,:]+deltas[None,:,:]).reshape(-1,2),axis=0)
        by_tile = unique//size*size
        wet = np.zeros(len(unique),bool)
        for index in np.unique(by_tile,axis=0):
            key = tuple(index)
            if key in support:
                ix = np.flatnonzero(np.all(by_tile==index,axis=1))
                rr,cc = (unique[ix]-index).T
                mask = support[key]
                inside = (rr<mask.shape[0])&(cc<mask.shape[1])
                ix,rr,cc = ix[inside],rr[inside],cc[inside]
                wet[ix] = mask[rr,cc]
        encoded = set(unique[wet,0]*width+unique[wet,1])
        assert len(encoded)==row["unique_sea_cells"]
        assert sum(x in encoded for x in ships)==row["reference_centers"]


def day_result(day, data, source, networks, device, prior):
    from assess import mark
    from grids import bands, normalize
    from score_ground import reference_by_product

    Affine,_,geometry_mask,box,_,_,prep = source.scan.geolibs()
    stage,cover,_,water,props,grid,sea,forward,inverse = source.scan.geometry(day)
    base = grid*Affine.scale(2)
    names = ["support.npy","raw/VH_dB.npy","raw/VV_dB.npy"]
    support,vh,vv = [np.load(stage/name,mmap_mode="r",allow_pickle=False) for name in names]
    assert vh.shape==vv.shape==support.shape
    previous = data/"dense_polar_channels"/day
    old_names = set(load(previous/"grid.json")["files"])
    maps = {k:{} for k in REGIMES}
    curve, seen, totals = [],set(),Counter()
    for row,col,rend,cend,r0,c0,r1,c1 in tiles(day,sea,base,support.shape,source):
        dst = np.s_[row-r0:rend-r0,col-c0:cend-c0]
        shp = (rend-row,cend-col)
        rr,cc = np.ogrid[row:rend,col:cend]
        guard = source.adapt.inside(rr,cc)
        name = f"{row}_{col}.npz"
        if name in old_names:
            with np.load(previous/name,allow_pickle=False) as z:
                assert np.array_equal(z["offset"],[r0,c0])
                assert np.array_equal(z["domain"].shape,[r1-r0,c1-c0])
                assert np.array_equal(z["core"],[row-r0,col-c0,*shp])
                old = z["domain"][dst]&guard
                seen.add(name)
        else:
            old = np.zeros(shp,bool)
        cut = np.s_[r0*2:r1*2,c0*2:c1*2]
        a,b = vh[cut],vv[cut]
        raw = (support[cut]!=0)&(a!=-32768)&(b!=-32768)&np.isfinite(a)&np.isfinite(b)
        if raw.any():
            bounds = box(*(base*(c0,r1)),*(base*(c1,r0)))
            polygon = sea.intersection(bounds)
            if polygon.area > 0:
                raw &= geometry_mask([polygon],raw.shape,grid*Affine.translation(c0*2,r0*2),invert=True)
            else:
                raw[:]=False
        common = raw.reshape(r1-r0,2,c1-c0,2).all((1,3))
        h, domain = normalize(bands(a,raw),common)
        v, same = normalize(bands(b,raw),common)
        assert np.array_equal(domain,same)
        wet = domain[dst]&guard
        assert not np.any(old&~wet)
        if old.any():
            maps["archived_pair_mask"][row,col] = old
        if not wet.any():
            continue
        maps["rd_only_mask"][row,col] = wet
        totals["same_calibration_tile_masks"] += int(np.array_equal(wet,old))
        totals["rd_only_calibration_tiles"] += 1
        totals["extra_sea_cells"] += np.count_nonzero(wet&~old)
        with torch.inference_mode():
            x = torch.from_numpy(np.stack((h,v))[None]).to(device)
            field = torch.stack([m(x) for m in networks]).mean(0)[0,0].cpu().numpy()
        points = source.peak_indices(field,domain)
        y,x = points
        core_rows,core_cols = y-(row-r0),x-(col-c0)
        valid = (core_rows>=0)&(core_rows<shp[0])&(core_cols>=0)&(core_cols<shp[1])
        valid &= source.adapt.inside(y+r0,x+c0)
        curve.extend(zip(field[y[valid],x[valid]],y[valid]+r0,x[valid]+c0))

    expected = {name for name in old_names if source.split(day,*map(int,name[:-4].split("_")))=="cal"}
    assert seen==expected
    current = pack_peaks(source,curve)
    with np.load(data/"dense_polar_channels"/f"{day}_calls.npz",allow_pickle=False) as f:
        old = f["aligned"]
    events = reference_by_product(cover/"source.csv",{props["product"]:prep(water)})[props["product"]]
    old_refs,old_centers = ground_refs(events,forward,base,maps["archived_pair_mask"],source.scan.CHUNK)
    new_refs,new_centers = ground_refs(events,forward,base,maps["rd_only_mask"],source.scan.CHUNK)
    assert set(old_centers)<=set(new_centers)
    result = {"area":dict(totals),"regimes":{}}
    before,after = ({(int(r),int(c)):s for s,r,c in calls} for calls in (old,current))
    common_peaks = before.keys()&after.keys()
    deltas = [abs(before[k]-after[k]) for k in common_peaks]
    result["shared_candidate_locations"] = len(common_peaks)
    result["exact_logits_at_shared_locations"] = int(sum(x==0 for x in deltas))
    result["maximum_abs_logit_change_at_shared_locations"] = max(deltas,default=0)
    rows, details = {}, {}
    for key,calls,refs,centers in zip(REGIMES,(old,current),(old_refs,new_refs),(old_centers,new_centers)):
        cells = sum(int(v.sum()) for v in maps[key].values())
        counts = dict(Counter(role for role,_ in refs))
        if key=="archived_pair_mask":
            admission = load(HERE.parent/"dense_polar_channels"/"admission.json")[day]
            assert cells==admission["cal_cells"] and counts==admission["roles"]["cal"]
        rows[key] = mark(calls,refs,base,inverse)
        routes, details[key] = route_coverage(calls,maps[key],centers,prior["cal_recall80"])
        verify_route(calls,maps[key],centers,routes)
        result["regimes"][key] = dict(sea_cells=cells,ref_counts=counts,candidates=len(calls),
            routing_21x21=routes, independent_coverage_replays=len(routes))
    return result,rows,details


def run(data, project):
    from_path = bootstrap(project)
    from assess import perf

    models, device = weights(from_path,data)
    old_locks = load(HERE.parent/"dense_polar_channels"/"thresholds.json")["locks"]["aligned"]
    summary = {"dates":{},"pooled":{},"uses_july_only":True,"training_updates":0,
               "rd_only_input_arrays":["rd_support","vh_unmapped_amplitude_db","vv_unmapped_amplitude_db"]}
    scores, routes = {}, {}
    for day in DAYS:
        values, rows, routes[day] = day_result(day,data,from_path,models,device,old_locks)
        summary["dates"][day] = values
        scores[day] = rows
        print(day,{k:(v["sea_cells"],v["candidates"],v["ref_counts"])
            for k,v in values["regimes"].items()},flush=True)
    for key in REGIMES:
        n = sum(v["regimes"][key]["ref_counts"]["ship"] for v in summary["dates"].values())
        cells = sum(v["regimes"][key]["sea_cells"] for v in summary["dates"].values())
        rows = sorted([entry for day in DAYS for entry in scores[day][key]],key=lambda v:-v[0])
        locks,metrics,rank = perf(rows,n,cells*AREA_CELL)
        if key=="archived_pair_mask":
            assert locks==old_locks
        summary["pooled"][key] = dict(ships=n,sea_cells=cells,sea_area_km2=cells*AREA_CELL,
            preexisting_locks=old_locks,new_locks=locks,
            prior_locks_replay={k:metrics(v) for k,v in old_locks.items()},
            july_locked_center_route_80=calibrate_joint_route(routes,key,n),
            recalibrated={k:metrics(v) for k,v in locks.items()},ranking=rank)
    summary["center_route_cut"] = summary["pooled"]["rd_only_mask"]["july_locked_center_route_80"]["threshold"]
    (HERE/"results.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    args = p.parse_args()
    run(args.data,args.project)
