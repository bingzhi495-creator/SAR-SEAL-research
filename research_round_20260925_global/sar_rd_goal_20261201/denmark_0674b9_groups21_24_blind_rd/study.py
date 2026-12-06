"""Blind fixed native RD replay over supplemental April IW2 groups."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PRIOR = BASE/"denmark_0674b9_groups21_24_new_looks"
STUDY27 = BASE/"denmark_0674b9_group27_blind_rd"/"study.py"
GATE = BASE/"baltic_44a7_group1_blind_water"/"study.py"
GROUPS = (21, 24)
STEP = 250
CAP = 32 << 20
RADII = (120, 200, 240)


def sha(data):
    return sha256(data).hexdigest()


def file_hash(path):
    return sha(path.read_bytes())


def read(path):
    return json.loads(path.read_bytes())


def write(name, value):
    path = HERE/name
    body = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
    if path.exists() and path.read_bytes() != body:
        raise ValueError(f"Independent run differed: {name}")
    if not path.exists():
        path.write_bytes(body)
    return sha(body)


def complete_guard_cells(geo, transfer, native, prod, grid, origin, nor, guard):
    measured = {}
    q = native["q"]
    for win in native["starts"]:
        ids = sorted(c for c,v in grid.items() if v[1] == win)
        if not ids:
            continue
        coordinates = np.asarray(ids)*STEP + STEP//2
        xy = coordinates[:,None,:] + np.array([[-125,-125],[-125,125],[125,-125],[125,125]])
        ground = geo.xyz(*transfer["TO_WGS"].transform(xy[:,:,0],xy[:,:,1]))
        t = native["t"][win:win+64]-q["rank"]*q["pri"]
        path, _ = geo.two_way(prod["orbit"],ground,t)
        index = (path-origin)*2.*geo.FS/geo.C
        lo = np.floor(index.min(axis=(1,2))).astype(int)-1
        hi = np.ceil(index.max(axis=(1,2))).astype(int)+1
        lag = t-t.mean()
        scale = 2.*prod["carrier"]/geo.C
        fd = -scale*(path@lag)/(lag@lag)
        lower = np.floor(((fd.min(1)-scale*nor["LOS_SPEED"])*q["pri"]+.5)*64).astype(int)-1
        upper = np.ceil(((fd.max(1)+scale*nor["LOS_SPEED"])*q["pri"]+.5)*64).astype(int)+1
        eligible = (lo>=guard) & (hi+guard<native["native_bins"]) & (upper-lower+1<64)
        measured.update((key,grid[key]) for key,keep in zip(ids,eligible,strict=True) if keep)
    return measured


def prepare(old, b27, n27, dan, chart, transfer, nor, gate):
    src, geo = dan["src"], dan["geo"]
    admission = read(old["ADMIT"]/"admission.json")
    original = read(PRIOR/"geometry_lock.json")
    with ThreadPoolExecutor(max_workers=3) as pool:
        production_future = pool.submit(dan["production"])
        footprints = {g: pool.submit(n27["footprint"], dan, admission["exact_cmr"][str(g)]) for g in GROUPS}
        native = {g: old["read_exact_header"](dan, admission, g) for g in GROUPS}
        production = production_future.result()
    sources = {}
    geometry = {}
    receipt = {}
    for g in GROUPS:
        n = native[g]
        footprint, utc, official = footprints[g].result()
        if abs(n["t"][0]-utc) > .002:
            raise ValueError("Public ASF and packet clocks do not describe the same group")
        ocean, chart_receipt = geo.load_ocean(chart, footprint.bounds)
        truth = original["groups"][str(g)]
        grid, windows, origin = old["group_windows"](
            geo, production, n, geo.grid(footprint, ocean, STEP), truth["central_cells"])
        axis = sha(json.dumps(sorted((x,y,s) for (x,y),(_,s) in grid.items())).encode())
        if (axis != truth["fixed_cell_window_sha256"]
                or {str(k):v for k,v in windows.items()} != truth["own_window_counts"]):
            raise ValueError("The full previously certified conditional geometry did not reproduce")
        guarded_nor = nor | {"RSH": np.array([-gate["GUARD"], gate["GUARD"]])}
        measured = complete_guard_cells(geo,transfer,n,production,grid,origin,nor,gate["GUARD"])
        plans = b27["qualify_plans"](dan, transfer, guarded_nor, n, production, measured, origin)
        if (not measured or sum(len(p["bounds"]) for p in plans.values()) != len(measured)
            or any(len(p["bounds"])!=len(p["cells"]) for p in plans.values())):
            raise ValueError("All admitted water must have the common detector-and-gate support")
        geometry[g] = set(grid)
        sizes, catalogue = b27["inventory"](src, n)
        objects = {point for plan in plans.values() for point in plan["pieces"]}
        cap = sum(sizes[point] for point in objects)
        if not 0 < cap <= CAP or len(objects) != sum(len(p["pieces"]) for p in plans.values()):
            raise ValueError("Public wave plan exceeds budget or shares object rows")
        metadata = n["bytes"]+[official]
        sources[g] = (n, measured, origin, plans, sizes, objects)
        receipt[g] = dict(geometry_cells=len(grid), geometry_sha256=axis, chart=chart_receipt,
            supported_cells=len(measured), planned_public_echo_bytes=cap, planned_raw_objects=len(objects),
            selected_windows=len(plans), per_window={s:dict(cells=len(w["cells"]),objects=len(w["pieces"]))
                                                   for s,w in plans.items()},
            measured_opportunity_plan_sha256=b27["fingerprint"]([(s,w["bounds"].tolist()) for s,w in plans.items()]),
            object_plan_sha256=b27["fingerprint"](sorted((y,x,sizes[y,x]) for y,x in objects)),
            metadata=metadata, catalogue=catalogue)
    expected = original["conditional_area_union_km2"]
    union = set.union(*(set(v[1]) for v in sources.values()))
    if len(set.union(*geometry.values()))*.0625 != expected:
        raise ValueError("Previously fixed geographic union differs")
    return production, sources, receipt, len(union)


def scan_group(g, b27, nor, gate, transfer, dan, src, production, source):
    native, _, origin, plans, sizes, objects = source
    passed = []
    common = nor | {"RSH": np.array([-gate["GUARD"], gate["GUARD"]])}
    original_scan = transfer["scan"]

    def matched_gate(group, cells, geo, prod, clk, rc, kernels):
        old, searched, report = original_scan(group, cells, geo, prod, clk, rc, kernels)
        aligned = rc*np.hanning(64).astype(np.float32)[:, None]
        power = np.abs(np.fft.fftshift(np.fft.fft(aligned, axis=0, norm="ortho"), axes=0))**2
        test = {}
        for _, _, _, f, r, _, _ in old:
            if (f, r) not in test:
                test[f,r] = gate["agrees_with_controls"](power, f, r)
            passed.append(test[f,r])
        return old, searched, report | {"pre_dedup_gate_candidates":sum(
            test[f,r] for _,_,_,f,r,_,_ in old)}
    before, reports, raw = b27["scan_way"](
        transfer | {"scan":matched_gate}, dan, common, src, native, production, origin, plans, sizes)
    if ({(y,x) for y,x,_,_ in raw} != objects or len(raw) != len(objects)
            or sum(a[2] for a in raw) != sum(sizes[k] for k in objects)):
        raise ValueError("Actual waveform reads do not match all fixed original objects")
    before = [(score,g,s,f,r,e,j) for score,_,s,f,r,e,j in before]
    after = [r for r,k in zip(before, passed, strict=True) if k]
    return {"original":before,"fixed_range_gate":after}, dict(raw_objects=len(raw),
             actual_compressed_echo_bytes=sum(x[2] for x in raw),
             waveform_order_sha256=b27["fingerprint"](raw),
             measured_cells=sum(row["number_full_native_range_cells"] for row in reports.values()),
             condition_km2=sum(row["number_full_native_range_cells"] for row in reports.values())*.0625,
             per_window=reports)


def ais_results(old, prior, transfer, archive, sources, epoch, alerts, per_group):
    ordinary = {g:(n, cells, r) for g,(n,cells,r,*_) in sources.items()}
    refs, proof = old["history"](prior, transfer, archive, ordinary, epoch)
    role = {}
    for g, records in refs.items():
        for key, s, mid, (a,b,lo,hi), speed in records:
            point = lo+(hi-lo)*((mid-a)/(b-a))
            xy = transfer["WGS_LOCAL"].transform(*point)
            role.setdefault(key,{})[g] = (s,xy,speed)
    for g in GROUPS:
        if len(refs[g]) != proof["per_group"][g]["strict_refs"]:
            raise ValueError("Strict reference count differs after private in-memory join")

    def tally(candidates, group):
        scope = {k:{g:t for g,t in views.items() if group is None or g==group}
                 for k,views in role.items()}
        scope = {k:views for k,views in scope.items() if views}
        n = len(scope)
        z = len(candidates)
        keys = tuple(scope)
        d = np.full((n,z),np.inf)
        dm = np.full_like(d,np.inf)
        for i,key in enumerate(keys):
            for j,(_,g,s,_,_,x,y) in enumerate(candidates):
                known = scope[key].get(g)
                if known is not None and known[0]==s:
                    _, (e,north), speed = known
                    value = np.hypot(e-x,north-y)
                    d[i,j] = value
                    if speed>=old["SPEED"]:
                        dm[i,j] = value

        def match(d,radius):
            feasible = d<=radius
            i,j = linear_sum_assignment(np.where(feasible,d,1e8))
            return int(feasible[i,j].sum())
        moving = sum(any(v[2]>=old["SPEED"] for v in row.values()) for row in scope.values())
        n_seen = {r:match(d,r) for r in RADII}
        return dict(eligible_keys=n,eligible_moving=moving,alerts=z, matched_all=n_seen,
                    matched_moving={r:match(dm,r) for r in RADII},
                    unresolved_alerts={r:z-v for r,v in n_seen.items()})
    return proof | {"union":{name:tally(candidates,None) for name,candidates in alerts.items()},
                  "by_group":{g:{name:tally(candidates,g) for name,candidates in arms.items()}
                              for g,arms in per_group.items()},
                  "full_vessel_truth":False, "official_engineering_scored":False,
                  "individual_ais_or_alert_locations_saved":False}


def execute(archive, chart):
    old = runpy.run_path(str(PRIOR/"study.py"))
    b27 = runpy.run_path(str(STUDY27))
    n27 = runpy.run_path(str(b27["GEOMETRY"]/"study.py"))
    prior = runpy.run_path(str(n27["ORIG"]/"study.py"))
    gate = runpy.run_path(str(GATE))
    transfer = runpy.run_path(str(b27["TRANSFER"]))
    nor = runpy.run_path(str(b27["BLIND"]))
    dan = runpy.run_path(str(prior["MEASURE"]/"measure_iw2.py"))
    src = dan["src"]
    source_paths = [PRIOR/"study.py", PRIOR/"geometry_lock.json", STUDY27, GATE, b27["TRANSFER"], b27["BLIND"]]
    original_read = src.read
    with patch.object(src,"read",lambda *args,**kwargs: nor["retry"](original_read,*args,**kwargs)):
        prod,sources,plans,union = prepare(old,b27,n27,dan,chart,transfer,nor,gate)
        lock_sha = write("prelock.json",dict(
            protocol=file_hash(HERE/"PROTOCOL_ZH.md"), study=file_hash(Path(__file__)),
            referents={str(p.relative_to(BASE)):file_hash(p) for p in source_paths},
            groups=plans, production=prod["receipts"], union_cells=union,union_km2=union*.0625,
            prior_conditional_geometry_km2=102.8125,
            raw_byte_cap_per_group=CAP, echo_or_ais_used_before_plan=False,
            same_date_other_groups_previously_researched=True))
        print("Fixed native wave plan", [(g,v["supported_cells"],v["planned_raw_objects"],
              v["planned_public_echo_bytes"]) for g,v in plans.items()],flush=True)
        raw = {}
        aggregate = {}
        for g in GROUPS:
            raw[g], aggregate[g] = scan_group(g,b27,nor,gate,transfer,dan,src,prod,sources[g])
    dedup = nor["dedup"]
    per_group = {g:{} for g in GROUPS}
    for g,arms in raw.items():
        for name,v in arms.items():
            per_group[g][name], stats = dedup(v)
            aggregate[g].setdefault("arms",{})[name] = stats
    alerts,final = {},{}
    for name in raw[GROUPS[0]]:
        alerts[name], final[name] = dedup([r for g in GROUPS for r in raw[g][name]])
        final[name]["alarm_sha256"] = transfer["array_digest"](alerts[name])
    blind_sha = write("blind.json",dict(prelock_sha256=lock_sha, raw_before_ais=True, by_group=aggregate,
                       final=final, union_native_scored_cells=union, union_native_scored_km2=union*.0625,
                       no_individual_alarms_or_coordinates_saved=True))
    print("Committed blind source and detector",blind_sha,
          {k:v["final_blind_alerts"] for k,v in final.items()},flush=True)
    result = ais_results(old,prior,transfer,archive,sources,src.EPOCH.timestamp(),alerts,per_group)
    write("ais.json",{"blind_sha256":blind_sha} | result)
    print("AIS association",result["union"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ordinary_verified_ais_zip",type=Path)
    ap.add_argument("ordinary_public_ocean_json",type=Path)
    args=ap.parse_args()
    execute(args.ordinary_verified_ais_zip,args.ordinary_public_ocean_json)
