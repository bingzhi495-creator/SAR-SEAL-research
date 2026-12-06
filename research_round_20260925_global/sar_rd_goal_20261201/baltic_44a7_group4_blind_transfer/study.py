"""Apply the fixed Group 1 blind detector to new 44A7 IW3 VV Group 4 water."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PREV = PUBLIC/"baltic_44a7_group1_blind_water"
G = 4
ASF = "G3275916926-ASF"


def sha(raw):
    return sha256(raw).hexdigest()


def save(name,data):
    p = HERE/name
    b = (json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()
    if p.exists() and p.read_bytes()!=b:
        raise ValueError(f"Immutable result differs {name}")
    if not p.exists():
        p.write_bytes(b)
    return sha(b)


def admission(search, prior, chart):
    raw = runpy.run_path(str(PUBLIC/"gdansk_gdynia_native_geometry"/"measure.py"))
    import measure as geo
    src = raw["sources"]
    src.EPOCH,src.GPS_AT_EPOCH = raw["EPOCH"],raw["GPS_EPOCH"]
    original_read = src.read

    def retry_public(*args, **kwargs):
        for attempt in range(3):
            try:
                return original_read(*args, **kwargs)
            except ValueError as error:
                retryable = str(error).endswith((" (502)", " (503)", " (504)"))
                if attempt == 2 or not retryable:
                    raise
                print("Retry exact public metadata after transient publisher response", flush=True)

    with patch.object(src, "read", retry_public), ThreadPoolExecutor(4) as pool:
        a = pool.submit(raw["get_production"])
        b = pool.submit(prior["sources_for_group"],raw,src,G)
        c = pool.submit(src.read,src.CMR,16_000,params={"concept_id":ASF,"page_size":1})
        body,cmr = c.result()
        n = b.result()
        prod,cal = prior["production_iw3"](raw,geo,*a.result())
    registry_path = search["EARLIER"]/"geometry_lock.json"
    registry = json.loads(registry_path.read_bytes())
    known = registry["groups"][str(G)]
    poly, item = prior["footprint"](src,json.loads(body)["feed"]["entry"],n)
    water, chart_receipt = geo.load_ocean(chart,poly.bounds)
    cells = geo.grid(poly,water,search["STEP"])
    grid, counts, origin = prior["cover_windows"](geo,n,prod,cells)
    digest = sha(json.dumps(sorted((x,y,v[1]) for (x,y),v in grid.items())).encode())
    if (digest!=known["chosen_grid_hash"] or len(grid)!=known["water_cells"] or item!=known["ASF"]
        or chart_receipt!=known["chart"] or json.loads(json.dumps(cal))!=registry["production"]
        or n["receipts"]!=known["radar_metadata"]
        or {str(k):v for k,v in counts.items()}!=known["chosen_windows"]):
        raise ValueError("Group 4 original geometry, production or packet source differs")
    sizes,catalogue = prior["list_objects"](src,n)
    return geo,src,n,prod,poly,grid,origin,sizes,catalogue,cmr,sha(registry_path.read_bytes())


def choose(search,native,eligible,sizes):
    sy,sx = native["block_shape"]
    x_size = (native["cols"]+sx-1)//sx
    guard = search["GUARD"]
    catalogue = {}
    ranking = []
    for x in range(x_size-2):
        lo = x*sx
        hi = min((x+3)*sx,native["cols"])-native["chirp"]
        support = {k:v for k,v in eligible.items() if v[1][0]-guard>=lo and v[1][1]+guard<=hi}
        rows = sorted({v[0] for v in support.values()})
        objects = [(s//sy,r) for s in rows for r in range(x,x+3)]
        nbytes = sum(sizes[v] for v in objects)
        component = search["max_connected"](support)
        catalogue[x] = dict(wet_cells=len(support), connected_largest_cells=len(component),
                            object_count=len(objects), exact_compressed_size=nbytes)
        if support and len(objects)<=search["OBJECTS"] and nbytes<=search["CAP"]:
            rank = (-len(component),-len(support),x)
            ranking.append((rank,(x,support,component,rows,objects,nbytes)))
    if not ranking:
        raise ValueError("No geometry-only Group 4 range stripe within published byte cap")
    ranking.sort()
    first = ranking[0][1]
    reference,_ = search["stripe"](native,eligible,sizes)
    if first[:5] != reference:
        raise ValueError("First stripe no longer agrees with exact previously used rule")
    both = [first]
    for _,item in ranking[1:]:
        if abs(item[0]-first[0])>=3:
            both.append(item)
            break
    if len(both)==2 and (set(both[0][1]) & set(both[1][1]) or set(both[0][4]) & set(both[1][4])):
        raise ValueError("Disjoint raw range stripes cannot reuse the same fixed cell or object")
    return both,catalogue


def scan(search, src, nor, native, plan, sizes, pool):
    x,domain,_,starts,objects,nbytes = plan
    by_window = {}
    raw = []
    baseline = []
    passed = []
    jobs = {s:pool.submit(search["read_row"],src,native,s,x,sizes) for s in starts}
    for s,future in jobs.items():
        power,pieces,errors = future.result()
        original,gated,stats = search["row_values"](nor,x,s,power,domain,native)
        baseline.extend(original)
        passed.extend(gated)
        raw.extend(pieces)
        by_window[s] = dict(stats,baseline_before_dedup=len(original),gated_before_dedup=len(gated),
                            max_relative_match_and_fft_errors=errors)
    if (len(raw)!=len(objects) or sum(q[2] for q in raw)!=nbytes or
            {(r,x) for r,x,_,_ in raw}!=set(objects)):
        raise ValueError("Missing or extra precommitted public wave object")
    return baseline,passed,dict(windows=by_window,objects=sorted(raw),actual_wave_bytes=nbytes,
                                actual_water_cells=len(domain),actual_water_km2=len(domain)*.0625)


def match(search,pair,archives,source,branches,components):
    rows, official, cells = archives
    idx = {k:i for i,(k,*_) in enumerate(rows)}
    reports = {}
    for region,candidates in branches.items():
        select = [i for i,k in enumerate(cells) if k in components[region]]
        moving = [i for i in select if rows[i][-1]>=source["SPEED_KNOT"]]
        matrices = {label:np.full((len(rows),len(alarms)),np.inf)
                    for label,alarms in candidates.items()}
        for key,s,middle,bracket,_ in rows:
            a,b,lo,hi = bracket
            lon,lat = lo+(hi-lo)*((middle-a)/(b-a))
            e,n = search["WGS_LOCAL"].transform(lon,lat)
            k = idx[key]
            for name, alarms in candidates.items():
                for j,(_,g,ss,_,_,x,y) in enumerate(alarms):
                    if g==G and s==ss:
                        matrices[name][k,j] = np.hypot(x-e,y-n)
        for name, alarms in candidates.items():
            if not all(a[1]==G for a in alarms):
                raise ValueError("An original blind candidate lost its native group identity")
        cohort = {}
        for label,subset in (("all",select),("moving_at_least_1_kn",moving)):
            per_radius = {}
            for r in search["RADII"]:
                spec = np.array(subset,dtype=int)
                maps = {k:{int(spec[i]):j for i,j in pair["assignment"](a[spec],r).items()}
                        for k,a in matrices.items()}
                orig,gate = maps["original"],maps["matched_gate"]
                shared = orig.keys()&gate.keys()
                per_radius[r] = dict(
                    original_pairs=len(orig), matched_gate_pairs=len(gate),
                    same_reference_keys=len(shared), only_original=len(orig.keys()-gate.keys()),
                    only_matched_gate=len(gate.keys()-orig.keys()),
                    same_complete_alarm=sum(candidates["original"][orig[i]]==candidates["matched_gate"][gate[i]]
                                            for i in shared),
                    unmatched_original_alarms=len(candidates["original"])-len(orig),
                    unmatched_matched_gate_alarms=len(candidates["matched_gate"])-len(gate))
            cohort[label] = dict(eligible_civil_refs=len(subset),radii=per_radius)
        reports[region] = cohort
    return dict(official_source_and_union_census=official, interpreted_reference_scope=reports,
                no_identities_or_locations_saved=True, complete_ship_truth_available=False,
                formal_independent_confirmation_scored=False)


def run(archive,chart):
    search = runpy.run_path(str(PREV/"study.py"))
    search["row_values"].__globals__["G"] = G
    nor = runpy.run_path(str(search["OLD"]))
    prior = runpy.run_path(str(search["EARLIER"]/"study.py"))
    pair = runpy.run_path(str(PUBLIC/"baltic_44a7_group1_paired_identity"/"study.py"))
    geo,src,n,prod,poly,water,origin,sizes,cat,cmr,prior_geometry = admission(search,prior,chart)
    eligible = search["native_support"](geo,n,prod,water,origin,nor["LOS_SPEED"])
    plans,summary = choose(search,n,eligible,sizes)
    stripe = {str(v[0]):v for v in plans}
    union = set().union(*(set(p[1]) for p in plans))
    digest = search["fingerprint"]
    plan_lock = save("prelock.json",dict(
        protocol_sha256=sha((HERE/"PROTOCOL_ZH.md").read_bytes()),
        source_sha256=sha(Path(__file__).read_bytes()), previous_geometry_sha256=prior_geometry,
        unchanged_group1_scan_source_sha256=sha((PREV/"study.py").read_bytes()),
        unchanged_OS_CFAR_source_sha256=sha(search["OLD"].read_bytes()),
        group=G, actual_start_and_end_utc=n["endpoints"], geometry_group_water_cells=len(water),
        exact_ASF=cmr, published_echo_inventory=cat, evaluated_stripes=summary,
        registered_stripes={k:dict(columns=list(range(x,x+3)), cells=len(domain),four_connected_cells=len(support),
            geometry_and_native_window_sha256=digest(sorted((c,v) for c,v in domain.items())),
            object_bytes=sorted((y,j,sizes[y,j]) for y,j in objects), compressed_echo_bound=nbytes)
                           for k,(x,domain,support,starts,objects,nbytes) in stripe.items()},
        expected_union_km2=len(union)*.0625, no_echo_or_AIS_yet=True))
    print("Group 4 water lock",plan_lock,{k:(len(v[1]),len(v[4]),v[5]) for k,v in stripe.items()},flush=True)
    raw_original = []
    raw_gated = []
    branches = {}
    actual = {}
    with ThreadPoolExecutor(7) as pool:
        for k,p in stripe.items():
            before,after,seen = scan(search,src,nor,n,p,sizes,pool)
            raw_original.extend(before)
            raw_gated.extend(after)
            a,original = nor["dedup"](before)
            b,matched = nor["dedup"](after)
            branches[k] = dict(original=a,matched_gate=b)
            actual[k] = dict(seen,original=original,matched_gate=matched,
                             largest_component_km2=len(p[2])*.0625, alert_sha256=digest((a,b)))
            print("Completed actual new independent Group 4 stripe",k,len(a),len(b),flush=True)
    a,original = nor["dedup"](raw_original)
    b,matched = nor["dedup"](raw_gated)
    branches["union"] = dict(original=a,matched_gate=b)
    blind_hash = save("blind.json",dict(plan_sha256=plan_lock, group=G,
          area_with_complete_wave_support_km2=len(union)*.0625, cells_with_complete_wave_support=len(union),
          stripe_measurement=actual, joint_original_counts=original, joint_gate_counts=matched,
          full_alarm_geometry_not_saved=True, joint_alarm_digest=digest((a,b)),
          read_before_official_ship_reference=True, total_compressed_echo_bytes=sum(v[5] for v in plans)))
    print("Group 4 joint blind lock",blind_hash,len(a),len(b),flush=True)
    found,official,_ = prior["refs"](geo,src,{G:(n,{c:water[c] for c in union},origin,poly)},archive)
    cells = []
    for _,_,mid,bounds,_ in found[G]:
        lo,hi,left,right = bounds
        lon,lat = left+(right-left)*(mid-lo)/(hi-lo)
        cells.append(tuple(np.floor(np.asarray(geo.equal_area(lon,lat))/search["STEP"]).astype(int)))
    masks = {k:set(p[1]) for k,p in stripe.items()} | {"union":union}
    tracked = match(search,pair,(found[G],official,cells),prior,branches,masks)
    save("ais.json",dict(blind_sha256=blind_hash,**tracked))
    print("Official Group 4 post-lock reference results",tracked["interpreted_reference_scope"],flush=True)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("official_ordinary_archive",type=Path)
    parser.add_argument("verified_public_ocean",type=Path)
    args = parser.parse_args()
    run(args.official_ordinary_archive,args.verified_public_ocean)
