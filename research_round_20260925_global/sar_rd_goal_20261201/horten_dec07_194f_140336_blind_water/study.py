"""Blind common-range 140336 water grid with immutable two-window science."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
from pyproj import Transformer
from shapely.geometry import Point, box
from shapely.ops import transform, unary_union


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
FIXED = PUBLIC/"horten_dec07_194f_140336_fixed_recheck"
sys.path.insert(0,str(FIXED))
import waveform as W
sys.path.remove(str(FIXED))
G = W.G
ADMISSION = W.admission
GEOMETRY = W.base_geometry
C = G["C"]
STEP = 200
N = 32
L = np.arange(-16,17)
R = (-128,-96,96,128)
F = np.arange(-6,7)
MARGIN_BINS = 145
DIST = (120,200,240)
TO_GEO = Transformer.from_crs("EPSG:25832","EPSG:4326",always_xy=True)
TO_UTM = Transformer.from_crs("EPSG:4326","EPSG:25832",always_xy=True)
WATER = runpy.run_path(str(PUBLIC/"horten_moss_311802_water_scope"/"probe.py"))
PROTOCOL_SHA = "786d3b692babdd30a13a05f8425acb1e9d62f8f7bb9a46b288f76b041c2f3020"
WAVE_SHA = "82e8be9a292d3707a7a28abb8f5ed503f1fde1ef49b852bed282179426a0ff44"
LOCK_SHA = "7062ca17b9b9dee23510ac46086acfa6a1a57abc7d3da3b6cb42b4daebcc3994"


def load_exact(file,digest):
    raw = file.read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError(f"Unexpected bytes in ordinary {file.name}")
    return json.loads(raw)


def fixed_water(coverage):
    prior = json.loads((PUBLIC/"horten_moss_311802_water_scope"/"receipt.json").read_bytes())
    with ThreadPoolExecutor(2) as pool:
        sources = list(pool.map(lambda label:WATER["sea"](label,SimpleNamespace(fetch=ADMISSION.R.fetch)),
                                ("3103_Moss","3901_Horten")))
    if [x[0]["member_sha256"] for x in sources] != [x["member_sha256"] for x in prior["sources"]["kartverket_n50_shore"]]:
        raise ValueError("Official N50 differs from the previous published window")
    project = WATER["utm32"]
    scope = transform(project,box(*map(float,ADMISSION.R.BOX.split(","))))
    scope = scope.intersection(unary_union([v for _,v in sources]))
    for key in ADMISSION.PROBES[W.BURST]:
        scope = scope.intersection(transform(project,unary_union(coverage[key][1])))
    bounds = np.asarray(scope.bounds)
    lo = np.ceil(bounds[:2]/STEP).astype(int)
    hi = np.floor(bounds[2:]/STEP).astype(int)
    rows = []
    h = STEP/2
    for n in range(lo[1],hi[1]+1):
        for e in range(lo[0],hi[0]+1):
            x,y = e*STEP,n*STEP
            if scope.covers(Point(x,y)):
                cell = box(x-h,y-h,x+h,y+h)
                rows.append((x,y,scope.intersection(cell).area,scope.covers(cell)))
    return scope,rows


def read_exact_windows(raw, lock, previous):
    blobs,receipts = W.read_both(raw,lock)
    if receipts!=previous["waveform_receipts"]:
        raise ValueError("Current bounded compressed science differs from previous public two-range receipt")
    s = lock["sweep"]
    bridge = {"native":{"range_header":{"rank":s["expected_native_rank"],"quads":s["input_native_quadratures"],
                 "decimation":s["expected_native_decimation"],"pri_code":round(s["native_pri_s"]*G["F_REF"]),
                 "swst_code":s["native_swst_code"]}},
                 "geometry":{"chirp_samples":2*s["input_native_quadratures"]-
                             lock["predicted_range_compressed_column_count"]+1}}
    decoded = {arm:W.W["decode"](*wave,bridge) for arm,wave in blobs.items()}
    return decoded,receipts


def static_support(raw_points,lock,root,beam,orbit,clocks):
    lon,lat = TO_GEO.transform(raw_points[:,0],raw_points[:,1])
    sweep = lock["sweep"]
    pri = sweep["native_pri_s"]
    delay2 = sweep["expected_native_rank"]*pri
    delay1 = delay2+sweep["native_swst_code"]/G["F_REF"]
    first,last = map(datetime.fromisoformat,sweep["actual_echo_window_utc"])
    midpoint = (G["seconds"](first)+G["seconds"](last))/2
    settings = root.find("./generalAnnotation/productInformation")
    rate = float(settings.findtext("azimuthSteeringRate"))
    if abs(rate-beam["rate"])>1e-8:
        raise ValueError("Production steering rate differs")
    wavelength = C/float(settings.findtext("radarFrequency"))
    dcp = min(root.findall(".//dcEstimate"),
              key=lambda r:abs((ADMISSION.UTC(r.findtext("fineDceAzimuthStartTime"))-first).total_seconds()))
    coeff = np.fromstring(dcp.findtext("geometryDcPolynomial"),sep=" ")
    epoch = float(dcp.findtext("t0"))
    spacing = C/(2*1.25*G["F_REF"])
    max_range = (lock["predicted_range_compressed_column_count"]-1)*spacing
    result = np.ones(len(raw_points),dtype=bool)
    main_lobe = np.ones(len(raw_points),dtype=bool)
    for arm,values in clocks.items():
        received = np.array([G["seconds"](t) for t in values])
        steering = rate*(received-midpoint)
        for h in GEOMETRY.H:
            xyz = np.column_stack(G["TRANSFORM"].transform(lon,lat,np.full(len(lon),h)))
            for delay in (delay1,delay2):
                tx = received-delay
                p = orbit(tx)
                v = orbit(tx,1)
                line = xyz[:,None,:]-p[None,:,:]
                distance = np.linalg.norm(line,axis=2)
                travel = 2*distance/C
                for _ in range(4):
                    recv = orbit(tx[None,:]+travel)
                    travel = (distance+np.linalg.norm(xyz[:,None,:]-recv,axis=2))/C
                r = travel*C/2
                for origin in lock["origins_m"].values():
                    relative = r-origin
                    result &= ((relative>=200)&(relative<=max_range-200)&
                               (relative>=MARGIN_BINS*spacing)&(relative<=max_range-MARGIN_BINS*spacing)).all(axis=1)
                if arm=="main":
                    speed = np.linalg.norm(v,axis=1)
                    look = np.rad2deg(np.arcsin(np.einsum("npi,pi->np",line,v)/(speed[None,:]*distance)))
                    yaw = np.rad2deg(np.arcsin(-np.polynomial.polynomial.polyval(travel-epoch,coeff)*wavelength/(2*speed)))
                    diff = look-steering[None,:]-yaw
                    lo,hi = beam["lobe_bounds_deg"]["3"]
                    main_lobe &= ((diff>=lo+.05)&(diff<=hi-.05)).all(axis=1)
    return result,main_lobe


def archived_clocks(raw,lock):
    span = ADMISSION.SPAN
    base = span["EPOCH_ANNOTATION"]
    first = datetime.fromisoformat(lock["sweep"]["actual_echo_window_utc"][0])
    stamp = span["microseconds"](first-base)
    index = raw["clocks"].index(stamp)
    return {arm:[base+timedelta(microseconds=raw["clocks"][i+index]) for i in range(
                row["echo_offsets_inclusive"][0],row["echo_offsets_inclusive"][1]+1)]
            for arm,row in lock["geometry_based_windows"].items()}


def power(compressed,track,ranges,carrier):
    compare = W.METHOD
    columns = track[:,None]+L[None,:]
    spec = [compare["remove_geometry_phase"](compare["interpolate_track"](compressed,columns+d),ranges,C/carrier)
            for d in (0,*R)]
    p = np.asarray([np.mean(abs(s)**2,axis=1) for s in spec])
    bands = np.lib.stride_tricks.sliding_window_view(p,3,axis=1).mean(axis=2)
    centers = N//2+F-1
    focal = bands[0,centers]
    same_doppler = bands[1:,centers]
    same_range = bands[0,np.vstack((centers-4,centers+4))]
    if min(np.min(focal),np.min(same_doppler),np.min(same_range))<=0:
        raise ValueError("No actual measurable power")
    best = 10*np.log10(focal/np.maximum(same_doppler.max(axis=0),same_range.max(axis=0)))
    j = int(np.argmax(best))
    sidedb = 10*np.log10(focal[j]/np.median(same_doppler[:,j]))
    return float(best[j]),float(sidedb)


def ran_scores(rows, decoded, orbit, lock, carrier):
    coordinates = np.asarray([[x,y] for x,y,_,_ in rows])
    lon,lat = TO_GEO.transform(coordinates[:,0],coordinates[:,1])
    xyz = np.column_stack(G["TRANSFORM"].transform(lon,lat,np.zeros(len(lon))))
    records = {name:{} for name in lock["origins_m"]}
    for arm,(iq,_,tx,proof) in decoded.items():
        for name,origin in lock["origins_m"].items():
            output = []
            for pt in xyz:
                ranges = W.W["P"]["two_way"](np.broadcast_to(pt,(N,3)),tx,orbit)
                output.append(power(iq,(ranges-origin)/proof["range_spacing_m"],ranges,carrier))
            records[name][arm] = output
    return records


def suppressed(items, rows):
    ranked = sorted(items,key=lambda item:(-item[1],rows[item[0]][1],rows[item[0]][0]))
    keep = []
    for i,_ in ranked:
        e,n,_,_ = rows[i]
        if all((e-rows[j][0])**2+(n-rows[j][1])**2>240**2 for j in keep):
            keep.append(i)
    return keep


def blind_candidates(rows, records, domains):
    response,selections = {},{}
    for domain,ids in domains.items():
        response[domain],selections[domain] = {},{}
        for name,arms in records.items():
            branch,held = {},{}
            for strict in (False,True):
                cut = "six_with_8db" if strict else "six_only"
                passers = {arm:[(i,v[i][0]) for i in ids if v[i][0]>0 and (not strict or v[i][1]>=8)]
                           for arm,v in arms.items()}
                selected = {arm:suppressed(items,rows) for arm,items in passers.items()}
                branch[cut] = {"pre_merge_counts":{arm:len(items) for arm,items in passers.items()},
                               "post_merge_counts":{arm:len(items) for arm,items in selected.items()},
                               "common_exact_centres_after_merge":len(set(selected["main"])&set(selected["tail"]))}
                held[cut] = selected
            k = min(map(len,held["six_with_8db"].values()))
            equal = {arm:suppressed([(i,v[i][0]) for i in ids],rows)[:k] for arm,v in arms.items()}
            branch["equal_budget"] = {"both_windows_count":k,
                                      "common_exact_centres":len(set(equal["main"])&set(equal["tail"]))}
            held["equal_budget"] = equal
            response[domain][name],selections[domain][name] = branch,held
    return response,selections


def run(blind_commit=None):
    if sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()!=PROTOCOL_SHA:
        raise ValueError("Pre-science 200 m protocol changed")
    lock = load_exact(FIXED/"window_lock.json",LOCK_SHA)
    old = load_exact(FIXED/"results.json",WAVE_SHA)
    with ThreadPoolExecutor(max_workers=4) as pool:
        waveform_annotation = pool.submit(ADMISSION.read_raw_metadata)
        focused_m = pool.submit(ADMISSION.read_focused)
        catalogue_m = pool.submit(ADMISSION.catalogues)
        antenna = pool.submit(GEOMETRY.auxiliary_names)
        coverage,cat,_ = catalogue_m.result()
        scope,allrows = fixed_water(coverage)
        raw = waveform_annotation.result()
        root,charts,focus = focused_m.result()
        beam = antenna.result()
    if focus["actual_vh_xml_sha256"]!=lock["metadata_focus_sha256"]:
        raise ValueError("Same-mother focused input differs from the prior lock")
    orbit = GEOMETRY.build_orbit(root,G["EPOCH"])
    clocks = archived_clocks(raw,lock)
    common,main_support = static_support(np.asarray([[x,y] for x,y,_,_ in allrows]),lock,root,beam,orbit,clocks)
    rows = [r for r,subject in zip(allrows,common,strict=True) if subject]
    if not rows:
        raise ValueError("Registered windows have no common supported water cells")
    domains = {"common_range":list(range(len(rows))),
               "inside_robust_main_3db":[i for i,okay in enumerate(main_support[common]) if okay]}
    print("Pre-science supported cells",{name:len(indices) for name,indices in domains.items()},flush=True)
    decoded,receipts = read_exact_windows(raw,lock,old)
    records = ran_scores(rows,decoded,orbit,lock,old["carrier_hz"])
    report,selections = blind_candidates(rows,records,domains)
    # Candidate ordering is committed in memory and anonymously reported before calling any AIS or ferry API.
    digest = sha256(json.dumps(selections,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    if blind_commit is not None:
        with blind_commit.open("x",encoding="utf-8") as archive:
            committed = {"protocol_sha256":PROTOCOL_SHA,"before_reference_query":True,
                         "candidate_order_sha256":digest,"supported_cells":{name:len(ids) for name,ids in domains.items()},
                         "aggregate_blind_counts":report}
            archive.write(json.dumps(committed,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("Blind candidate order locked before any reference request:",digest,flush=True)
    begin,end = map(datetime.fromisoformat,lock["geometry_based_windows"]["main"]["clock_bounds_utc"])
    ref_clock = begin+(end-begin)/2
    associations = {}
    def inspect(key,resolve):
        if key!=W.BURST:
            return
        x,y = TO_UTM.transform(*resolve(ref_clock))
        for label,indices in domains.items():
            # Only known positives demonstrably within recorded wet cells join the diagnostic denominator.
            inside = scope.covers(Point(x,y)) and any(max(abs(x-rows[i][0]),abs(y-rows[i][1]))<=STEP/2 for i in indices)
            summary = {"known_independent_positive_in_scanned_cells":int(inside),"compare":{}}
            for origin,branches in selections[label].items():
                summary["compare"][origin] = {cut:{arm:{r:int(inside and any(
                    (x-rows[i][0])**2+(y-rows[i][1])**2<=r*r for i in ids)) for r in DIST}
                    for arm,ids in arms.items()} for cut,arms in branches.items()}
            associations[label] = summary
    reference = ADMISSION.actual_independent(coverage,cat,charts,inspect)
    if reference["unique_positive_references_across_both_bursts"]!=1 or set(associations)!=set(domains):
        raise ValueError("The bounded post-blind reference replay changed")
    areas = {name:{"scored_centres":len(ids),"water_intersection_km2":sum(rows[i][2] for i in ids)/1e6,
                   "fully_wet_cells_area_km2":sum(rows[i][3] for i in ids)*STEP**2/1e6} for name,ids in domains.items()}
    return {"protocol_sha256":PROTOCOL_SHA,"exact_historical_window_receipt_sha256":WAVE_SHA,
            "original_science_ranges":receipts,"science_bytes":sum(v["bytes"] for v in receipts.values()),
            "unique_real_science_pulses":64,"new_unique_pulses_beyond_fixed_window_replay":0,
            "nominal_water_scope_km2":scope.area/1e6,"nominal_wet_centres":len(allrows),"grid_spacing_m":STEP,
            "blind_area":areas,"blind_counts":report,"locked_candidate_order_sha256":digest,
            "known_independent_reference_count":1,"post_blind_associations":associations,
            "saved_per_candidate_positions_or_scores":0,"formal_independent_water_km2":0}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--blind-commit",type=Path)
    opt = parser.parse_args()
    result = run(opt.blind_commit)
    with opt.output.open("x",encoding="utf-8") as out:
        out.write(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"area":result["blind_area"],"counts":result["blind_counts"]},sort_keys=True),flush=True)

