"""Bounded measured Wales 82C1 blind study using the fixed 44A7 detector."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import importlib.util
from pathlib import Path
import runpy
import sys

import numpy as np
from pyproj import Transformer
from scipy.signal import fftconvolve
from shapely.ops import unary_union
from shapely.geometry import Point

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
GEO = BASE / "celtic_82c1_georeferenced_rd"
spec = importlib.util.spec_from_file_location("wales_82c1_public_inputs", GEO / "public_inputs.py")
sources = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sources)
existing = sys.modules.get("public_inputs")
try:
    sys.modules["public_inputs"] = sources
    geo = runpy.run_path(str(GEO / "measure.py"))
finally:
    if existing is None:
        del sys.modules["public_inputs"]
    else:
        sys.modules["public_inputs"] = existing

RULE = BASE / "baltic_44a7_group1_blind_water" / "study.py"
gate = runpy.run_path(str(RULE))
nor = runpy.run_path(str(gate["OLD"]))
TO_LOCAL = Transformer.from_crs(6933, 32630, always_xy=True)
TO_EA = Transformer.from_crs(32630, 6933, always_xy=True)
WGS_LOCAL = Transformer.from_crs(4326, 32630, always_xy=True)
STEP, N, GUARD, SPEED = 250, 64, 108, 6.0
C, FS = geo["C"], geo["FS"]
DR = C / (2 * FS)
DOMAINS = ("range_robust", "beam6_+0.00", "beam6_all_offsets")
CLOCKS = ("rank", "rank_swst")


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def source_text_hash(path):
    text = path.read_text(encoding="utf-8-sig")
    return sha256(text.encode("utf-8")).hexdigest()


def save(name, value):
    path = HERE / name
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != value:
        raise ValueError(f"Existing replay record differs: {name}")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2,
                              allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def plan_group(group):
    concept, rows = sources.GROUPS[group]
    root = sources.BASE + f"burst_{group}/"
    raw, schema = sources.read(root + "echo/zarr.json", 4096)
    meta = json.loads(raw)
    height, width = meta["shape"]
    cy, cx = meta["chunk_grid"]["configuration"]["chunk_shape"]
    if (meta["data_type"], cy, cx, meta["codecs"][1]["name"]) != ("complex64", 89, 1488, "zstd"):
        raise ValueError("Unexpected echo schema")
    b, header = sources.read(root+"zarr.json?support_prefix=1900000", 1_900_000, prefix=1_900_000)
    ends = {r: (r*cy+(cy-N)//2, r*cy+(cy+N)//2) for r in rows}
    headers = sources.packets(b, max(z[1] for z in ends.values()))
    polygon, cmr_time, receipt = sources.footprint(concept)
    epoch = sources.GPS_AT_EPOCH
    first = headers[0]["coarse_time"]-epoch+headers[0]["fine_time"]
    if abs(first-cmr_time) > .002 or max(z[1] for z in ends.values()) > height:
        raise ValueError(f"Raw echo not bound to exact burst: {group=} {first=} {cmr_time=} {height=} {ends=}")
    fields = ("range_decimation", "tx_pulse_length", "tx_pulse_start_freq", "tx_ramp_rate",
              "swst", "pri", "rank", "swath_number", "samples_per_line")
    windows = []
    left = (width//cx-5)//2
    for r, (start, stop) in ends.items():
        hdr = headers[start:stop]
        h = hdr[0]
        if any(any(p[k] != h[k] for k in fields) or p["pri_count"] != h["pri_count"]+i
               or p["signal_type_name"] != "echo" or not p["sync_marker_valid"]
               or p["error_flag"] for i,p in enumerate(hdr)):
            raise ValueError("Noncontiguous or invalid pulse packets")
        if (h["range_decimation"], h["swath_number"], h["samples_per_line"]) != (8, 10, width):
            raise ValueError("Unexpected packeting")
        time = np.array([p["coarse_time"]-epoch+p["fine_time"] for p in hdr])
        if np.max(abs(np.diff(time)-h["pri"])) > 1/65536 or np.any(np.diff(time) <= 0):
            raise ValueError("Invalid pulse time")
        windows.append(dict(group=group, row=r, start=start, stop=stop, header=h, time=time,
                            cols=tuple(range(left,left+5)), root=root, cy=cy, cx=cx,
                            center_timing=first+(height-1)*h["pri"]/2))
    return polygon, windows, {schema["url"]: schema["sha256"], header["url"]: header["sha256"],
                              f"{receipt['url']}?concept_id={concept}": receipt["geometry_and_time_sha256"]}


def bounds(cells,w,prod,clock):
    cells = sorted(cells)
    idx = np.asarray(cells, dtype=int)
    tx = w["tx_time" if clock=="rank" else "alternate_tx_time"]
    time = tx-tx.mean()
    phase = 2*prod["carrier"]/C
    pri = w["header"]["pri"]
    origin = w["nominal_r0"]+w["cols"][0]*w["cx"]*DR
    selected = {}
    for chunk in np.array_split(idx, max(1,1+len(idx)//400)):
        x = chunk[:,0,None]*STEP + np.array([0,0,STEP,STEP])
        y = chunk[:,1,None]*STEP + np.array([0,STEP,0,STEP])
        pts = geo["xyz"](*geo["inverse"](x,y))
        path, _ = geo["two_way"](prod["orbit"],pts,tx)
        fd = -phase * (path @ time)/(time @ time)
        k = (path-origin)/DR
        lo = np.floor(k.min((1,2))).astype(int)-1
        hi = np.ceil(k.max((1,2))).astype(int)+1
        flop = ((fd.min(1)-phase*SPEED)*pri+.5)*N
        fhip = ((fd.max(1)+phase*SPEED)*pri+.5)*N
        bb = np.c_[lo,hi,np.floor(flop).astype(int)-1,np.ceil(fhip).astype(int)+1]
        for cell, v in zip(chunk,bb,strict=True):
            if v[0]>=GUARD and v[1]+GUARD<w["native_bins"] and v[3]-v[2]+1<N:
                selected[tuple(map(int,cell))]=(w["start"],tuple(map(int,v)))
    return selected


def plan(prod, records, ocean_file, prior):
    coverage = []
    polygons = [r[0] for r in records]
    ocean, ocean_proof = geo["load_ocean"](ocean_file,unary_union(polygons).bounds)
    gain = {d:geo["crossings"](prod["cal_angle"],prod["cal_gain"],d) for d in (3,6)}
    for poly, windows, _ in records:
        cells = geo["grid"](poly,ocean,STEP)
        for w in windows:
            h = w["header"]
            rank = h["rank"]*h["pri"]
            head = rank+h["swst"]
            corr = prod["suppression"]-prod["replica"]-prod["bias"]
            w["native_bins"] = 5*w["cx"]-round(FS*h["tx_pulse_length"])+1
            offset = w["cols"][0]*w["cx"]
            w.update(tx_time=w["time"]-rank, alternate_tx_time=w["time"]-head,
                     nominal_r0=C*(head+corr)/2, r0=C*head/2,
                     range_axis=((offset+1)*DR,(offset+w["native_bins"]-2)*DR))
            domain,_ = geo["support"](cells,STEP,w,prod,gain)
            both = {c:bounds(domain["range_robust"],w,prod,c) for c in CLOCKS}
            joint = set.intersection(*(set(z) for z in both.values()))
            common = {k:{tuple(map(int,c)) for c in domain[k] & joint} for k in DOMAINS}
            coverage.append((poly,w,common,{c:{k:v for k,v in vs.items() if k in joint}
                                            for c,vs in both.items()}))
    proof = {x["url"]:x for x in prior["receipts"] if x["data_class"]=="echo"}
    keys = {w["root"]+f"echo/c/{w['row']}/{col}" for _,w,_,_ in coverage for col in w["cols"]}
    if keys != set(proof):
        raise ValueError("Exact prior public echo object set differs")
    echo = {u:[proof[u]["bytes"],proof[u]["sha256"]] for u in sorted(keys)}
    union = {k:set.union(*(d[k] for _,_,d,_ in coverage)) for k in DOMAINS}
    meta = {}
    for _,_,r in records:
        meta.update(r)
    lock = dict(product=sources.RAW, group_cmr={str(g):x[0] for g,x in sources.GROUPS.items()},
                grid_m=STEP, ocean_sha256=ocean_proof["sha256"], guard_native_samples=GUARD,
                coherent_pulses=N, radial_speed_halfwidth_m_s=SPEED, clocks=list(CLOCKS),
                gates_sha256={p.relative_to(BASE).as_posix():source_text_hash(p)
                              for p in (RULE,gate["OLD"],GEO/"measure.py",GEO/"public_inputs.py")},
                gate="44A7 ordered-statistics plus unchanged 8 dB same-Doppler guard; Norway 240 m suppression",
                metadata_sha256=meta, echo_by_object=echo, production_lineage=prod["lineage"],
                union={k:dict(cells=len(v),km2=len(v)/16,cell_set_sha256=fingerprint(sorted(v)))
                       for k,v in union.items()},
                windows=[dict(group=w["group"],row=w["row"],start=w["start"],stop=w["stop"],
                              first_last_utc=[sources.iso(w["time"][i]) for i in (0,-1)],
                              domain_counts={k:len(d[k]) for k in DOMAINS},
                              sha256_by_clock={c:fingerprint(sorted(b[c].items())) for c in CLOCKS})
                         for _,w,d,b in coverage])
    return coverage, union, lock


def observed(w, lock):
    def get(col):
        url = w["root"]+f"echo/c/{w['row']}/{col}"
        expected = lock["echo_by_object"][url]
        q, rec = sources.read(url, 400_000, class_="echo")
        if [rec["bytes"],rec["sha256"]] != expected:
            raise ValueError("Measured echo differs from available registered receipt")
        body = sources.zstandard.ZstdDecompressor().decompress(q, max_output_size=w["cy"]*w["cx"]*8)
        a = np.frombuffer(body,dtype="<c8").reshape(w["cy"],w["cx"])
        off = w["start"]-w["row"]*w["cy"]
        return a[off:off+N]
    with ThreadPoolExecutor(max_workers=5) as pool:
        iq = np.hstack(list(pool.map(get,w["cols"]))).astype(np.complex128)
    h = w["header"]
    n = round(FS*h["tx_pulse_length"])
    t = np.arange(n)/FS
    ref = np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*t+.5*h["tx_ramp_rate"]*t*t))/np.sqrt(n)
    rc = fftconvolve(iq,ref[None,::-1].conj(),axes=1,mode="valid")
    win = rc*np.hanning(N)[:,None]
    rd = np.fft.fftshift(np.fft.fft(win,axis=0,norm="ortho"),axes=0)
    p = abs(rd)**2
    error = abs(p.sum()-np.sum(abs(win)**2))/np.sum(abs(win)**2)
    direct = max(abs(rc[i,j]-np.vdot(ref,iq[i,j:j+n]))
                 for i,j in ((0,0),(17,512),(63,rc.shape[1]-1)))/np.max(abs(rc))
    if p.shape != (N,w["native_bins"]) or not np.isfinite(p).all() or min(np.count_nonzero(iq.real),np.count_nonzero(iq.imag))==0 or max(error,direct)>1e-11:
        raise ValueError("Invalid measured range-Doppler power or numeric control")
    return p, float(error), float(direct)


def cell_of(e,n):
    x,y = TO_EA.transform(e,n)
    return int(np.floor(x/STEP)),int(np.floor(y/STEP))


def score(coverage, union, lock):
    by_scope = defaultdict(list)
    frame = gate["row_values"]
    frame.__globals__["TO_LOCAL"] = TO_LOCAL
    audits = []
    for _,w,domain,tables in coverage:
        p, parseval, direct = observed(w,lock)
        frame.__globals__["G"] = w["group"]
        metrics = {}
        for clock in CLOCKS:
            before,after,summary = frame(nor,0,w["start"],p,tables[clock],dict(block_shape=(w["cy"],w["cx"])))
            metrics[clock] = summary | {"before_cell_passes":len(before),"after_cell_passes":len(after)}
            for k, cells in domain.items():
                for method, seq in (("OS",before),("OS_plus_8dB",after)):
                    by_scope[clock,k,method].extend(q for q in seq if cell_of(*q[5:]) in cells)
        audits.append(dict(group=w["group"],row=w["row"],shape=list(p.shape),
                           parseval_relative_error=parseval,direct_chirp_relative_error=direct,
                           clock_metrics=metrics))
    details, counts = {}, {}
    for k, cells in union.items():
        counts[k] = {}
        for method in ("OS","OS_plus_8dB"):
            candidates = {c:nor["dedup"](by_scope[c,k,method]) for c in CLOCKS}
            pos = {c:len(z[0]) for c,z in candidates.items()}
            merged, opts = nor["dedup"](sum((by_scope[c,k,method] for c in CLOCKS),[]))
            dual = sum(any((a[5]-b[5])**2+(a[6]-b[6])**2 <= 240**2
                           for b in candidates[CLOCKS[1]][0]) for a in candidates[CLOCKS[0]][0])
            details[k,method] = merged
            counts[k][method] = {"per_clock_counts":pos,
                "per_clock_dedup":{c:z[1] for c,z in candidates.items()},
                "dual_clock_rank_alerts_matched_within_240m":dual,
                "union_dedup":opts, "candidate_fingerprints":fingerprint(merged),
                "alerts_per_km2":len(merged)/(len(cells)/16) if cells else None}
    return dict(product=sources.RAW, lock_sha256=fingerprint(lock),windows=audits, summary=counts,
                echo_bytes=sum(z[0] for z in lock["echo_by_object"].values()),echo_objects=len(lock["echo_by_object"]),
                reference_status="no contemporaneous complete ship census",
                precision=None,recall=None,false_alarm_density=None, raw_iq_or_rd_retained=False),details


def fixed_markers(coverage, union, blind, details):
    newer = "https://www.trinityhouse.co.uk/asset/5623/download?1746607918=#page=75"
    older = "https://www.trinityhouse.co.uk/asset/4773/download?1642686324=#page=37"
    points = {"Skokholm":(-5-17.218/60,51+41.634/60), "Smalls":(-5-40.192/60,51+43.276/60),
              "South Bishop":(-5-24.718/60,51+51.162/60), "Strumble Head":(-5-4.424/60,52+1.788/60)}
    all_poly = unary_union([x[0] for x in coverage])
    markers = {}
    for name,(lon,lat) in points.items():
        pos = WGS_LOCAL.transform(lon,lat)
        cell = cell_of(*pos)
        markers[name] = dict(in_any_exact_burst=all_poly.covers(Point(lon,lat)),
                             in_domain={k:cell in v for k,v in union.items()},
                             gated_alert_within_240_m={k:sum((q[5]-pos[0])**2+(q[6]-pos[1])**2<=240**2
                                                for q in details[k,"OS_plus_8dB"]) for k in DOMAINS})
    return dict(public_trinity_house_sources=[older,newer], mode="independent fixed navigation-light controls only",
                blind_sha256=fingerprint(blind), markers=markers,
                warning="No contemporaneous complete ship reference, so zero matched cells do not constitute misses or negatives.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocean",type=Path,help="Optional locally stored official Natural Earth 5.1.2 copy.")
    ap.add_argument("--plan-only",action="store_true")
    a = ap.parse_args()
    prior = json.loads((GEO/"results.json").read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        future = pool.submit(sources.production)
        records = list(pool.map(plan_group,sources.GROUPS))
        prod = future.result()
    geo["validate_geometry"](prod)
    coverage,union,lock = plan(prod,records,a.ocean,prior)
    save("lock.json",lock)
    print("Registered",lock["union"],flush=True)
    if a.plan_only:
        return
    blind,details = score(coverage,union,lock)
    save("blind.json",blind)
    print("Blind",blind["summary"],flush=True)
    comparison = fixed_markers(coverage,union,blind,details)
    save("fixed_markers.json",comparison)
    print("Fixed markers",comparison["markers"],flush=True)


if __name__=="__main__":
    main()

