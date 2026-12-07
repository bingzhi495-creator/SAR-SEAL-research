"""Check native pulse support at the stored SECMAR incident locations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BLIND = runpy.run_path(str(PUBLIC / "cab1_independent_water_blind/scan.py"))
PREVIOUS = runpy.run_path(str(PUBLIC / "manche_cab1_secmar_point_geometry/measure.py"))
JOIN, EPOCH, GEO, FIXED, META = (PREVIOUS["JOIN"], PREVIOUS["EPOCH"], BLIND["geo"], BLIND["fixed"], BLIND["meta"])
GROUPS = (19, 22)
GUARD = .05
N = 64


def choose_window(clearance, edges, chunk, n):
    starts = np.arange(len(clearance)-n+1)
    same = starts//chunk == (starts+n-1)//chunk
    connected = sliding_window_view(edges,n-1).all(axis=1)
    margin = sliding_window_view(clearance,n).min(axis=1)
    eligible = same & connected & (margin >= 0)
    return int(np.argmax(np.where(eligible, margin, -np.inf))) if eligible.any() else None


def get_headers(group):
    root = f"{BLIND['adm']['HF']}/buckets/{BLIND['adm']['BUCKET']}/resolve/{BLIND['adm']['family'](BLIND['NAME'])}/burst_{group}"
    path = root.split("/resolve/",1)[1]
    spec, stamp = META["public"](root+"/echo/zarr.json",4200)
    desc = json.loads(spec)
    assert desc["data_type"]=="complex64"
    nr,nc = desc["shape"]
    cy,cx = desc["chunk_grid"]["configuration"]["chunk_shape"]
    cap = 4_400_000
    raw, meta = META["public"](root+"/zarr.json",cap,params={"original_block_header_prefix":cap},
                               extra_headers={"Range":f"bytes=0-{cap-1}"})
    assert meta["status"] == 206
    packets = FIXED["src"].packets(raw,nr)
    assert len(packets) == nr
    offset = (EPOCH-BLIND["adm"]["GPS_EPOCH"]).total_seconds()+18
    t = np.array([v["coarse_time"]-offset+v["fine_time"] for v in packets])
    master = packets[0]
    usable = np.array([p["sync_marker_valid"] and not p["error_flag"] and p["signal_type_name"]=="echo"
                       and all(p[k]==master[k] for k in FIXED["FIELDS"]) for p in packets])
    edges = usable[:-1] & usable[1:] & (abs(np.diff(t)-master["pri"]) < 1/65536)
    edges &= np.diff([p["pri_count"] for p in packets])==1
    assert np.all(usable[:32]) and np.all(edges[:31])
    return dict(path=path,root=root,nr=nr,nc=nc,cy=cy,cx=cx,p=master), t, edges, [stamp,meta]


def stable_geometry(config, header, pulse, row, group, audit_record):
    times, connected = pulse
    point = tuple(float(row[a]) for a in ("longitude", "latitude"))
    h = header["p"]
    for key in ("rank","pri"):
        assert abs(h[key]-config[key])<1e-12
    lag = h["rank"]*h["pri"]
    origin = GEO.C/2*(lag+h["swst"]+config["seconds"])
    rate = config["fs"]
    step = GEO.C/(2*rate)
    n = round(rate*h["tx_pulse_length"])
    mids = (times[0] + times[-1])/2
    nominal = (times-mids)*config["sweep"]
    paths, residuals = [], []
    for clock in (lag, lag+h["swst"]):
        for z in (-30.,0.,30.):
            distance, angle = GEO.two_way(config["orbit"], PREVIOUS["transform"](*point,z), times-clock)
            paths.append((distance-origin)/step)
            residuals.append(angle-nominal)
    path = np.asarray(paths)
    b = np.asarray(residuals)
    lower, upper = config["beam"]
    margin = np.minimum(b.min(axis=0)-lower-GUARD, upper-GUARD-b.max(axis=0))
    def interval(idx, count):
        a = path[:,idx:idx+count]
        return int(np.floor(a.min()-50/step)), int(np.ceil(a.max()+50/step))
    def utc(ts):
        from datetime import timedelta
        return (EPOCH+timedelta(seconds=float(ts))).isoformat()
    old_lo, old_hi = interval(0,32)
    assert [old_lo,old_hi] == audit_record["point_range_sensitivity_column_bounds"]
    start = choose_window(margin, connected, header["cy"], N)
    rec = dict(group=group, prior_window_position=audit_record["nominal_event_column_at_middle_of_measured_pulses_rounded"],
               first32_angle_bounds_deg=[float(b[:,:32].min()),float(b[:,:32].max())],
               first32_joint_beam_pulses=int((margin[:32]>=0).sum()),
               compatible_pulses_in_burst=int((margin>=0).sum()), full_packet_count=len(times),
               chosen_64=None)
    if start is None:
        return rec, None
    lo, hi = interval(start, N)
    assert 0 <= lo <= hi and hi+n <= header["nc"]
    assert start//header["cy"] == (start+N-1)//header["cy"]
    rec["chosen_64"] = dict(first_packet_index=start, first_last_utc=[utc(times[start]),utc(times[start+N-1])],
        clearance_min_deg=float(margin[start:start+N].min()), first_last_azimuth_residual_deg=[
            float(b[:,start:start+N].min()),float(b[:,start:start+N].max())],
        range_column_bounds_inclusive=[lo,hi])
    return rec, (start, lo, hi, n)


def read_group(group, header, windows):
    if not windows:
        return {}, []
    width, block_rows = header["cx"], header["cy"]
    by_window = {}
    needed = set()
    for tag, (start, low, high, chirp) in windows.items():
        keys = {(start//block_rows,i) for i in range(low//width, (high+chirp-1)//width+1)}
        by_window[tag] = keys
        needed |= keys
    sizes, inventory = FIXED["listings"](header)
    assert needed <= sizes.keys()
    assert sum(sizes[k] for k in needed) <= 4_200_000
    stored, proofs = FIXED["waveforms"](header,needed,sizes)
    fs = 4*37.53472224e6*5/16
    records = {}
    for key, (start, lo, hi, length) in windows.items():
        keys = sorted(by_window[key])
        left = min(c for _,c in keys)*width
        top = start%block_rows
        joint = np.hstack([stored[k][top:top+N] for k in keys])
        iq = joint[:,lo-left:hi-left+length].astype(np.complex128)
        t = np.arange(length)/fs
        source = header["p"]
        replica = np.exp(2j*np.pi*(source["tx_pulse_start_freq"]*t+.5*source["tx_ramp_rate"]*t*t))/np.sqrt(length)
        rc = fftconvolve(iq,replica[::-1].conj()[None,:],axes=1,mode="valid")
        assert rc.shape == (N,hi-lo+1) and np.isfinite(iq).all()
        window = rc * np.hanning(N)[:,None]
        rd = np.fft.fftshift(np.fft.fft(window,axis=0,norm="ortho"),axes=0)
        entries = ((0,0),(N//2,rc.shape[1]//2),(N-1,rc.shape[1]-1))
        direct_range = max(abs(rc[i,j]-np.vdot(replica,iq[i,j:j+length])) for i,j in entries)/np.abs(rc).max()
        direct_fft = max(abs(rd[i,j]-np.dot(np.exp(-2j*np.pi*(i-N//2)*np.arange(N)/N),window[:,j])/np.sqrt(N))
                         for i,j in entries)/np.abs(rd).max()
        assert max(direct_range,direct_fft)<2e-12
        records[key] = dict(complex_samples=int(np.count_nonzero(iq)), native_rd_shape=list(rd.shape),
                            max_direct_range_relative_error=float(direct_range),
                            max_direct_doppler_relative_error=float(direct_fft))
    return records, proofs


def load_cases(cache):
    ref = json.loads((PUBLIC/"manche_cab1_secmar_operational_raw_join/receipt.json").read_bytes())
    geom = json.loads((PUBLIC/"manche_cab1_secmar_point_geometry/receipt.json").read_bytes())
    name = ref["same_take_raw_parent"]
    registry = runpy.run_path(str(PUBLIC/"sarfish_holdout_honduras_reference/probe.py"))["registry"](cache)
    ops, _ = JOIN["active_operations"](*JOIN["product_clock"](name),registry[name])
    key = lambda v: tuple(JOIN["clock"](r).isoformat() for r in v)
    by_time = {key((v["date_heure_reception_alerte"],v["date_heure_fin_operation"])):v for v in ops}
    assert len(by_time)==3
    join_plan = [(JOIN["GROUPS"][r["same_datatake_focused_burst"]["VH"]["physical_burst"]],
                  by_time[key(r["alert_close_utc"])]) for r in ref["nominal_event_footprint_and_active_interval_match"]]
    return join_plan, geom["projected_record_locations"]


def audit(cache):
    with ThreadPoolExecutor(4) as pool:
        c = pool.submit(BLIND["cfg"])
        headers = {i:pool.submit(get_headers,i) for i in GROUPS}
        join_plan, previous = load_cases(cache)
        config, info = c.result(),{i:task.result() for i,task in headers.items()}
    results, proposals = [],{g:{} for g in GROUPS}
    for group, op in join_plan:
        header,t,edges,meta = info[group]
        point = tuple(float(op[k]) for k in ("longitude","latitude"))
        h = header["p"]
        r0 = GEO.C/2*(h["rank"]*h["pri"]+h["swst"]+config["seconds"])
        prop,_ = GEO.two_way(config["orbit"],PREVIOUS["transform"](*point,0.),t[:32]-h["rank"]*h["pri"])
        center = int(np.rint(((prop-r0)/(GEO.C/(2*config["fs"]))).mean()))
        pre, = [x for x in previous if x["group"]==group and x["nominal_event_column_at_middle_of_measured_pulses_rounded"]==center]
        rec, request = stable_geometry(config,header,(t,edges),op,group,pre)
        results.append(rec)
        if request is not None:
            proposals[group][str(center)] = request
    per_group = {}
    for g in GROUPS:
        samples, receipts = read_group(g,info[g][0],proposals[g])
        per_group[g] = dict(diag=samples, echo_ref=receipts)
    return dict(beam_6dB_bounds_deg=list(config["beam"]),inward_angular_guard_deg=GUARD,
                steering_rate_deg_per_s=config["sweep"], geometry_sources=config["receipts"],
                groups=per_group,header_sources={g:info[g][-1] for g in GROUPS}, sites=sorted(results,key=lambda e:e["prior_window_position"]),
                exposure_ship_truth_count=0, formally_scorable_water_km2=0)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache",type=Path)
    cli.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    r = audit(args.cache)
    payload = (json.dumps(r,indent=2,allow_nan=False)+"\n").encode("utf8")
    f = HERE/"receipt.json"
    if args.verify:
        assert f.read_bytes()==payload
    else:
        with f.open("xb") as out: out.write(payload)


if __name__=="__main__":
    main()
