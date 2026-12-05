"""Measure fixed signed offsets using existing Denmark raw echoes and disjoint nearby pulses."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.signal import fftconvolve
from shapely.geometry import Point
import zstandard

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
AXIS = BASE / "denmark_0674b9_fixed_axis_frequency"
ORIGINAL = BASE / "denmark_0674b9_sparse_motion_local_transfer"
APERTURES = dict(
    original_64=(695,759), original_first_32=(695,727), original_last_32=(727,759),
    outer_first_16=(679,695), outer_last_16=(759,775))
NATIVE_R = (-7, 0, 7)
FAR = np.array([0,-24,24,-48,48])


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(name,value):
    path = HERE/name
    body = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    if path.exists() and path.read_bytes() != body:
        raise ValueError(f"Nonidentical replay of {name}")
    if not path.exists():
        path.write_bytes(body)
    return sha256(body).hexdigest()


def reader(danish, extended):
    src = danish["src"]

    def group(group_id, expected_metadata):
        base = danish["BASE"].replace("/burst_33/", f"/burst_{group_id}/")
        meta, mr = src.read(base+"echo/zarr.json", 4200)
        header_size = 1_550_000
        packet_blob, hr = src.read(base+f"zarr.json?iw2_prefix={header_size}", header_size, prefix=header_size)
        if (mr["sha256"],hr["sha256"]) != expected_metadata:
            raise ValueError("The fixed original official header SHA-256 did not reproduce")
        arr = json.loads(meta)
        h,w = arr["shape"]
        cy,cx = arr["chunk_grid"]["configuration"]["chunk_shape"]
        if (h,w,cy,cx,arr["data_type"],arr["zarr_format"]) != (1548,24072,97,1505,"complex64",3):
            raise ValueError("Changed published native geometry")
        if arr["codecs"][0]["configuration"]["endian"] != "little" or arr["codecs"][1]["name"] != "zstd":
            raise ValueError("Changed published echo codec")
        first_row, stop = 679, 775
        row_chunk = 7
        packet_headers = src.packets(packet_blob,stop)
        selected = packet_headers[first_row:stop]
        q = selected[0]
        invariant = ("range_decimation","tx_pulse_length","tx_pulse_start_freq","tx_ramp_rate",
                     "swst","pri","rank","swath_number","samples_per_line")
        if (q["swath_number"],q["range_decimation"],q["samples_per_line"]) != (11,11,w):
            raise ValueError("Wrong IW2 signal")
        for i,p in enumerate(selected):
            if any(p[field] != q[field] for field in invariant) or p["pri_count"] != q["pri_count"]+i or (
                    not p["sync_marker_valid"] or p["error_flag"] or p["signal_type_name"] != "echo"):
                raise ValueError("Extended 96-pulse measured packets did not preserve timing and acquisition fields")

        def column(j):
            raw,receipt = src.read(base+f"echo/c/{row_chunk}/{j}",540000,class_="echo")
            clear = zstandard.ZstdDecompressor().decompress(raw,max_output_size=cy*cx*8)
            chunk = np.frombuffer(clear,dtype="<c8").reshape(cy,cx)
            return chunk[:stop-first_row],receipt

        with ThreadPoolExecutor(max_workers=6) as pool:
            cols = list(pool.map(column,range(16)))
        iq = np.hstack([x for x,_ in cols])[:,:w]
        if not np.all(np.isfinite(iq)) or not iq.real.any() or not iq.imag.any():
            raise ValueError("Physically incomplete 96-pulse support")
        t = np.array([p["coarse_time"]-src.GPS_AT_EPOCH+p["fine_time"] for p in selected])
        head = packet_headers[0]
        start = head["coarse_time"]-src.GPS_AT_EPOCH+head["fine_time"]
        if not np.all(np.diff(t)>0) or np.max(abs(np.diff(t)-q["pri"]))>1/65536:
            raise ValueError("Unreliable extended ADC time base")
        w0 = dict(group=group_id,row_chunk=row_chunk,row_range=(first_row,stop),columns=tuple(range(16)),
                  first_col=0,last_first_mid=start+(h-1)*q["pri"]/2,header=q,time=t,iq=iq,
                  beam_codes=[p["azimuth_beam_address"] for p in selected])
        extended[group_id] = w0
        core = slice(16,80)
        w64 = w0 | dict(row_range=(695,759),time=t[core],iq=iq[core],header=selected[16],
                        beam_codes=w0["beam_codes"][core])
        return w64,start,[mr,hr]+[r for _,r in cols]

    return group


def trajectory(geo,bound,epoch):
    lo,hi,x,y = bound

    def at(t,height=0.):
        t = (np.asarray(t)-(lo-epoch))/(hi-lo)
        pp = x+t[:,None]*(y-x)
        return geo.xyz(*pp.T,height)

    return at


def geometry_valid(geo,w,data,reference,grid,to_grid,bound,span,epoch):
    native_t = w["time"][span]
    if w["header"]["rank"] != data["rank"] or abs(w["header"]["pri"]-data["pri"])>1e-12:
        raise ValueError("Calibrated packet timing did not reproduce")
    lo,hi,xy0,xy1 = bound
    if lo-epoch>native_t[0] or hi-epoch<native_t[-1]:
        return False
    rel = (native_t-(lo-epoch))/(hi-lo)
    xy = xy0+rel[:,None]*(xy1-xy0)
    if not all(grid.covers(Point(*q)) for q in zip(*to_grid.transform(*xy.T))):
        return False
    q = w["header"]
    base = q["rank"]*q["pri"]
    nominal = native_t-base
    focus = data["sweep"]*(native_t-w["last_first_mid"])
    edge_low,edge_high = geo.crossings(data["cal_angle"],data["cal_gain"],6)
    c = []
    for tx in (nominal, nominal-q["swst"]):
        point = reference(tx + 0.003)
        _, az = geo.two_way(data["orbit"],point,tx)
        c.append(np.diag(az)-focus)
    return min(min(x) for x in c) >= edge_low+.05 and max(max(x) for x in c) <= edge_high-.05


def fixed(axis,plane):
    q = {d:axis["values_in"](plane,np.array([0]),FAR+d)[0] for d in NATIVE_R}
    delta = 10*np.log10(q[7]/q[-7])
    winner = int(np.sign(delta[0]))*7
    by_offset = {d:axis["compare"](q[d].tolist()) for d in NATIVE_R}
    return dict(offset=by_offset,winner=winner,delta_db=float(delta[0]),
                side_exceeds_zero=bool(max(q[7][0],q[-7][0])>q[0][0]),
                direction_larger_than_every_displaced=bool(abs(delta[0]) > max(abs(delta[1:]))),
                winner_minus_zero_db=float(10*np.log10(max(q[7][0],q[-7][0])/q[0][0])))


def summarize(prior, rows):
    result = {}
    for name in APERTURES:
        hits = [x[name] for x in rows if name in x]
        result[name] = dict(eligible=len(hits), positive=sum(x["winner"]>0 for x in hits),
            negative=sum(x["winner"]<0 for x in hits), tied=sum(x["winner"]==0 for x in hits),
            direction_larger_than_every_displaced=sum(x["direction_larger_than_every_displaced"] for x in hits),
            side_exceeds_zero=sum(x["side_exceeds_zero"] for x in hits),
            positive_minus_negative_db_min_median_max=prior["quantile"]([x["delta_db"] for x in hits]),
            winning_side_minus_zero_db_min_median_max=prior["quantile"]([x["winner_minus_zero_db"] for x in hits]),
            exact_passes_by_offset={d:sum(x["offset"][d]["joint_pass"] for x in hits) for d in NATIVE_R},
            sign_matches_full=sum(row[name]["winner"]==row["original_64"]["winner"]
                                  for row in rows if name in row and "original_64" in row))
    both = [row for row in rows if {"original_64","outer_first_16","outer_last_16"}<=row.keys()]
    result["both_outer_flanks"] = dict(eligible=len(both),
        match_full_sign=sum(all(row[name]["winner"]==row["original_64"]["winner"]
                                for name in ("outer_first_16","outer_last_16")) for row in both),
        meet_joint_gate_for_full_direction=sum(all(row[name]["offset"][row["original_64"]["winner"]]["joint_pass"]
                                for name in ("outer_first_16","outer_last_16")) for row in both))
    return result


def compress(geo,w):
    h = w["header"]
    t = np.arange(round(h["tx_pulse_length"]*geo.FS))/geo.FS
    tx = np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*t+.5*h["tx_ramp_rate"]*t*t))/np.sqrt(len(t))
    rc = fftconvolve(w["iq"].astype(np.complex128),tx[None,::-1].conj(),axes=1,mode="valid")
    if not np.all(np.isfinite(rc)) or rc.shape != (96,20688):
        raise ValueError("Range compression did not reproduce expected 96-pulse support")
    return rc.astype(np.complex64)


def run(archive):
    axis = runpy.run_path(str(AXIS/"study.py"))
    checks = axis["synthetic"]()
    prior = runpy.run_path(str(ORIGINAL/"study.py"))
    transfer = runpy.run_path(str(prior["TRANSFER"]/"transfer.py"))
    clock, reference, plan, admitted = axis["prepare"](prior,transfer,archive)
    grids = prior["supports_and_clock"](transfer)[0]
    lock = write("prelock.json",dict(protocol_sha256=digest(HERE/"PROTOCOL.md"),
        executable_sha256=digest(Path(__file__)),reference_admissions=admitted,
        original_signed_axis_audit_sha256=digest(AXIS/"audit.json"),
        original_AIS_prelock_sha256=digest(ORIGINAL/"prelock.json"),
        fixed_receive_rows=APERTURES,signed_range_offsets_samples=NATIVE_R,
        comparison_shifts_samples=FAR[1:].tolist(),gate_db=8,
        public_echo_objects_read_before_prelock=0))
    print("Both known references admitted. Fixed signed offset and extended source plan locked.",flush=True)
    nor = runpy.run_path(str(prior["BLIND"]/"detect.py"))
    old = runpy.run_path(str(prior["OLDER"]/"measure.py"))
    dan = runpy.run_path(str(prior["MEASURE"]/"measure_iw2.py"))
    ext = {}
    production,_,source = transfer["verified_sources"](dan | {"group": reader(dan,ext)},nor)
    geo = dan["geo"]
    epoch = dan["src"].EPOCH.timestamp()
    dr = geo.C/(2*geo.FS)
    clock_delta = production["suppression"]-production["replica"]-production["bias"]
    collected, previous, z_sens = [], [], []
    for g,_,bound,_ in plan:
        w = ext[g]
        if np.max(abs(w["time"][[16,79]]+epoch-np.asarray(clock[g])))>1e-6:
            raise ValueError("Existing 64-pulse timestamps do not match")
        rc = compress(geo,w)
        h = w["header"]
        r0 = geo.C/2*(h["rank"]*h["pri"]+h["swst"]+clock_delta)
        tx = w["time"]-h["rank"]*h["pri"]
        reference_pos = trajectory(geo,bound,epoch)
        phase = old["path"](production["orbit"],reference_pos,tx,0.)
        samples = axis["demodulate"](rc,phase,phase,r0,production["carrier"],dr,geo.C)
        measurements = {}
        for name,(begin,end) in APERTURES.items():
            span = slice(begin-679,end-679)
            valid = geometry_valid(geo,w,production,reference_pos,grids[g],transfer["WGS_GRID"],bound,span,epoch)
            if not valid and name=="original_64":
                raise ValueError("Original 64-pulse reference fails exact trajectory and -6 dB geometry")
            if not valid:
                continue
            plane = axis["os_plane"](samples[span])
            measurements[name] = fixed(axis,plane)
            if name=="original_64":
                previous.append((dict(range_17_single_frequency=axis["scan"](plane,np.array([0]),axis["WIDE"])),{}))
                # The ±5 m values are independently evaluated at the same 64 original pulse clocks.
                nominal = phase[span]
                z_sens.append([float(np.median((old["path"](production["orbit"],reference_pos,tx[span],x)-nominal)/dr))
                               for x in (-5.,5.)])
        collected.append(measurements)
    # Verify the prior numerical aggregate without opening any per-reference historic positions.
    earlier = read(AXIS/"audit.json")["scan_summary"]["range_17_single_frequency"]
    rows = [x["range_17_single_frequency"] for x,_ in previous]
    recovered = dict()
    for field in earlier:
        recovered[field] = prior["quantile"]([x[field.removesuffix("_min_median_max")] for x in rows]) if field.endswith(
            "_min_median_max") else sum(x[field] for x in rows)
    numeric_delta = max(axis["historic_differences"](recovered,earlier))
    if numeric_delta>1e-7:
        raise ValueError(f"Previous original 17-cell result did not replay, max absolute delta {numeric_delta:.12g}")
    blocks = [x for group in source.values() for x in group]
    receipt = dict(prelock_sha256=lock, matched_official_AIS_archive=reference, clear_full_window_RF_count=2,
        native_original_center_windows=2, sensitivity_geometry=dict(altitude_minus5_m_range_sample_shift_min_median_max=
            prior["quantile"]([x[0] for x in z_sens]), altitude_plus5_m_range_sample_shift_min_median_max=
            prior["quantile"]([x[1] for x in z_sens]), applied_production_delay_seconds=clock_delta,
            seven_samples_slant_m=7*dr, seven_samples_two_way_delay_s=14*dr/geo.C),
        identical_original_17_lag_counts=True, original_max_absolute_aggregate_diff=numeric_delta,
        signed_offsets=summarize(prior,collected), synthetic_fixed_grid_checks=checks,
        public_rf_and_geometry_bytes=sum(x["bytes"] for x in blocks)+sum(x["bytes"] for x in production["receipts"]),
        public_exact_echo_blocks=sum(x.get("data_class")=="echo" for x in blocks),
        additional_zarr_echo_objects=0, more_independent_AIS_references=0, whole_scene_metrics=None,
        saved_raw_payload_or_track=False, scored_formal_confirmation=False)
    write("audit.json",receipt)
    print(json.dumps(receipt["signed_offsets"],sort_keys=True),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_existing_Danish_archive",type=Path)
    run(parser.parse_args().ordinary_existing_Danish_archive)
