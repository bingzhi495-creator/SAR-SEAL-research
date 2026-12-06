"""Replay the established Danish original OS-CFAR once over all prelocked group-27 water."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
from pyproj import Geod
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve
from shapely.geometry import box
from shapely.ops import unary_union
from zstandard import ZstdDecompressor


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
GEOMETRY = BASE / "denmark_0674b9_iw2_group27_moving_windows"
TRANSFER = BASE / "denmark_0674b9_signal_background_transfer" / "transfer.py"
BLIND = BASE / "norway_06685c_blind_OS_CFAR" / "detect.py"
G = 27
STEP = 250
N = 64
CAP = 32 << 20
MASK = "d098b9340ef162c8ec914a38a22d5cde9572a60b55c5baa1978da84c14e179a8"
RADII = (120, 200, 240)


def digest(data):
    return sha256(data).hexdigest()


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def write(name, value):
    path = HERE / name
    body = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if path.exists() and path.read_bytes() != body:
        raise ValueError(f"Re-execution diverges from immutable receipt: {name}")
    if not path.exists():
        path.write_bytes(body)
    return digest(body)


def geometry(geom, dan, chart):
    admission = geom["j"](geom["ADMIT"] / "admission.json")
    with ThreadPoolExecutor(max_workers=3) as pool:
        fp = pool.submit(geom["footprint"], dan, admission["exact_cmr"][str(G)])
        hdr = pool.submit(geom["header"], dan, admission)
        prod = pool.submit(dan["production"])
        footprint, start, cmr = fp.result()
        native = hdr.result()
        production = prod.result()
    if abs(native["t"][0] - start) > .002:
        raise ValueError("The packet clock differs from the exact ASF group start")
    geo = dan["geo"]
    ocean, chart_receipt = geo.load_ocean(chart, footprint.bounds)
    previous = geom["j"](GEOMETRY / "geometry_prelock.json")
    one_per_cell, by_win, origin = geom["windows"](geo, production, native, geo.grid(footprint, ocean, STEP))
    rows = sorted((x, y, s) for (x, y), (_, s) in one_per_cell.items())
    if (abs(native["fs"] - geo.FS) > 1e-3 or len(rows) != 2366
            or digest(json.dumps(rows).encode()) != MASK
            or {str(k): v for k, v in by_win.items()} != previous["actual_window_cells"]):
        raise ValueError("Previous geometric admission did not reproduce")
    meta = native["bytes"] + production["receipts"] + [cmr]
    return native, production, one_per_cell, origin, meta, chart_receipt


def inventory(src, native):
    name = native["base"].split("/resolve/", 1)[1] + "echo/c"
    url = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree/" + name
    body, receipt = src.read(url, 130_000, params={"recursive": "true", "limit": 300})
    items = json.loads(body)
    sizes = {tuple(map(int, item["path"][len(name)+1:].split("/"))): int(item["size"])
             for item in items if item["type"] == "file" and item["path"].startswith(name + "/")}
    if len(items) != 256 or set(sizes) != set(product(range(16), repeat=2)) or min(sizes.values()) <= 0:
        raise ValueError("Current public object inventory is incomplete")
    return sizes, receipt


def qualify_plans(dan, transfer, nor, native, production, locked, origin):
    geo = dan["geo"]
    q = native["q"]
    sy, sx = native["block_shape"]
    guard = int(max(nor["RSH"]))
    plans = {}
    for s in native["starts"]:
        cells = np.asarray(sorted((x*STEP+STEP//2, y*STEP+STEP//2) for (x, y), (_, k) in locked.items()
                                  if s == k), dtype=np.int64).reshape(-1, 2)
        if not len(cells):
            continue
        t = native["t"][s:s+N] - q["rank"] * q["pri"]
        xy = cells[:, None, :] + np.array([[-125, -125], [-125, 125], [125, -125], [125, 125]])
        corners = geo.xyz(*transfer["TO_WGS"].transform(xy[:, :, 0], xy[:, :, 1]))
        prf = 1 / q["pri"]
        path, _ = geo.two_way(production["orbit"], corners, t)
        dt = t - t.mean()
        scale = 2 * production["carrier"] / geo.C
        pred = -scale * (path @ dt) / (dt @ dt)
        index = (path - origin) * (2 * geo.FS / geo.C)
        l = np.floor(index.min(axis=(1, 2))).astype(int) - 1
        h = np.ceil(index.max(axis=(1, 2))).astype(int) + 1
        f = np.floor(((pred.min(axis=1)-scale*nor["LOS_SPEED"])/prf+.5)*N).astype(int) - 1
        a = np.ceil(((pred.max(axis=1)+scale*nor["LOS_SPEED"])/prf+.5)*N).astype(int) + 1
        all_bounds = np.column_stack((l, h, f, a))
        l, h, f, a = all_bounds.T
        valid = (l >= guard) & (h + guard < native["native_bins"]) & (a - f + 1 < N)
        bounds = all_bounds[valid]
        if len(bounds) == 0:
            continue
        first = int(min(bounds[:, 0])) - guard
        last = int(max(bounds[:, 1])) + guard + native["chirp"] - 1
        chunks = tuple((s//sy, x) for x in range(first//sx, last//sx+1))
        if last >= native["cols"] or (s+N-1)//sy != s//sy:
            raise ValueError("Required matched-filter support exceeds planned public objects")
        plans[s] = dict(cells=cells, bounds=bounds, pieces=chunks,
                        wave_bounds=(first, last), tx_time=t, prf=prf)
    return plans


def scan_way(transfer, dan, nor, src, native, production, origin, plans, sizes):
    sx = native["block_shape"][1]
    sy = native["block_shape"][0]
    q = native["q"]
    t = np.arange(native["chirp"]) / native["fs"]
    chirp = np.exp(2j*np.pi*(q["tx_pulse_start_freq"]*t + .5*q["tx_ramp_rate"]*t*t))/np.sqrt(len(t))
    reports = {}
    candidates = []
    native_receipts = []

    def read_piece(loc):
        y, x = loc
        b, receipt = src.read(native["base"] + f"echo/c/{y}/{x}", sizes[loc], class_="echo")
        if len(b) != sizes[loc] or digest(b) != receipt["sha256"] or receipt["http"] != 200:
            raise ValueError("Public waveform transport receipt did not match its catalogue")
        clear = ZstdDecompressor().decompress(b, max_output_size=sy*sx*8)
        array = np.frombuffer(clear, dtype="<c8").reshape(sy, sx)
        return array[:, :min(sx, native["cols"]-x*sx)], (y, x, len(b), receipt["sha256"])

    with ThreadPoolExecutor(max_workers=6) as pool:
        for s, plan in sorted(plans.items()):
            pieces = list(pool.map(read_piece, plan["pieces"]))
            first = s % sy
            iq = np.hstack([a[first:first+N] for a, _ in pieces]).astype(np.complex128)
            if not np.isfinite(iq).all() or np.any(~np.any(iq != 0., axis=1)):
                raise ValueError("A planned pulse has no finite nonzero IQ")
            native_receipts.extend(r for _, r in pieces)
            start = plan["pieces"][0][1] * sx
            cropped = fftconvolve(iq, chirp[None, ::-1].conj(), axes=1, mode="valid")
            checks = ((0, 0), (31, cropped.shape[1]//2), (63, cropped.shape[1]-1))
            direct = max(abs(np.vdot(chirp, iq[i, j:j+len(chirp)])-cropped[i,j]) for i,j in checks)
            err = float(direct / np.max(np.abs(cropped)))
            p = cropped * np.hanning(N)[:, None]
            fd = np.fft.fft(p, axis=0, norm="ortho")
            parseval = float(abs(np.sum(np.abs(p)**2)-np.sum(np.abs(fd)**2))/np.sum(np.abs(p)**2))
            if err > 1e-10 or parseval > 1e-12 or not np.isfinite(cropped).all():
                raise ValueError("Public waveform failed direct and Parseval numeric checks")
            end = start + cropped.shape[1]
            rc = np.zeros((N, native["native_bins"]), dtype=np.complex64)
            rc[:, start:end] = cropped

            def validated_search(power, bounds):
                if not np.array_equal(bounds, plan["bounds"]):
                    raise ValueError("Original unchanged detector rectangles differ from budget prelock")
                guard = max(nor["RSH"])
                if int(bounds[:, 0].min())-guard < start or int(bounds[:, 1].max())+guard >= end:
                    raise ValueError("Unobserved ranges could enter an OS background sample")
                score, peaks, opportunities = nor["search_frame"](power, bounds)
                shifted = bounds - np.array([start, start, 0, 0])
                other, check_peaks, check_opps = nor["search_frame"](power[:, start:end], shifted)
                if (check_peaks != peaks or check_opps != opportunities or
                        not np.array_equal(score[:, start:end], other)):
                    raise ValueError("Compact measured score and native-axis score disagree")
                return score, peaks, opportunities

            clock = dict(tx_time=plan["tx_time"], nominal_r0=origin,prf=plan["prf"],
                         processing=dict(max_direct_range_error=err, parseval_error=parseval))
            keep, tested, support = transfer["scan"](
                G, plan["cells"], dan["geo"], production, clock, rc,
                nor | {"search_frame": validated_search})
            candidates.extend((a, g, s, f, x, e, n) for a, g, _, f, x, e, n in keep)
            reports[s] = support | {"objects": len(pieces), "actual_echo_bytes": sum(r[2] for _, r in pieces),
                                    "score_exact_under_measured_slice": True}
            print(f"Measured row {s}: {len(tested)} cells, {len(pieces)} chunks, {len(keep)} pre-NMS alerts.", flush=True)
    return candidates, reports, native_receipts


def references(prior, transfer, archive, native, locked, epoch, admissible, alerts):
    chart = unary_union([box(x*STEP,y*STEP,(x+1)*STEP,(y+1)*STEP) for x,y in locked])
    t = native["t"] + epoch
    tracks, source, pos = prior["local_ais"](archive, {G:(float(t[0]),float(t[-1]))}, {G:chart}, transfer)
    wgs, utm = transfer["WGS_GRID"], transfer["WGS_LOCAL"]
    mid_is = {s: (t[s]+t[s+N-1])/2 for s in admissible}
    geod = Geod(ellps="WGS84")

    def cell(p):
        return tuple(np.floor(np.asarray(wgs.transform(*p))/STEP).astype(int))

    by_key = {}
    moving_by_key = {}
    checked = {}
    for k, track in tracks.items():
        for s, mid in mid_is.items():
            p, _ = pos(track, mid, 30.)
            if p is None:
                continue
            c = cell(p)
            if c not in admissible[s]:
                continue
            bounds = prior["brackets"](track, mid)
            end = [pos(track, t[i], 30.)[0] for i in (s, s+N-1)]
            if bounds is None or any(z is None or cell(z)!=c for z in end):
                continue
            a, b, lo, hi = bounds
            speed = geod.inv(*lo,*hi)[2]/(b-a)
            by_key.setdefault(k, {})[s] = utm.transform(*p)
            checked.setdefault(k, set()).add(s)
            if speed >= .51444444:
                moving_by_key.setdefault(k,{})[s] = utm.transform(*p)

    def match(known, radius):
        keys = list(known)
        d = np.full((len(keys), len(alerts)), np.inf)
        for i, k in enumerate(keys):
            for j, (_, _, s, _, _, x, y) in enumerate(alerts):
                z = known[k].get(s)
                if z is not None:
                    d[i,j] = np.hypot(x-z[0], y-z[1])
        hi = 1e9
        selected = linear_sum_assignment(np.where(d<=radius,d,hi))
        return int(sum(d[i,j]<=radius for i,j in zip(*selected, strict=True)))

    all_matches = {v:match(by_key,v) for v in RADII}
    moving = {v:match(moving_by_key,v) for v in RADII}
    if not set(moving_by_key).issubset(by_key):
        raise ValueError("Moving reference is outside all sparse references")
    return dict(official_authority=source, local_broadcast_keys_in_geometry_bbox=len(tracks),
                all_qualified_reference_identities=len(by_key), moving_at_least_1_kn=len(moving_by_key),
                match_whole_scope_at_radius_m=all_matches, moving_matches_at_radius_m=moving,
                unique_measurement_windows_with_reference=len(set().union(*checked.values())),
                unresolved_alerts_after_all_reference_match_at_radius_m={v:len(alerts)-n for v,n in all_matches.items()},
                complete_vessel_population_denominator=False, actual_precision_recall_false_alarm_rate_scored=False)


def run(chart, archive):
    geom = runpy.run_path(str(GEOMETRY / "study.py"))
    prior = runpy.run_path(str(geom["ORIG"] / "study.py"))
    # The Norway detector imports a shared mutable source module. Bind the Danish epoch last.
    transfer = runpy.run_path(str(TRANSFER))
    nor = runpy.run_path(str(BLIND))
    dan = runpy.run_path(str(prior["MEASURE"] / "measure_iw2.py"))
    src = dan["src"]
    original = src.read
    with patch.object(src, "read", lambda *a, **k: nor["retry"](original, *a, **k)):
        native, production, water, origin, meta, chart_proof = geometry(geom, dan, chart)
        plans = qualify_plans(dan, transfer, nor, native, production, water, origin)
        sizes, catalogue = inventory(src, native)
        objects = {p for plan in plans.values() for p in plan["pieces"]}
        cap = sum(sizes[p] for p in objects)
        budget = write("prelock.json", dict(
            protocol_sha256=digest((HERE/"PROTOCOL.md").read_bytes()),
            executable_sha256=digest(Path(__file__).read_bytes()),
            original_statistic_code_sha256=digest(TRANSFER.read_bytes()),
            original_search_nms_code_sha256=digest(BLIND.read_bytes()),
            registered_cell_axis_sha256=MASK, reference_or_wave_data_read=False,
            geometry_metadata=meta, chart=chart_proof, publisher_catalogue=catalogue, group=G,
            conditional_geometry_cells=len(water), conditional_geometry_area_km2=len(water)*.0625,
            selected_rows=native["starts"], exact_row_range_chirp_bins=native["native_bins"],
            measured_opportunity_plan_sha256=fingerprint([(s,w["bounds"].tolist()) for s,w in plans.items()]),
            cells_with_full_predeclared_OS_before_echo_read=sum(len(w["bounds"]) for w in plans.values()),
            fixed_wave_budget_bytes=CAP, planned_public_echo_bytes=cap, planned_raw_objects=len(objects),
            exact_public_object_plan_sha256=fingerprint(sorted((y,x,sizes[y,x]) for y,x in objects)),
            raw_plan_by_window={s:dict(cells=len(w["bounds"]),objects=len(w["pieces"])) for s,w in plans.items()}))
        print(f"Fixed budget before echoes: {len(objects)} objects, {cap:,} compressed bytes.", flush=True)
        if not 0 < cap <= CAP:
            raise ValueError("Required public waveform bytes exceed the preregistered budget")
        candidates, reports, raw = scan_way(transfer, dan, nor, src, native, production, origin, plans, sizes)
    if len(raw) != len(objects) or len({(y,x) for y,x,_,_ in raw}) != len(objects) or sum(x[2] for x in raw) != cap:
        raise ValueError("Complete prelocked public waveform did not execute")
    alerts, dedup = nor["dedup"](candidates)
    total_cells = sum(r["number_full_native_range_cells"] for r in reports.values())
    area = total_cells * .0625
    lock = write("blind.json", dict(preregistered_plan_sha256=budget, reference_data_read_before_scoring=False,
        actual_original_rfinject_echo_objects=len(raw), actual_compressed_echo_bytes=cap,
        raw_metadata_total_bytes=sum(r["bytes"] for r in meta)+catalogue["bytes"],
        ordered_wave_source_sha256=fingerprint(raw), separate_acquisition_from_prior_Denmark_groups=False,
        native_echo_windows_read=len(reports), total_registered_windows=len(native["starts"]),
        conditional_grid_cells=total_cells, conditional_search_area_km2=area,
        alerts_per_conditional_km2=len(alerts)/area,
        immutable_candidate_sha256=transfer["array_digest"](alerts), dedup=dedup, per_window=reports))
    print(f"Committed blind result {lock}, {area} km2, {len(alerts)} alerts. Opening exact public AIS.", flush=True)
    # This association deliberately reuses the exact measured detector window without selecting a new aperture.
    measured = {}
    for s, plan in plans.items():
        available = set(map(tuple, np.floor(plan["cells"]/STEP).astype(int)))
        if len(available) != len(plan["bounds"]):
            raise ValueError("A scored subset must be explicitly joined to native geometry before using AIS")
        measured[s] = available
    data = references(prior, transfer, archive, native, water, src.EPOCH.timestamp(), measured, alerts)
    write("ais.json", {"blind_sha256": lock} | data)
    print({k: data[k] for k in ("all_qualified_reference_identities", "moving_at_least_1_kn",
                                 "match_whole_scope_at_radius_m", "moving_matches_at_radius_m")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_exact_chart", type=Path)
    parser.add_argument("ordinary_verified_archive", type=Path)
    args = parser.parse_args()
    run(args.ordinary_exact_chart, args.ordinary_verified_archive)
