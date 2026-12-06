"""Measure fixed raw IW3 opportunity and contemporaneous sparse official AIS in 44A7."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re
import runpy
import sys

import numpy as np
from pyproj import Geod
from shapely.geometry import Polygon


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DAY = "20241026"
CMR_QUERY = {
    "collection_concept_id": "C2709161906-ASF",
    "temporal": "2024-10-26T05:08:35Z,2024-10-26T05:08:48Z",
    "bounding_box": "7,53,17,59",
    "page_size": 60,
    "granule_ur": "S1*IW3*VV*BURST",
    "options[granule_ur][pattern]": "true",
}
FIXED_TIMES = {
    1: ("2024-10-26T05:08:38.646141+00:00", "2024-10-26T05:08:39.481941+00:00"),
    4: ("2024-10-26T05:08:41.404411+00:00", "2024-10-26T05:08:42.240211+00:00"),
}
FS = 4 * 37.53472224e6 * 5 / 16
STEP = 250
ECHO_BOUND = 8 << 20
MAX_OBJECTS = 24
SPEED_KNOT = 1852.0 / 3600.0
EARTH = Geod(ellps="WGS84")


def digest(raw):
    return sha256(raw).hexdigest()


def save(name, data):
    raw = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path = HERE / name
    if path.exists() and path.read_bytes() != raw:
        raise ValueError(f"Immutable receipt changed {name}")
    if not path.exists():
        path.write_bytes(raw)
    return digest(raw)


def sources_for_group(raw_source, src, group):
    base = raw_source["BASE"] + f"burst_{group}/"
    body, array_receipt = src.read(base + "echo/zarr.json", 1500)
    header, packet_receipt = src.read(
        base + "zarr.json?full_window_prefix=3000000", 3_000_000, prefix=3_000_000
    )
    meta = json.loads(body)
    rows, cols = meta["shape"]
    sy, sx = meta["chunk_grid"]["configuration"]["chunk_shape"]
    if (rows, cols, sy, sx, meta["data_type"], meta["zarr_format"]) != (1410, 19722, 89, 2466, "complex64", 3):
        raise ValueError("Unexpected public IW3 array shape or type")
    packets = src.packets(header, rows)
    q = packets[0]
    fields = ("swath_number", "range_decimation", "samples_per_line", "pri", "swst", "rank", "rx_channel_id",
              "tx_pulse_length", "tx_pulse_start_freq", "tx_ramp_rate")
    if (q["swath_number"], q["range_decimation"], q["samples_per_line"]) != (12, 9, cols):
        raise ValueError("Expected IW3 packet records")
    for i, pkt in enumerate(packets):
        if (not pkt["sync_marker_valid"] or pkt["error_flag"] or pkt["signal_type_name"] != "echo"
            or pkt["pri_count"] != q["pri_count"] + i or any(pkt[k] != q[k] for k in fields)):
            raise ValueError("Unexpected original packet quality or mode")
    clock = np.array([pkt["coarse_time"] - src.GPS_AT_EPOCH + pkt["fine_time"] for pkt in packets])
    endpoint = tuple(src.iso(clock[i]) for i in (0, -1))
    if endpoint != FIXED_TIMES[group]:
        raise ValueError(f"Original packet clocks differ {group}: {endpoint}")
    residual = abs(np.diff(clock) - q["pri"])
    candidate = tuple(range((sy - 64) // 2, rows - 63, sy))
    starts = [s for s in candidate if residual[s:s+63].max() <= 1 / 65536]
    chirp = int(round(q["tx_pulse_length"] * FS))
    return dict(t=clock, q=q, base=base, cols=cols, rows=rows, block_shape=(sy, sx), fs=FS,
                dr=299792458.0 / (2*FS), chirp=chirp, native_bins=cols-chirp+1, starts=starts,
                receipts=[array_receipt, packet_receipt], endpoints=endpoint,
                candidate_window_count=len(candidate), pri_max_abs_us=float(residual.max()*1e6),
                beam_address_first_and_last=[q.get("azimuth_beam_address"), packets[-1].get("azimuth_beam_address")])


def production_iw3(raw_source, geo, base_production, proof):
    src = raw_source["sources"]
    grid = base_production["grid"]
    entries = list(map(src.open_aux, raw_source["AUX"].items()))
    ins, cal = [v[1] for v in entries]
    timing, = [x for x in ins.iter("internalCalibrationParams") if x.findtext("swath") == "IW3" and x.findtext("polarisation") == "VV"]
    steering, = [x for x in ins.iter("swathParams") if x.findtext("swath") == "IW3"]
    gain, = [x.find("azimuthAntennaPattern") for x in cal.iter("calibrationParams")
             if x.findtext("swath") == "IW3" and x.findtext("polarisation") == "VV"]
    replica, = [x.find("referenceReplica") for x in grid.iter("replicaInformation") if x.findtext("swath") == "IW3"]
    decimation, = [x.find("downlinkValues/rangeDecimation/samplingFrequencyAfterDecimation")
                   for x in grid.iter("downlinkInformation") if x.findtext("swath") == "IW3"]
    if not np.isclose(float(decimation.text), FS, atol=.1, rtol=0) or replica.findtext("pgSource") != "Extracted":
        raise ValueError("IW3 sampling or production chirp source differs")
    strength = np.fromstring(gain.findtext("values"), sep=" ")
    angles = (np.arange(strength.size) - strength.size//2) * float(gain.findtext("azimuthAngleIncrement"))
    params = dict(
        withhold_absolute_pointing=True, suppression=float(ins.findtext(".//deltaTSuppr")),
        replica=float(replica.findtext("timeDelay")), bias=float(timing.findtext("swstBias")),
        sweep=float(steering.findtext("radarParams/azimuthSteeringRate")), sampling_frequency_hz=FS,
        minus_3dB=geo.crossings(angles, strength, 3), minus_6dB=geo.crossings(angles, strength, 6),
        production_proof=proof, reused_aux_receipts=[v[2] for v in entries],
    )
    return dict(params, orbit=base_production["orbit"], carrier=base_production["carrier"],
                cal_angle=angles, cal_gain=strength), params


def footprint(src, entries, native):
    collisions = []
    for row in entries:
        name = row.get("producer_granule_id") or row["title"]
        if "_IW3_" not in name or "_VV_" not in name or abs(src.sec(row["time_start"]) - native["t"][0]) > .001:
            continue
        if not any("_056269_06E3F0_" in v.get("href", "") for v in row["links"]):
            continue
        p = np.fromstring(row["polygons"][0][0], sep=" ").reshape(-1,2)[:,::-1]
        poly = Polygon(p)
        if poly.is_valid and not poly.is_empty:
            collisions.append((poly, dict(cmr_id=row["id"], granule=name, listed_start=row["time_start"])))
    result, = collisions
    return result


def cover_windows(geo, native, prod, cells):
    timing = native["t"]
    q = native["q"]
    rank = q["rank"] * q["pri"]
    origin = geo.C/2 * (rank + q["swst"] + prod["suppression"] - prod["replica"] - prod["bias"])
    group_center = timing[0] + (len(timing)-1) * q["pri"]/2
    dr = native["dr"]
    collocated_points = geo.xyz(*geo.inverse(
        cells[:,0,None]*STEP + np.array([0,0,STEP,STEP]), cells[:,1,None]*STEP + np.array([0,STEP,0,STEP])))
    band_min, band_max = prod["minus_6dB"]
    limits = {3: prod["minus_3dB"], 6: prod["minus_6dB"]}
    best = {}
    counts = {}
    for start in native["starts"]:
        t = timing[start:start+64]
        mid = t[31]
        _, a = geo.two_way(prod["orbit"], collocated_points, np.array([mid-rank]))
        relative = a[:,:,0] - prod["sweep"]*(mid-group_center)
        tentative = (relative.min(1)>=band_min+.05) & (relative.max(1)<=band_max-.05)
        w = dict(time=t, tx_time=t-rank, alternate_tx_time=t-rank-q["swst"], nominal_r0=origin,
                 r0=geo.C/2*(rank+q["swst"]), range_axis=(dr,(native["native_bins"]-2)*dr), center_timing=group_center)
        selected, _ = geo.support(cells[tentative].reshape(-1,2), STEP, w, prod, limits)
        verified = selected["beam6_all_offsets"]
        counts[start] = len(verified)
        for i in np.flatnonzero(tentative):
            cell = tuple(int(x) for x in cells[i])
            solution = (float(abs(relative[i].mean())), start)
            if cell in verified and (cell not in best or solution < best[cell]):
                best[cell] = solution
    return best, counts, origin


def refs(geo, src, groups, archive):
    sys.path.insert(0, str(BASE/"denmark_measured_center_ais"))
    import align_ais as dma
    prior = runpy.run_path(str(BASE/"denmark_0674b9_sparse_motion_local_transfer"/"study.py"))
    native_by_group = {g: src.EPOCH.timestamp() + data[0]["t"] for g, data in groups.items()}
    interval = {g: float(t.mean()) for g,t in native_by_group.items()}
    extents = np.asarray([v[3].bounds for v in groups.values()])
    bounds = (extents[:,0].min(), extents[:,1].min(), extents[:,2].max(), extents[:,3].max())
    pinned = HERE.parents[1]/"independent_pass_inventory"/"catalog_cache"/"aisdk-2024-10-26.zip"
    if archive.absolute() != pinned or archive.stat().st_size != 636_263_727:
        raise ValueError("Expected exact ordinary verified public Danish day archive")
    tracks, proof = dma.census(DAY, interval, bounds, archive)
    output = {}
    stats = {}
    earth = Geod(ellps="WGS84")

    def cell_of(p):
        return tuple(np.floor(np.array(geo.equal_area(*p))/STEP).astype(int))

    for g,(native, grid,_,footprint_poly) in groups.items():
        t = native_by_group[g]
        nominal = 0
        shape = []
        for key,messages in tracks.items():
            mid = interval[g]
            mid_point, _ = dma.track_position(messages, mid, 30.)
            if mid_point is not None and footprint_poly.covers(dma.shapely.Point(*mid_point)):
                nominal += 1
            options = []
            for s in native["starts"]:
                middle = (t[s]+t[s+63])/2
                p, _ = dma.track_position(messages, middle, 30.)
                if p is None:
                    continue
                cell = cell_of(p)
                if cell not in grid or grid[cell][1] != s:
                    continue
                others = [dma.track_position(messages, t[i], 30.)[0] for i in (s,s+63)]
                bound = prior["brackets"](messages, middle)
                if bound is None or any(v is None or cell_of(v)!=cell for v in others):
                    continue
                a, b, lo, hi = bound
                speed = earth.inv(*lo, *hi)[2]/(b-a)
                options.append((grid[cell][0], s, middle, bound, speed))
            if options:
                _, s, middle, bound, speed = min(options)
                shape.append((key,s,middle,bound,speed))
        output[g] = shape
        stats[g] = dict(official_time_bracketed_keys_in_nominal=nominal, locked_wet_grid_reference_count=len(shape),
                        moving_1_kn_keys=sum(v[-1]>=SPEED_KNOT for v in shape))
    counts = Counter(v[0] for v in sum(output.values(), []))
    return output, dict(official_AIS=proof, stats=stats, total_distinct_civil_references=len(counts),
                        repeated_keys=sum(v>1 for v in counts.values())), prior


def list_objects(src, native):
    path = native["base"].split("/resolve/",1)[1] + "echo/c"
    tree = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree/" + path
    raw, receipt = src.read(tree, 130_000, params=dict(recursive="true",limit=300))
    objects = {tuple(map(int,x["path"][len(path)+1:].split("/"))): int(x["size"])
               for x in json.loads(raw) if x["type"]=="file" and x["path"].startswith(path+"/")}
    expected = set(product(range(math.ceil(native["rows"]/native["block_shape"][0])),
                           range(math.ceil(native["cols"]/native["block_shape"][1]))))
    if set(objects)!=expected or min(objects.values())<=0:
        raise ValueError("Missing anonymous echo index entries")
    return objects, receipt


def run(archive, chart):
    raw = runpy.run_path(str(BASE/"gdansk_gdynia_native_geometry"/"measure.py"))
    import measure as geo
    src = raw["sources"]
    src.EPOCH, src.GPS_AT_EPOCH = raw["EPOCH"], raw["GPS_EPOCH"]
    with ThreadPoolExecutor(4) as pool:
        a = pool.submit(src.read, src.CMR, 300_000, params=CMR_QUERY)
        p = pool.submit(raw["get_production"])
        futures = {g:pool.submit(sources_for_group, raw, src, g) for g in FIXED_TIMES}
        native = {g:f.result() for g,f in futures.items()}
        cmr, cmr_receipt = a.result()
        prod, calib = production_iw3(raw, geo, *p.result())
    print("Public 44A7 original packet and instrument metadata verified", flush=True)
    burst_entries = json.loads(cmr)["feed"]["entry"]
    groups = {}
    records = {}
    for g,n in native.items():
        poly, meta = footprint(src, burst_entries, n)
        ocean, chart_receipt = geo.load_ocean(chart, poly.bounds)
        cells = geo.grid(poly, ocean, STEP)
        grid, windows, origin = cover_windows(geo, n, prod, cells)
        groups[g] = (n, grid, origin, poly)
        records[g] = dict(conditional_area_km2=len(grid)*.0625, water_cells=len(grid), available_nominal_water_cells=len(cells),
                          chosen_windows=windows, chosen_grid_hash=digest(json.dumps(sorted(
                              (x,y,v[1]) for (x,y),v in grid.items())).encode()),
                          radar_metadata=n["receipts"], native_fast_time_chirp_samples=n["chirp"],
                          raw_shape=(n["rows"],n["cols"]), block_shape=n["block_shape"],
                          first_last_UTC=n["endpoints"], candidate_64_rows=n["candidate_window_count"],
                          max_PRI_anomaly_microseconds=n["pri_max_abs_us"], chart=chart_receipt, ASF=meta)
    geometry_hash = save("geometry_lock.json", dict(
        preread_protocol_sha256=digest((HERE/"PROTOCOL_ZH.md").read_bytes()),
        source_sha256=digest(Path(__file__).read_bytes()), CMR_public_response=cmr_receipt, production=calib,
        groups=records, all_groups_union_km2=len(set().union(*(set(v[1]) for v in groups.values())))*.0625,
        locked_before_AIS_and_echo=True,
    ))
    print("Water geometry preregistered", {g:(v["water_cells"],v["conditional_area_km2"]) for g,v in records.items()}, flush=True)
    references, history, old = refs(geo, src, groups, archive)
    print("Verified official AIS",history["stats"],flush=True)
    near = runpy.run_path(str(BASE/"denmark_0674b9_iw2_group27_moving_windows"/"study.py"))
    older = runpy.run_path(str(old["OLDER"]/"measure.py"))
    ax = runpy.run_path(str(near["AXIS"]/"study.py"))
    den = runpy.run_path(str(near["DEN"]/"study.py"))
    plans = {}
    receipts = {}
    for g,(n,grid,origin,poly) in groups.items():
        runs, objects = near["waves_plan"](old, older, geo, prod, n, references[g], origin, src.EPOCH.timestamp())
        if runs:
            sizes, listed = list_objects(src, n)
            plans[g] = (runs, objects, sizes)
            receipts[g] = dict(planned_wave_objects=len(objects), planned_wave_bytes=sum(sizes[k] for k in objects),
                               planning_sha256=digest(json.dumps(objects).encode()), object_list=listed,
                               sample_control_valid_population=len(runs))
    total = sum(x["planned_wave_bytes"] for x in receipts.values())
    object_count = sum(x["planned_wave_objects"] for x in receipts.values())
    ref_hash = save("reference_lock.json", dict(geometry_lock_sha256=geometry_hash, history=history,
                   exact_wave_plans=receipts, planned_wave_bytes=total, planned_wave_object_count=object_count,
                   reference_plan_pre_wave=True, formal_confirmation_scored=False))
    print("Wave plan preregistered",total,object_count,flush=True)
    measurements = {}
    if 0 < total <= ECHO_BOUND and object_count <= MAX_OBJECTS:
        def read_one(g):
            runs, objects, sizes = plans[g]
            values, read_receipts = near["rms_wave"](
                dict(src=src,geo=geo), ax, den, prod, groups[g][0], groups[g][2], runs, objects)
            if len(read_receipts)!=len(objects) or any(x["bytes"]!=sizes[k] or x["http"]!=200
                   for k,x in zip(objects,read_receipts,strict=True)):
                raise ValueError("Original bounded waveform length changed")
            return dict(profiles=values, compressed_waveform_bytes=sum(x["bytes"] for x in read_receipts),
                        wave_sha256=[x["sha256"] for x in read_receipts])
        with ThreadPoolExecutor(2) as pool:
            measurements = dict(zip(plans,pool.map(read_one,plans),strict=True))
    save("measurement.json",dict(reference_lock_sha256=ref_hash, groups=measurements,
                                actual_wave_bytes=sum(v["compressed_waveform_bytes"] for v in measurements.values()),
                                scope="sparse_reference_motion_local_diagnostic",
                                identities_saved=False, full_ship_population_scored=False))
    print("Physical measurement complete",measurements,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("chart",type=Path)
    a = parser.parse_args()
    run(a.archive,a.chart)
