"""Measure disjoint 64-vector looks of an already public civilian Umbra acquisition."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import shapely
from scipy.ndimage import binary_erosion
from scipy.spatial.distance import cdist
from shapely.ops import transform

from joint_matching import compare_strict_apertures


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "long_beach_feb02_static_rd_blind_replay"))
import runpy

baseline = type(sys)("ordinary_long_beach_baseline")
baseline.__dict__.update(runpy.run_path(str(PUBLIC / "long_beach_feb02_static_rd_blind_replay/study.py")))


BINS, PULSES = baseline.BINS, baseline.PULSES
ARMS = baseline.ARMS
PERCENT = (10, 20, 30, 40, 60, 70, 80, 90)
CAP_META = 550_000
CAP_SIGNAL = 3 * PULSES * BINS * 8


def digest(data):
    return sha256(data).hexdigest()


def open_json(path, value):
    if path.exists():
        if baseline.reference.read(path) != value:
            raise ValueError(f"Independent replay disagrees with {path.name}")
    else:
        baseline.write(path, value)
    return digest(path.read_bytes())


def score_maps(power, valid, active):
    n = baseline.ring_sum(valid.astype("i4"))
    core = valid & (n >= 36) & binary_erosion(active)
    maps = np.stack([baseline.score_grid(z, valid, core, n) for z in power])
    core &= np.isfinite(maps).all(axis=0)
    return core, maps


def summarizes(xy, mask):
    poly, area = baseline.domain_geometry(xy, mask)
    if not np.isclose(area, poly.area, rtol=1e-8, atol=.01):
        raise ValueError("The selected projected cells do not form a conserved area union")
    return poly, dict(cells=int(mask.sum()), area_km2=area / 1e6, mask_sha256=digest(mask.tobytes()))


def modeled_window(src, meta, first, xyz, wet, active):
    ch, packet = baseline.pvp_array(src, meta, first, PULSES)
    _, xml, blocks, sign, _ = meta
    if src.total_read > CAP_META:
        raise ValueError("Metadata cap exhausted")
    if not all(np.isfinite(v).all() for v in packet.values()):
        return None
    if not np.all(packet["SIGNAL"] == 1) or not np.all(np.diff(packet["TxTime"]) > 0):
        return None
    ns = int(ch.findtext("NumSamples"))
    try:
        offset, count = baseline.effective_subband(packet, ns, BINS)
    except ValueError:
        return None
    if count != BINS:
        return None
    subset = dict(packet, SC0=packet["SC0"] + offset * packet["SCSS"])
    delay, carrier, _ = baseline.nominal_band(subset, BINS)
    f, tau = baseline.phases(xyz[wet], subset, carrier, sign)
    valid = wet.copy()
    valid[wet] &= (tau >= delay[0]) & (tau < delay[-1]) & np.isfinite(f)
    core = valid & (baseline.ring_sum(valid.astype("i4")) >= 36) & binary_erosion(active)
    start, size = blocks["SIGNAL"]
    absolute = start + int(ch.findtext("SignalArrayByteOffset")) + (
        (first + np.arange(PULSES, dtype=np.int64)) * ns + offset) * 8
    if absolute.min() < start or absolute.max() + BINS * 8 > start + size:
        raise ValueError("Planned read would leave the identified CPHD signal block")
    t0 = np.datetime64(xml.findtext("Global/Timeline/CollectionStart").rstrip("Z"), "ns")
    clock = [str(t0 + np.timedelta64(round(v * 1e9), "ns")) + "Z" for v in
             (packet["TxTime"][0], packet["TxTime"].mean(), packet["TxTime"][-1])]
    return dict(first=first, clock=clock, offsets=absolute, pvp=subset, core=core, f=f, delay=tau,
                sign=sign, offset_hash=digest(absolute.astype("<i8").tobytes()))


def acquire(config, window, wet):
    fetch = baseline.first["public_part"]
    def segment(pos):
        return fetch(config["cphd"], pos, BINS * 8, config["cphd_bytes"], config["etag"])

    with ThreadPoolExecutor(max_workers=6) as workers:
        waveform = b"".join(workers.map(segment, window["offsets"]))
    if len(waveform) != PULSES * BINS * 8:
        raise ValueError("Waveform length differs from blinded transport plan")
    signal = np.frombuffer(waveform, dtype=">c8").astype("c16").reshape(PULSES, BINS)
    if not np.isfinite(signal).all() or not (signal.real.any() and signal.imag.any()):
        raise ValueError("Incomplete actual complex I/Q aperture")
    p = window["pvp"]
    signal *= p.get("AmpSF", np.ones(PULSES))[:, None]
    spec = baseline.calculate(window["sign"], signal, p)
    f, tau = window["f"], window["delay"]
    hz, ray = spec["doppler_hz"], 2 * spec["relative_range_m"] / baseline.C
    samples = np.stack([baseline.spectrum_at(db, freq, tau, hz, ray) for db, freq in
                       ((spec["power"], f), (spec["power"], -f), (np.roll(spec["power"], -16, 0), f))])
    valid = wet.copy()
    valid[wet] &= np.all(np.isfinite(samples) & (samples > 0), axis=0)
    power = np.full((len(ARMS), *wet.shape), np.nan, "f4")
    power[:, wet] = samples
    return power, valid, dict(waveform_sha256=digest(waveform), waveform_bytes=len(waveform),
                              rd_shape=list(spec["power"].shape), numerical_checks=spec["aq"])


def radar():
    config = baseline.reference.read(baseline.reference.PRIOR_MASK)
    old = baseline.reference.read(PUBLIC / "long_beach_feb02_static_rd_blind_replay" / "lock.json")
    src = baseline.first["SAMPLE"]["PublicFile"](config["cphd"])
    src.session.trust_env = False
    wgs = baseline.Transformer.from_crs(4326, 32611, always_xy=True)
    nad83 = baseline.Transformer.from_crs(4269, 32611, always_xy=True)
    utm = baseline.Transformer.from_crs(4978, 32611, always_xy=True)
    stac, stac_bytes = baseline.footprint(config)
    counties = ("06037", "06059")
    directory = PUBLIC.parent / "long_beach_first_blind"
    water, _ = baseline.water_mask(directory, counties)
    wt = transform(nad83.transform, water).buffer(-20).intersection(transform(wgs.transform, stac))
    try:
        meta = baseline.metadata(src)
        _, xml, _, _, fmt = meta
        if (src.etag, src.size, fmt) != (config["etag"], config["cphd_bytes"], "CF8"):
            raise ValueError("Original ordinary public source binding has changed")
        xyz, basis, active = baseline.geometry(xml)
        wet = baseline.mask_water(xyz, active, basis, utm, wt)
        x, y, _ = utm.transform(*np.moveaxis(xyz, -1, 0))
        xy = np.stack((x, y), axis=-1)
        original = config["cphd_row_first_index"]
        ch, _ = baseline.pvp_array(src, meta, original, PULSES)
        total = int(ch.findtext("NumVectors"))
        candidates = {k: modeled_window(src, meta, j, xyz, wet, active) for k, j in
                     [(50, original), *((w, round(w * (total - 1) / 100) - PULSES // 2) for w in PERCENT)]}
        center = candidates[50]
        if not (center["clock"] == config["pvp_clock"] and
                center["offset_hash"] == config["signal_offsets_sha256"] and
                int(center["core"].sum()) == old["model_cells"]):
            raise ValueError("Central anonymous model failed exact support reproduction")
        selected = [50]
        union = center["core"].copy()
        for side, target in ((range(10, 50), 30), (range(60, 100), 70)):
            eligible = [k for k in side if candidates.get(k) is not None and candidates[k]["core"].any()]
            if eligible:
                k = min(eligible, key=lambda v: (-int((candidates[v]["core"] & ~union).sum()),
                                                abs(v - target), candidates[v]["first"]))
                selected.append(k)
                union |= candidates[k]["core"]
        records = {}
        for k, v in candidates.items():
            if v is None:
                records[str(k)] = {"admitted": False}
            else:
                _, extent = summarizes(xy, v["core"])
                records[str(k)] = dict(admitted=bool(v["core"].any()), first=v["first"], clock=v["clock"],
                                       offset_sha256=v["offset_hash"], **extent)
        plan = dict(protocol_sha256=digest((HERE / "PROTOCOL_ZH.md").read_bytes()), candidates=records,
                    chosen=selected, object_etag=src.etag, object_bytes=src.size, stac_body_bytes=stac_bytes,
                    metadata_bytes=src.total_read, declared_echo_cap=CAP_SIGNAL, selected_echo_bytes=len(selected)*PULSES*BINS*8,
                    reference_accessed_before_geometry_lock=False)
        geometry_hash = open_json(HERE / "geometry_lock.json", plan)
    finally:
        src.close()
    waves, readout, masks, individual = {}, {}, {}, {}
    for k in selected:
        waves[k], mask, report = acquire(config, candidates[k], wet)
        masks[k] = mask
        core, maps = score_maps(waves[k], mask, active)
        ranks = {arm: baseline.alerts(z, core, xy) for arm, z in zip(ARMS, maps, strict=True)}
        dom, extent = summarizes(xy, core)
        readout[str(k)] = dict(**report, **extent)
        individual[k] = core, ranks, dom
    _, peaks, dom = individual[50]
    bound = digest(b"".join(np.asarray(peaks[a], dtype="<f8").tobytes() for a in ARMS) + shapely.to_wkb(dom))
    if bound != old["anonymous_content_lock"]:
        raise ValueError("Original central candidates and actual same-support domain failed byte reproduction")
    if len(selected) != 3:
        raise ValueError("Both sides require disjoint geometrically qualified public windows")
    for a in selected:
        for b in selected:
            if a != b and abs(candidates[a]["first"] - candidates[b]["first"]) < PULSES:
                raise ValueError("Reusing physical pulses would invalidate the repeated-readout contrast")
    common = np.logical_and.reduce(list(masks.values()))
    union = np.logical_or.reduce([m[0] for m in individual.values()])
    common_core = None
    restricted = {}
    for k in selected:
        core, maps = score_maps(waves[k], common, active)
        common_core = core if common_core is None else common_core & core
        restricted[k] = maps
    surveyed, common_stats = summarizes(xy, common_core)
    _, union_stats = summarizes(xy, union)
    _, inc_stats = summarizes(xy, union & ~individual[50][0])
    rival = dict(center=restricted[50], early=restricted[selected[1]], late=restricted[selected[2]],
                 disjoint=np.minimum(restricted[selected[1]], restricted[selected[2]]),
                 all_three=np.minimum.reduce(list(restricted.values())))
    ranks = {k:{a:baseline.alerts(z, common_core, xy) for a, z in zip(ARMS, m, strict=True)}
             for k,m in rival.items()}
    result = dict(geometry_lock_sha256=geometry_hash, measured=readout, union=union_stats, new_over_center=inc_stats,
                  strict_shared_three_looks=common_stats, inherited_center_candidates_byte_exact=True,
                  reference_accessed_before_blind_lock=False, formal_confirmation_scored=False,
                  candidates={k:{arm: dict(total=len(v), top20=min(20, len(v)), z4=int((v[:,0] >= 4).sum()),
                      digest=digest(np.asarray(v, dtype="<f8").tobytes())) for arm,v in m.items()} for k,m in ranks.items()})
    radar_hash = open_json(HERE / "blind.json", result)
    return radar_hash, ranks, surveyed, stac, wgs, [candidates[k]["clock"] for k in selected]


def score(radar_hash, ranks, domain, stac, wgs, clocks, *, include_strict_joint=False):
    rows, transport = baseline.first["ais_member"]()
    if rows is None:
        result = dict(status="day_member_not_complete", transfer=transport, lock_sha256=radar_hash,
                      formal_confirmation_scored=False)
        if include_strict_joint:
            result["strict_joint_aperture"] = {"status": "unscored_reference_unavailable"}
        return result
    info = read_positions(rows, domain, stac, wgs, clocks)
    report = {}
    strict_roles = {}
    roles = sorted(info[0])
    for role in roles:
        sets = [x[role] for x in info]
        identities = sorted(set.intersection(*(set(m) for m in sets)))
        shared = {key: sets[0][key] for key in identities}
        lookup = dict(center=sets[0], early=sets[1], late=sets[2], disjoint=shared, all_three=shared)
        scores = {}
        for k, table in ranks.items():
            xy = np.asarray(list(lookup[k].values()), dtype=float).reshape((-1, 2))
            scores[k] = {}
            for a, v in table.items():
                distances = cdist(xy, v[:, 1:])
                scores[k][a] = {str(r):dict(top20=baseline.match(distances[:, :20], r),
                                           z4=baseline.match(distances[:, v[:, 0] >= 4], r))
                                for r in baseline.RADII}
        report[role] = dict(shared_all_clocks=len(identities), by_aperture_counts=[len(m) for m in sets], matches=scores)
        if include_strict_joint:
            strict_roles[role] = compare_strict_apertures(sets, ranks, baseline.RADII)
    result = dict(status="score_on_sparse_reference_completed", roles=report,
                  reference_member_crc32=transport["member_crc32"],
                  reference_compressed_sha256=transport["sha256_compressed"], reference_body_bytes=transport["bytes"],
                  reference_day_rows=transport["member_rows"], reference_only_cargo_tanker=True,
                  lock_sha256=radar_hash, formal_confirmation_scored=False)
    if include_strict_joint:
        result["strict_joint_aperture"] = {"status": "scored_on_sparse_reference", "roles": strict_roles}
    return result


def read_positions(rows, domain, stac, wgs, clocks):
    rows["timestamp"] = pd.to_datetime(rows.timestamp, utc=True)
    timestamps = [pd.Timestamp(clock[1]) for clock in clocks]
    window = pd.Timedelta(seconds=180)
    west, south, east, north = stac.bounds
    rows = rows[rows.timestamp.between(min(timestamps) - window, max(timestamps) + window)
                & rows.lon.between(west - .018, east + .018) & rows.lat.between(south - .018, north + .018)]
    identity_rows = list(rows.groupby("mmsi", sort=True))
    out = []
    for clock in clocks:
        extent = {k: {} for k in ("direct_interval", "nearest_30s", "bracket_60s", "bracket_120s")}
        # Scene-local ordinals in the shared parser are only tied to that invocation.
        # Group on the original in-memory key before asking it for position references.
        for index, (_, ship) in enumerate(identity_rows):
            groups, _ = baseline.reference.extract_reference(ship, "sog", stac, clock)
            for name, records in groups.items():
                assert len(records) <= 1
                if records:
                    point = records[0]
                    x, y = wgs.transform(point.lon, point.lat)
                    if shapely.covers(domain, shapely.points(x, y)):
                        extent[name][index] = (x, y)
        out.append(extent)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--blind-only", action="store_true")
    options.add_argument("--strict-joint", action="store_true",
                         help="save the registered central proxy and a strict per-look comparison separately")
    args = parser.parse_args()
    measurements = radar()
    print("New separated apertures read and candidate blind lock written.", flush=True)
    if not args.blind_only:
        result = score(*measurements, include_strict_joint=args.strict_joint)
        if args.strict_joint:
            scores_ready = result["status"] == "score_on_sparse_reference_completed"
            filename = "strict_joint_results.json" if scores_ready else "strict_joint_unscored.json"
        else:
            filename = "results.json"
        open_json(HERE / filename, result)
        print(result["status"], flush=True)


if __name__ == "__main__":
    main()
