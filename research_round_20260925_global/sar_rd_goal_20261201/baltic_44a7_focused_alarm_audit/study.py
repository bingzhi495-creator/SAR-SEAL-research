"""Measure independent focused power around a fixed set of native RD alarms."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy
import importlib.util
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CORPUS = ROOT / "baltic_44a7_focused_blind_corpus"
sys.path.insert(0, str(ROOT / "baltic_44a7_paired_reader_pilot"))
PILOT_PATH = ROOT / "baltic_44a7_paired_reader_pilot" / "study.py"
spec = importlib.util.spec_from_file_location("paired_pilot", PILOT_PATH)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)

STRIDE = 12.5
SIDES = (0, -12, 12)
DB = (6, 10)
FILES = ("lock.json", "focus.json", "results.json")


def set_scope():
    q = np.arange(-16, 17)
    r = np.hypot(q[:, None], q[None, :]) * STRIDE
    center = (abs(q[:, None]) <= 1) & (abs(q[None, :]) <= 1)
    return center, (r >= 100) & (r <= 200)


def read_features(values, center, guard):
    if not np.isfinite(values[center]).all():
        return None
    both = guard & np.isfinite(values).all(axis=2)
    if both.sum() < 64:
        return None
    difference = values[center].max(axis=0) - np.quantile(values[both], .9, axis=0)
    return float(difference.min()), float(difference[1])


def digest(pointer):
    return sha256(pointer.read_bytes()).hexdigest()


def equal_json(original, generated):
    return original == json.loads(json.dumps(generated))


def load_grd(geom, angular):
    products = {"103D": angular.PRODUCT, "E717": angular.ADJACENT}
    all_maps = {}
    coverage = {}
    for suffix, name in products.items():
        filename = "coverage.json" if suffix == "103D" else "e717_coverage.json"
        lo = pilot.read(CORPUS / ("lock.json" if suffix == "103D" else "e717_lock.json"))
        receipt = pilot.read(CORPUS / filename)
        if lo["product"] != name:
            raise ValueError("Frozen GRD identity no longer matches")
        with patch.object(angular, "GRD", angular.BASE + name + "/"):
            with ThreadPoolExecutor(max_workers=4) as pool:
                locations = list(pool.map(angular.Geolocation, angular.POLS))
                images = list(pool.map(lambda a: angular.Raster(a[0], a[1].dimensions),
                                       zip(angular.POLS, locations, strict=True)))
            pols = dict(zip(angular.POLS, zip(locations, images, strict=True), strict=True))
            for pol, (loc, raster) in pols.items():
                if loc.proof != lo["by_pol"][pol]["annotation"] or raster.metadata != lo["by_pol"][pol]["tiff_metadata"]:
                    raise ValueError("Frozen source annotations or raster layout changed")
            plans, needed = angular.scan(geom, pols)
            wave = angular.measure(lo, needed, pols)
            counts = {p: sum(v["bytes"] for v in wave[p]) for p in angular.POLS}
            if counts != receipt["source_measurement_bytes"]:
                raise ValueError("Public optical source compressed receipt differs")
            combined = {p: angular.digest("".join(v["sha256"] for v in wave[p]).encode())
                        for p in angular.POLS}
            if combined != receipt["source_measurement_sha256"]:
                raise ValueError("All original tile byte receipts must match")
            maps = {}
            for t, (wet, positions) in zip(geom["lattice_tiles"], plans, strict=True):
                values = np.full((*wet.shape, 2), np.nan, dtype=np.float32)
                for j, pol in enumerate(angular.POLS):
                    values[:, :, j][wet] = angular.log_dn(pols[pol][1].values(positions[pol]))
                maps[(t["grid_x"], t["grid_y"])] = values
            all_maps[suffix] = maps
            coverage[suffix] = counts
        print(suffix, "reproduced focused byte receipts", counts, flush=True)
    return all_maps, coverage


def support_patch(maps, indices, center, guard):
    offsets = np.arange(-16, 17, dtype=int)
    xx, yy = np.meshgrid(indices[0] + offsets, indices[1] + offsets)
    bx, by = xx // 320, yy // 320
    block = np.full((*xx.shape, 2), np.nan)
    for tile in np.unique(np.column_stack((bx.ravel(), by.ravel())), axis=0):
        image = maps.get(tuple(tile))
        if image is not None:
            keep = (bx == tile[0]) & (by == tile[1])
            block[keep] = image[319 - yy[keep] % 320, xx[keep] % 320]
    return read_features(block, center, guard)


def alarm_features(rows, maps, snapshot, timing, labels, time_reference):
    waves = snapshot["source"]
    features = {}
    center, guard = set_scope()
    for row in rows:
        xy = pilot.alarm_projection(row)
        gx, gy = np.floor(np.asarray(xy) / STRIDE).astype(int)
        channels = []
        for suffix in maps:
            scores = [support_patch(maps[suffix], (gx + shift, gy), center, guard) for shift in SIDES]
            if scores[0] is not None:
                channels.append((suffix, scores))
        if len(channels) > 1:
            raise ValueError("The two admitted focus products unexpectedly overlap the central region")
        if channels:
            suffix, scores = channels[0]
            loc, when = timing[suffix]
            middle = np.asarray([(gx + .5) * STRIDE, (gy + .5) * STRIDE])
            ll = np.asarray([labels.TO_LONLAT.transform(*middle)])
            tick, = when(loc.points(ll))
            ns = waves[row[1]][2]["t"]
            if not np.isfinite(tick):
                raise ValueError("A measured focus center has no finite azimuth timestamp")
            first = pilot_time(waves[row[1]][1].EPOCH, ns[row[2]], time_reference)
            last = pilot_time(waves[row[1]][1].EPOCH, ns[row[2]+63], time_reference)
            lag = max(first - tick, tick - last, 0.)
            features[row[1:5]] = (suffix, scores, float(lag))
    return features


def pilot_time(epoch, t, reference):
    return float(t + (epoch - reference).total_seconds())


def report_audited(rows, truth, features):
    admitted = cdist(pilot.utm_positions([x[1] for x in truth]), pilot.utm_positions([pilot.alarm_projection(r) for r in rows]))
    for pos, (key, _) in enumerate(truth):
        admitted[pos, [tuple(row[1:3]) != key for row in rows]] = np.inf
    all_stats = {}
    for radius in pilot.RADII:
        match = pilot.assignments(admitted, radius)
        ais_matched = set(match.values())
        stats = {}
        for role, idx in [("official_matched", sorted(ais_matched)),
                          ("unassociated", [i for i in range(len(rows)) if i not in ais_matched])]:
            local = [features[rows[i][1:5]] for i in idx if rows[i][1:5] in features]
            common = [v for v in local if all(s is not None for s in v[1])]
            stats[role] = dict(total=len(idx), has_focused_central_and_annulus=len(local),
                common_three_positions=len(common),
                true_joint_contrast_dB_quantiles=np.quantile([s[0][0] for _, s, _ in local], [0,.5,1]).tolist() if local else None,
                focus_time_outside_packet_distance_s_quantiles=np.quantile([t for _, _, t in local], [0,.5,1]).tolist() if local else None,
                true_above_threshold={db: sum(s[0][0] > db for _, s, _ in local) for db in DB},
                joint_positive_common={db: [sum(s[k][0] > db for _, s, _ in common)
                                             for k in range(len(SIDES))] for db in DB})
        all_stats[radius] = stats
    return all_stats


def run(geometry_path, chart, archive, output):
    geometry = pilot.read(geometry_path)
    if digest(geometry_path) != pilot.read(CORPUS / "lock.json")["geometry_sha256"]:
        raise ValueError("The blinded published geographic scope changed")
    save = lambda name, value: pilot.save(output / name, value)
    # timing.py uses its neighbouring 'study' module, not the private pilot adapter.
    sys.path.insert(0, str(CORPUS))
    clock = runpy.run_path(str(CORPUS / "timing.py"))
    ang = clock["study"]
    lock = save("lock.json", dict(protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
        code_sha256=digest(Path(__file__)), rd_location_sha256=digest(pilot.LOCATION / "locations.json"),
        source_corpus_sha256={k:digest(CORPUS/v) for k,v in pilot.SOURCE_FILES.items()},
        offsets_pix=SIDES, db=DB, formal_confirmation_scored=False))
    maps, coverage = load_grd(geometry, ang)
    timing = {k: clock["annotation_times"](v[0])[:2] for k, v in clock["adjacent"].SLICES.items() if k in maps}
    location = runpy.run_path(str(pilot.LOCATION / "study.py"))
    original_run = runpy.run_path
    memory = {}

    def adapter(path, *args, **kwargs):
        parent = original_run(path, *args, **kwargs)
        if Path(path) != ROOT / "baltic_44a7_cross_group_alarm_union" / "study.py":
            return parent
        official = parent["official"]
        def intercept(source, geo, views, prior, search, paired, archive):
            if memory:
                return official(source, geo, views, prior, search, paired, archive)
            rows = views["matched_gate"]["native_rectangle_midpoint"]
            memory.update(rows=list(rows), source=source)
            features = alarm_features(rows, maps, memory, timing, ang, clock["REF"])
            memory["features"] = features
            memory["focus_sha"] = save("focus.json", dict(lock_sha256=lock, before_ais=True,
                actual_focus_byte_counts=coverage, fixed_alarms=len(rows),
                measured_center=sum(1 for _ in features),
                common_all_three=sum(all(s is not None for s in v[1]) for v in features.values()),
                formats_per_source={k:sum(v[0]==k for v in features.values()) for k in maps}))
            refs = prior["refs"]
            def capture(*rr):
                value = refs(*rr)
                memory["references"] = value[0]
                return value
            with patch.dict(prior, {"refs": capture}):
                return official(source, geo, views, prior, search, paired, archive)
        return dict(parent, official=intercept)

    with TemporaryDirectory(prefix="rd_location_focus_audit_", dir=HERE) as task:
        place = Path(task)
        with patch.object(runpy, "run_path", adapter):
            location["run"](chart, archive, place)
        for name in location["FILES"]:
            if (place / name).read_bytes() != (pilot.LOCATION / name).read_bytes():
                raise ValueError("Frozen original localization receipt did not reproduce")
    refs = []
    for group, found in memory["references"].items():
        for _, start, mid, bracket, _ in found:
            lb, ub, a, b = bracket
            refs.append(((group,start), pilot.WGS.transform(*(a + (b-a)*(mid-lb)/(ub-lb)))))
    counts = report_audited(memory["rows"], refs, memory["features"])
    base = pilot.read(pilot.LOCATION / "results.json")["joint"]["all_arms"]["matched_gate"]["all"]["radii"]
    for radius, stats in counts.items():
        if stats["official_matched"]["total"] != base[str(radius)]["native_rectangle_midpoint"]["matched"]:
            raise ValueError("Separate reference match counts changed")
    save("results.json", dict(focus_sha256=memory["focus_sha"], strict_known_refs=len(refs),
           frozen_detector_rerun_byte_exact=True, by_radius=counts, formal_confirmation_scored=False))
    print(counts[200], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("geometry", type=Path)
    cli.add_argument("chart", type=Path)
    cli.add_argument("official_ais", type=Path)
    cli.add_argument("--verify", action="store_true")
    options = cli.parse_args()
    if options.verify:
        with TemporaryDirectory(prefix="focus_audit_repeat_", dir=HERE) as temp:
            dest = Path(temp)
            run(options.geometry, options.chart, options.official_ais, dest)
            for name in FILES:
                if (dest / name).read_bytes() != (HERE / name).read_bytes():
                    raise ValueError(f"Independent replay differs for {name}")
        pilot.save(HERE/"verification.json", dict(byte_exact={name:digest(HERE/name) for name in FILES},
                    formal_confirmation_scored=False))
    else:
        run(options.geometry, options.chart, options.official_ais, HERE)

