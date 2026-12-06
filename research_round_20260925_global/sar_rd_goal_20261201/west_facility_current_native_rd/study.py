"""Look for independent candidate and static-facility signals on the same VH pulses."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
STACK = PUBLIC / "west_existing_gate_stack"
HISTORY = PUBLIC / "west_fixed_history_at_strong_point"
SITES = PUBLIC / "west_residual_reference_subtypes"
SOURCE = PUBLIC / "west_native_pulse_influence"
SAFE = PUBLIC / "west_short_vh_parent_support"
FILES = ("lock.json", "results.json")
ARMS = ("station_only", "preserve_candidate", "shifted_station")
FREQUENCIES = np.arange(-2, 4) / 8
WIDTHS = (128, 64, 32)
GAIN = 10 ** (3 / 10)


def evidence(compensated):
    """Return zero-station, shared nonzero candidate, and shifted-station flags."""
    data = np.asarray(compensated, dtype=np.complex128)
    if data.ndim != 3 or data.shape[1] != 2 or data.shape[2] not in WIDTHS:
        raise ValueError("Expected the co-observed candidate and facility pulse series")
    half = data.shape[-1] // 2
    values = data.reshape(len(data), 2, 2, half)
    taper = np.hanning(half)
    harmonics = np.exp(-2j * np.pi * np.arange(half)[:, None] * FREQUENCIES)
    numerator = abs((values * taper) @ harmonics) ** 2
    denominator = (abs(values) ** 2) @ taper * taper.sum()
    strength = np.divide(numerator, denominator[..., None], out=np.zeros_like(numerator),
                         where=denominator[..., None] > 0.)
    candidate, station = strength[:, 0], strength[:, 1]
    zero = station[..., 2]
    true = ((zero >= .20) & (zero >= GAIN * station[..., [1, 3]].max(-1))).all(1)
    rotated = station[..., 4]
    shifted = ((rotated >= .20) & (rotated >= GAIN * station[..., [3, 5]].max(-1))).all(1)
    nonzero = candidate[..., :5][..., [0, 1, 3, 4]]
    protect = ((nonzero >= .20) & (nonzero >= GAIN * candidate[..., [2]])).all(1).any(1)
    return np.column_stack((true, protect, shifted))


def compact_sites(catalogue, r, project, data, day, calls):
    from pyproj import Transformer

    if day in catalogue["SCENE_FILES"]:
        product = catalogue["read"](project / catalogue["SCENE_FILES"][day])["product"]
        zone = catalogue["ZONES"][day]
        lookup = (None, None, catalogue["chart_corners"], catalogue["range_column"], None,
                  catalogue["recover_grid"])
        inverse = Transformer.from_crs(32600 + zone, 4326, always_xy=True).transform
        origin = catalogue["july_origin"](data, project, day, product, inverse, lookup)
    else:
        product = catalogue["read"](project / "later_acquisitions" / day / "reference.json")["product"]
        zone = 31
        origin = catalogue["previous_late_origin"](data, day, r.engine.original(data, day, "full"))
    when = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
    epoch, margin = when.timestamp() * 1000, 90 * 86400 * 1000
    _, inventory = catalogue["catalogue"](product, when.date())
    qualified = [(lon, lat) for row, lon, lat in inventory if row["label"] == "oil"
                 and row["label_confidence"] == "high" and row["structure_start_date"] <= epoch - margin
                 and row["structure_end_date"] >= epoch + margin]
    transform = Transformer.from_crs(4326, 32600 + zone, always_xy=True)
    if not qualified:
        return np.zeros(len(calls), bool), np.empty((0, 2, 2)), zone, transform, 0, product
    locations = np.column_stack(transform.transform(*np.asarray(qualified).T))
    support = catalogue["Support"](data, day, origin)
    locations = locations[support.contains(support.cells(locations))]
    centers = origin + 20 * (calls[:, 1:][:, ::-1] + .5) * [1., -1.]
    if not support.contains(support.cells(centers), "full").all():
        raise ValueError("Inherited search support changed")
    dist, index = cKDTree(locations).query(centers)
    nearby = dist <= 50.
    pairs = np.stack((centers[nearby], locations[index[nearby]]), axis=1)
    return nearby, pairs, zone, transform, len(locations), product


def pair_waveform(radar, raw, prm, row, column, midpoint, pulses, parent_mask, *, analyze=None):
    """Use the same recorded slow-time samples in both fractional-range walks."""
    time = midpoint + np.arange(-pulses // 2, pulses // 2)
    if time[0] < 0 or time[-1] >= len(raw):
        return None
    ranges, _, _ = radar.phase_coordinates(prm, time, row[:, None], column[:, None])
    left = np.floor(ranges).astype(int)
    if not ((left >= 0) & (left + 1 < raw.shape[1])).all():
        return None
    if not (parent_mask(prm[0], time, left) & parent_mask(prm[0], time, left + 1)).all():
        return None
    first, second = raw[time, left], raw[time, left + 1]
    frac = ranges - left
    measured = first * (1 - frac) + second * frac
    halves = measured.reshape(2, 2, pulses // 2)
    if not np.isfinite(measured).all() or not (abs(halves[..., 1:-1]) > 0.).any(2).all():
        return None
    _, freq, rate = radar.phase_coordinates(prm, midpoint - .5, row, column)
    elapsed = time - (midpoint - .5)
    phase = freq[:, None] * elapsed + .5 * rate[:, None] * elapsed ** 2
    aligned = measured * np.exp(-2j * np.pi * phase)
    separation = float((np.abs(ranges[0] - ranges[1]) > 1.).mean())
    flags = evidence(aligned[None])[0] if analyze is None else analyze(aligned, measured[1] * np.exp(-2j * np.pi * phase[0]))
    return flags, separation


def measure(r, reader, parent_mask, project, day, pairs, zone, transform, product, *, analyze=None, columns=3):
    width = np.zeros(len(pairs), dtype=int)
    flags = np.zeros((len(pairs), columns), dtype=bool)
    separation = np.zeros(len(pairs))
    best = np.full(len(pairs), -np.inf)
    if not len(pairs):
        return width, flags, separation
    lon, lat = transform.transform(*np.moveaxis(pairs, -1, 0), direction="INVERSE")
    radar = r.native.radar
    pattern = re.compile(radar.PATTERN.pattern.replace("(s1a)", "(s1[ab])"))
    tree = cKDTree(pairs[:, 0])
    source = reader["BASE"].source_dir(project, day)
    for path in sorted(source.glob("*-vh-*-VD_*_rescaled.npy")):
        key = pattern.fullmatch(path.name)
        if key is None:
            continue
        metadata = ElementTree.parse(path.with_name(f"DB_OPENSAR_VD_{key[7]}.xml")).getroot()
        if metadata.findtext("SARData/SARProduct") != product:
            continue
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        if raw.dtype != np.complex64 or raw.ndim != 2 or raw.shape[1] != 512:
            raise ValueError("Ordinary measured source shape changed")
        prm = radar.sensor_parameters(metadata, radar.SAFE[1], len(raw))
        geo = prm[0]
        corners = reader["utm"](geo.longitudes, geo.latitudes, zone)
        mid = corners.mean(axis=0)
        near = np.asarray(sorted(tree.query_ball_point(mid, np.linalg.norm(corners-mid, axis=1).max()+100.)), dtype=int)
        if not len(near):
            continue
        row, column = radar.inverse_bilinear(geo, lat[near], lon[near])
        margin = np.minimum.reduce((row, column, 511-row, 511-column)).min(1)
        for where in np.flatnonzero(margin >= 0.):
            index = near[where]
            center = int(np.rint(geo.pulse(row[where, 0]) + .5))
            for pulses in WIDTHS:
                if pulses < width[index] or (pulses == width[index] and margin[where] <= best[index]):
                    break
                item = pair_waveform(radar, raw, prm, row[where], column[where], center, pulses, parent_mask, analyze=analyze)
                if item is None:
                    continue
                flags[index], separation[index] = item
                width[index], best[index] = pulses, margin[where]
                break
    return width, flags, separation


def group_summary(roles, widths, flags, separation):
    static, protect, shift = flags.T
    by = lambda select: dict(sorted(Counter(roles[select].tolist()).items()))
    return dict(admitted=by(np.ones(len(roles), dtype=bool)), measured=by(widths > 0), support_by_width={
        str(width): by(widths == width) for width in WIDTHS},
        separated_single_range_bin_in_half=by((widths > 0) & (separation >= .5)),
        static=by(static), restores=by(static & protect), protect=by(protect), shifted=by(shift))


def run(project, data, output):
    stack = runpy.run_path(str(STACK / "study.py"))
    history = runpy.run_path(str(HISTORY / "study.py"))
    historic = runpy.run_path(str(history["CATALOGUE"]))["catalogue"](project.resolve())
    prox = runpy.run_path(str(SITES / "facility.py"))
    shared = runpy.run_path(str(SOURCE / "study.py"))
    parent_mask = runpy.run_path(str(SAFE / "study.py"))["parent_sample"]
    reader = shared["reader"]()
    protocol = sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    point_file = SITES / "facility_results.json"

    def observe(phase, r, cfar, frames, cuts, n, area):
        early = phase == "calibration"
        expected = json.loads((SITES / "facility_lock.json" if early else point_file).read_bytes())
        catalogue = runpy.run_path(str(PUBLIC / "west_facility_conditional/catalog.py"))
        catalogue["catalogue"].__globals__["get"] = prox["read_json"]
        cut = cuts["stacked"]
        baseline, report = {}, {}
        calls_by_arm = {arm: {} for arm in ARMS}
        for day, (graph, scores, rejected) in frames.items():
            source = scores["stacked"]
            assert all(graph.order[tuple(row[1:])] == i for i, row in enumerate(source))
            history_flags, _ = history["history_masks"](historic[0], historic[2], {"real":historic[1]}, graph.positions)
            admitted = (source[:, 0] >= cut) & ~rejected["either"] & ~history_flags["real"][1]
            high = source[admitted]
            near, pairs, zone, transform, sites, product = compact_sites(catalogue, r, project, data, day, high)
            widths, flags, separation = measure(r, reader, parent_mask, project, day, pairs, zone, transform, product)
            marks = graph.mark(high)
            roles_by_id = {row[3]: row[1] for row in marks}
            indexes = [graph.order[tuple(row[1:])] for row in high[near]]
            roles = np.asarray([roles_by_id[index] for index in indexes])
            report[day] = group_summary(roles, widths, flags, separation)
            assert sites == expected["by_day"][day]["active_margin90_facilities"]
            assert all(report[day]["admitted"].get(role, 0) == count for role, count in
                       expected["by_day"][day]["residual"]["site50"].items())
            baseline[day] = marks
            static, protect, shift = flags.T
            for arm, gate in zip(ARMS, (static, static & ~protect, shift & ~protect), strict=True):
                drop = near.copy()
                drop[near] = gate
                calls_by_arm[arm][day] = graph.mark(high[~drop])
            print(phase, day, report[day], flush=True)
        base = shared["score"](r, cfar, baseline, baseline, cut, n, area)
        assert base["point"] == expected["points"]["history"]
        runs = {arm: shared["score"](r, cfar, rows, baseline, cut, n, area) for arm, rows in calls_by_arm.items()}
        item = dict(baseline=base, fixed_rules=runs, by_day=report, protocol_sha256=protocol,
                    formal_confirmation_scored=False, individual_rows_persisted=False)
        lock = output / FILES[0]
        if early:
            primary = runs["preserve_candidate"]
            item["selected"] = ("preserve_candidate" if primary["point"]["fp"] < base["point"]["fp"]
                                and not any(primary["lost"].values()) else "history")
            item["late_opened_before_lock"] = False
            path = lock
        else:
            selected = json.loads(lock.read_bytes())["selected"]
            item.update(selected=selected, locked_point=base if selected == "history" else runs[selected],
                        lock_sha256=sha256(lock.read_bytes()).hexdigest())
            path = output / FILES[1]
        r.engine.save(path, item)
        print(phase, item["selected"], {arm: (value["point"]["tp"], value["point"]["fp"])
                                       for arm, value in runs.items()}, flush=True)
    with TemporaryDirectory(prefix="west_native_facility_stack_", dir=data) as sc:
        stack["run"](project, data, Path(sc), observer=observe)
        assert all((Path(sc) / name).read_bytes() == (STACK / name).read_bytes() for name in FILES)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if any((HERE / name).exists() != args.verify for name in FILES):
        raise FileExistsError("Existing research receipts do not match the requested mode")
    with TemporaryDirectory(prefix="west_native_facility_", dir=args.data) as sc:
        root = Path(sc)
        run(args.project, args.data, root)
        for file in FILES:
            if args.verify:
                assert (root / file).read_bytes() == (HERE / file).read_bytes(), file
            else:
                (root / file).replace(HERE / file)
    if args.verify:
        proof = dict(byte_exact={file: sha256((HERE / file).read_bytes()).hexdigest() for file in FILES},
                     formal_confirmation_scored=False)
        (HERE / "verification.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
