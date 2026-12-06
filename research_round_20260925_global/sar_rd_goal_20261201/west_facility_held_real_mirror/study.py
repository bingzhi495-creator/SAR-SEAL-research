"""Check measured facility versus spatial-mirror predictors on held-out pulses."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from tempfile import TemporaryDirectory
from time import sleep
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import requests
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
COHERENCE = PUBLIC / "west_residual_coherence"
FACILITY = PUBLIC / "west_facility_current_native_rd"
NATIVE = PUBLIC / "west_native_pulse_influence"
SAFE = PUBLIC / "west_short_vh_parent_support"
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
WIDTHS = (128, 64, 32)
ARMS = ("facility_dominant", "mirror_dominant", "facility_protected", "mirror_protected")
CATALOGUE_ORIGINS = ("https://api.daac.asf.alaska.edu/services/search/param",
                     "https://services.arcgis.com/P3ePLMYs2RVChkJx/")
ORIGINAL_GET = requests.get


def read(path):
    return json.loads(path.read_bytes())


def catalogue_get(url, *args, **kwargs):
    """Retry transient transport failures on the inherited public catalogues only."""
    if not url.startswith(CATALOGUE_ORIGINS):
        return ORIGINAL_GET(url, *args, **kwargs)
    for attempt in range(4):
        try:
            response = ORIGINAL_GET(url, *args, **kwargs)
            if response.status_code not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                return response
            response.close()
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            if attempt == 3:
                raise
        sleep(attempt + 1)


def measures(records):
    """Return two-direction held scores and booleans from seven same-pulse series."""
    count = records.shape[1] // 2
    halves = np.asarray(records, dtype=np.complex128).reshape(7, 2, count)
    weights = np.hanning(count)
    target, refs, guards = halves[0], halves[1:3], halves[3:]
    denom = (abs(refs)**2) @ weights
    coefficients = np.divide((refs.conj() * target) @ weights, denom,
                             out=np.zeros_like(denom, dtype=complex), where=denom > 0)
    residual = target - refs * coefficients[:, ::-1, None]
    powers = (abs(target)**2) @ weights
    score = 1 - ((abs(residual)**2) @ weights) / powers
    dominates = ((score >= .65) & (score >= score[::-1] + .20)).all(axis=1)

    def coherent_power(series):
        spec = np.fft.fftshift(np.fft.fft(series * weights, n=4*count, axis=-1), axes=-1)
        limit = count // 2
        return abs(spec[..., 2*count-limit:2*count+limit+1])**2

    remaining = coherent_power(residual)
    guard = np.median(coherent_power(guards), axis=0)
    norm = ((abs(residual)**2) @ weights) * weights.sum()
    keep = ((remaining >= .20 * norm[..., None]) &
            (remaining >= 10**.6 * guard) & (guard > 0)).all(axis=1).any(axis=1)
    keep |= (guard.max(axis=1) <= 0).any()
    return score, dominates, keep


def from_waveforms(radar, raw, params, row, col, center, size, mask):
    pulses = center + np.arange(-size//2, size//2)
    if pulses[0] < 0 or pulses[-1] >= raw.shape[0]:
        return None
    ranges, _, _ = radar.phase_coordinates(params, pulses, row[:, None], col[:, None])
    if (abs(ranges[0] - ranges[1:]) > 1).mean(axis=1).min() < .5:
        return None
    series = np.concatenate((ranges, ranges[0:1] + np.asarray([-4, -3, 3, 4])[:, None]))
    index = np.floor(series).astype(int)
    if index.min() < 0 or index.max() + 1 >= raw.shape[1]:
        return None
    geo = params[0]
    if not (mask(geo, pulses, index) & mask(geo, pulses, index + 1)).all():
        return None
    fraction = series - index
    values = raw[pulses, index] * (1-fraction) + raw[pulses, index+1] * fraction
    n = len(pulses) // 2
    if not np.isfinite(values).all() or not (abs(values[:3].reshape(3, 2, n)[..., 1:-1]) > 0).any(axis=-1).all():
        return None
    _, frequency, rate = radar.phase_coordinates(params, center-.5, row[0], col[0])
    elapsed = pulses - (center-.5)
    corrected = values * np.exp(-2j*np.pi*(frequency*elapsed + .5*rate*elapsed**2))
    return measures(corrected)


def observations(r, previous, reader, parent, project, day, pairs, zone, projection, product):
    width = np.zeros(len(pairs), dtype=int)
    predicted = np.full((len(pairs), 2, 2), np.nan)
    positives = np.zeros((len(pairs), 2), bool)
    blocks = np.zeros((len(pairs), 2), bool)
    best = np.full(len(pairs), -np.inf)
    if not len(pairs):
        return width, predicted, positives, blocks
    all_points = np.concatenate((pairs, (2*pairs[:, :1]-pairs[:, 1:2])), axis=1)
    lon, lat = projection.transform(*np.moveaxis(all_points, -1, 0), direction="INVERSE")
    radar = r.native.radar
    pattern = re.compile(radar.PATTERN.pattern.replace("(s1a)", "(s1[ab])"))
    tree = cKDTree(all_points[:, 0])
    source = reader["BASE"].source_dir(project, day)
    for path in sorted(source.glob("*-vh-*-VD_*_rescaled.npy")):
        key = pattern.fullmatch(path.name)
        if key is None:
            continue
        doc = ElementTree.parse(path.with_name(f"DB_OPENSAR_VD_{key[7]}.xml")).getroot()
        if doc.findtext("SARData/SARProduct") != product:
            continue
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        if raw.dtype != np.complex64 or raw.ndim != 2 or raw.shape[1] != 512:
            raise ValueError("Ordinary measured source shape changed")
        params = radar.sensor_parameters(doc, radar.SAFE[1], len(raw))
        geo = params[0]
        corners = reader["utm"](geo.longitudes, geo.latitudes, zone)
        center = corners.mean(axis=0)
        limit = np.linalg.norm(corners-center, axis=1).max() + 100.
        keys = np.asarray(sorted(tree.query_ball_point(center, limit)), dtype=int)
        if not len(keys):
            continue
        row, col = radar.inverse_bilinear(geo, lat[keys], lon[keys])
        margin = np.minimum.reduce((row, col, 511-row, 511-col)).min(axis=1)
        for at in np.flatnonzero(margin >= 0):
            index = keys[at]
            clock = int(np.rint(geo.pulse(row[at, 0]) + .5))
            for size in WIDTHS:
                if size < width[index] or (size == width[index] and margin[at] <= best[index]):
                    break
                scored = from_waveforms(radar, raw, params, row[at], col[at], clock, size, parent)
                if scored is not None:
                    predicted[index], positives[index], blocks[index] = scored
                    width[index], best[index] = size, margin[at]
                    break
    return width, predicted, positives, blocks


def run(project, data, output):
    src = runpy.run_path(str(COHERENCE / "study.py"))
    previous = runpy.run_path(str(FACILITY / "study.py"))
    reader = runpy.run_path(str(NATIVE / "study.py"))["reader"]()
    parent = runpy.run_path(str(SAFE / "study.py"))["parent_sample"]
    protocol = sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    loaders = {}
    lock = output / "lock.json"

    def observer(phase, r, frames, cut, n, area, receipt):
        calibration = phase == "calibration"
        name = "lock.json" if calibration else "results.json"
        parent_receipt = read(COHERENCE / name)
        assert receipt == parent_receipt
        if not loaders:
            facility = runpy.run_path(str(PUBLIC / "west_facility_conditional/catalog.py"))
            facility["catalogue"].__globals__["get"] = runpy.run_path(
                str(PUBLIC / "west_residual_reference_subtypes/facility.py"))["read_json"]
            loaders["catalogue"] = facility
        branches = {tag: {} for tag in ("history", "coherence", *ARMS)}
        trends = {}
        for day, graph, calls, kept, ids, curve, peer_inside, reject in frames:
            high = calls[ids]
            near, pairs, zone, projection, count, product = previous["compact_sites"](
                loaders["catalogue"], r, project, data, day, high)
            widths, scores, dominates, protect = observations(
                r, previous, reader, parent, project, day, pairs, zone, projection, product)
            assert count == read(PUBLIC / "west_residual_reference_subtypes" /
                                 ("facility_lock.json" if calibration else "facility_results.json"))[
                                     "by_day"][day]["active_margin90_facilities"]
            original_mark = graph.mark(high)
            branches["history"][day] = original_mark
            old = ~reject["long_coh"]
            base_mark = graph.mark(high[old])
            branches["coherence"][day] = base_mark
            outside = set(ids[~near].tolist())
            original_labels = {item[3]: item[1] for item in original_mark}
            kept_labels = {item[3]: item[1] for item in base_mark}
            focus = ids[near]
            from_original = np.asarray([original_labels[ix] for ix in focus])
            from_coherence = np.asarray([kept_labels.get(ix, "-") for ix in focus])
            if len(focus):
                assert not outside.intersection(focus)
            diagnostics = {}
            for tag, values in (("history", from_original), ("coherence", from_coherence)):
                tally = lambda mask: {key: int((values[mask] == key).sum()) for key in ROLES}
                medians = {}
                for key in ROLES:
                    good = (values == key) & (widths > 0)
                    if good.any():
                        a = scores[good].min(axis=2)
                        medians[key] = (np.median(a[:, 0]), np.median(a[:, 1]),
                                        np.median(a[:, 0]-a[:, 1]))
                diagnostics[tag] = {
                    "near": tally(widths >= 0), "measured": tally(widths > 0),
                    "widths": {str(w): tally(widths == w) for w in WIDTHS},
                    "held_worst_half_medians_real_mirror_difference": medians,
                    "dominant": {label: tally(dominates[:, i]) for i, label in enumerate(("real", "mirror"))},
                    "protected_when_dominant": {label: tally(dominates[:, i] & protect[:, i])
                                                 for i, label in enumerate(("real", "mirror"))},
                }
            trends[day] = diagnostics
            masks = np.column_stack((dominates, dominates & ~protect))
            for i, arm in enumerate(ARMS):
                remove = np.zeros(len(high),bool)
                remove[near] = masks[:, i]
                branches[arm][day] = graph.mark(high[old & ~remove])
            print(phase, day, len(focus), int((widths > 0).sum()), flush=True)

        evaluator = r.engine.earlier_score
        points = {tag: evaluator.snapshot(r.engine.rank_inputs(rows), cut, n, area)
                  for tag, rows in branches.items()}
        assert points["coherence"] == parent_receipt["points"]["long_coh"]
        assert points["history"] == parent_receipt["points"]["history"]
        ids = lambda rows: {x[2] for x in rows if x[1] == "tp"}
        moves = {tag: {d: dict(lost=len(ids(base)-ids(rows[d])), gained=len(ids(rows[d])-ids(base)))
                       for d, base in branches["coherence"].items()} for tag, rows in branches.items()}
        if calibration:
            active = ("facility_protected" if points["facility_protected"]["fp"] < points["coherence"]["fp"]
                      and not any(row["lost"] for row in moves["facility_protected"].values()) else "coherence")
        else:
            active = read(lock)["chosen"]
        record = dict(chosen=active, points=points, by_day=trends, id_changes=moves,
                      formal_confirmation_scored=False, protocol_sha256=protocol,
                      locked_before_late=True, area_km2=area, reference_ships=n)
        if not calibration:
            record["lock_sha256"] = sha256(lock.read_bytes()).hexdigest()
        r.engine.save(output / name, record)
        print(phase, active, {tag: (p["tp"],p["fp"]) for tag,p in points.items()}, flush=True)

    with TemporaryDirectory(prefix="west_facility_held_parent_", dir=data) as scratch:
        directory = Path(scratch)
        src["run"](project, data, directory, downstream=observer)
        for name in ("lock.json", "results.json"):
            assert (directory / name).read_bytes() == (COHERENCE / name).read_bytes()


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("project", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    files = ("lock.json", "results.json")
    if any((HERE / name).exists() != args.verify for name in files):
        raise ValueError("Existing receipt does not match execution mode")
    with TemporaryDirectory(prefix="west_facility_held_", dir=args.data) as scratch:
        working = Path(scratch)
        with patch.object(requests, "get", catalogue_get):
            run(args.project, args.data, working)
        for name in files:
            if args.verify:
                assert (working / name).read_bytes() == (HERE / name).read_bytes()
            else:
                (working / name).replace(HERE / name)


if __name__ == "__main__":
    main()
