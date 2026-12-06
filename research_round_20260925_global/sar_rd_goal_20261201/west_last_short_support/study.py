"""Check whether the six remaining ordinary high-score alerts have real alternate pulses."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PARENT = PUBLIC / "west_short_vh_parent_support"
SHARED = PUBLIC / "west_native_pulse_influence"
STACK = PUBLIC / "west_existing_gate_stack"
FILES = ("lock.json", "results.json")
BANDS = (0, 3, 8, 16)
MAX_SHIFT = BANDS[-1]
WINDOW = 8


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def gaps(geo, raw, center, x, shift):
    """Every sample must be recorded, SAFE-valid and from the selected physical column."""
    t = center[:, None, None] + np.arange(-shift, shift + 1)[None, :, None] + np.arange(-4, 4)
    inside = (t[..., 0] >= 0) & (t[..., -1] < len(raw)) & (x[:, None] >= 0) & (x[:, None] < raw.shape[1])
    admissible = np.zeros_like(inside)
    support = np.zeros_like(inside)
    rid, wid = np.where(inside)
    t0, x0 = t[rid, wid], x[rid, None]
    rr, cc = geo.focused(t0, x0)
    row = np.rint(rr).astype(int) + geo.burst_row - 1
    col = np.rint(cc).astype(int) + geo.first_sample - 1
    lo, hi = geo.first_valid, geo.last_valid
    slot = np.clip(row, 0, len(lo) - 1)
    all_valid = ((row >= 0) & (row < len(lo)) & (lo[slot] >= 0)
                 & (col >= lo[slot]) & (col <= hi[slot])).all(axis=1)
    admissible[rid, wid] = all_valid
    rid, wid = rid[all_valid], wid[all_valid]
    signal = raw[t[rid, wid], x[rid, None]]
    halves = signal.reshape(len(signal), 2, WINDOW // 2)
    enough = np.isfinite(signal).all(axis=1) & (np.abs(halves[:, :, 1:-1]) > 0).any(axis=2).all(axis=1)
    support[rid[enough], wid[enough]] = True
    return inside, admissible, support


def vv_chips(nested, day, xy, lon, lat, zone, wanted, world):
    files, _ = nested.raw_paths(day)
    tree = cKDTree(xy)
    if not files:
        raise ValueError("No verified ordinary paired VV data")
    for _, n, vv, _, metadata in files.values():
        info = ElementTree.parse(metadata).getroot()
        if info.findtext("SARData/SARProduct") != wanted:
            continue
        param = nested.sensor_parameters(info, nested.SAFE[0], n)
        geo = param[0]
        corner = world(geo.longitudes, geo.latitudes, zone)
        mid = corner.mean(axis=0)
        extent = np.linalg.norm(corner - mid, axis=1).max() + 100.
        ids = np.asarray(tree.query_ball_point(mid, extent), dtype=int)
        if not len(ids):
            continue
        row, col = nested.inverse_bilinear(geo, lat[ids], lon[ids])
        admitted = (row >= 0) & (row <= 511) & (col >= 0) & (col <= 511)
        ids, row, col = ids[admitted], row[admitted], col[admitted]
        if len(ids):
            center = np.rint(geo.pulse(row) + .5).astype(int)
            x = np.rint(nested.phase_coordinates(param, center - .5, row, col)[0]).astype(int)
            raw = np.load(vv, mmap_mode="r", allow_pickle=False)
            assert raw.shape == (n, 512) and raw.dtype == np.complex64
            yield raw, geo, ids, row, center, x


def collect(chips, size):
    seen = np.zeros(size, dtype=bool)
    reachable = np.zeros((size, 2 * MAX_SHIFT + 1, 3), dtype=bool)
    for raw, geo, ids, _, center, x in chips:
        seen[ids] = True
        reachable[ids] |= np.stack(gaps(geo, raw, center, x, MAX_SHIFT), axis=-1)
    return seen, reachable


def summaries(chips, size):
    seen, admission = collect(chips, size)
    d = np.arange(-MAX_SHIFT, MAX_SHIFT+1)
    eligible = admission[:, :, 2]
    capacities = {str(w): eligible[:, abs(d) <= w].any(1) for w in BANDS}
    failures = {}
    available = eligible.any(1)
    failures["no_covering_chip"] = int((~seen).sum())
    failures["file_bounds"] = int((seen & ~admission[:, :, 0].any(1)).sum())
    failures["parent_valid_sample_mask"] = int((admission[:, :, 0].any(1) & ~admission[:, :, 1].any(1)).sum())
    failures["absent_or_invalid_waveform_values"] = int((admission[:, :, 1].any(1) & ~available).sum())
    nearest = np.min(np.where(eligible, abs(d), MAX_SHIFT+1), axis=1)
    return capacities, dict(
        recovered={w: int(v.sum()) for w, v in capacities.items()},
        failures_at_full_offset=failures,
        nearest_absolute_shift_histogram=dict(Counter(int(w) for w in nearest[available])),
        validated_same_bin_without_padding=True,
    )


def missing_by_role(graph, high):
    rows = graph.mark(high)
    labels = {m[3]: m[1] for m in rows}
    ids = [graph.order[tuple(c[1:])] for c in high]
    roles = np.asarray([labels[ix] for ix in ids])
    can_remove = np.asarray([not graph.neighbors[ix][0] and graph.neighbors[ix][1] in ("explicit_nonship", "unmatched")
                             for ix in ids])
    return rows, roles, can_remove


def assess(day, missing, reader, r, project, data):
    size = len(missing)
    if not size:
        return {}, {}
    if day not in r.native.radar.DAYS:
        raise ValueError("No ordinary paired VV source registered for this day")
    xy, lon, lat, zone = reader["ground_positions"](r, project, data, day, missing[:, 1:].astype(int))
    source = reader["BASE"].source_dir(project, day)
    meta = sorted(source.glob("DB_OPENSAR_VD_*.xml"))
    products = {ElementTree.parse(f).getroot().findtext("SARData/SARProduct") for f in meta}
    assert len(products) == 1
    product = products.pop()
    vh = reader["chip_centers"](r, source, day, xy, lon, lat, zone, expected_product=product)
    vv = vv_chips(r.native.radar, day, xy, lon, lat, zone, product, reader["utm"])
    result, receipts = {}, {}
    for pol, chips in (("vh", vh), ("vv", vv)):
        result[pol], receipts[pol] = summaries(chips, size)
    assert not result["vh"]["0"].any()
    return result, receipts


def observe(folder, previous, common, project, data, phase, r, cfar, frames, cuts, n, area):
    early = phase == "calibration"
    prior_file = PARENT / FILES[not early]
    prior = read(prior_file)
    cut = cuts["stacked"]
    old, restored, records = {}, {}, {}
    scopes = ("baseline_8", "vh_anchor_inside", "vh_shift_8", "vh_shift_16",
              "either_center", "either_anchor_inside", "either_shift_8", "either_shift_16")
    outcomes = {s: {} for s in scopes}
    for day, (graph, source, flags) in frames.items():
        a = source["stacked"]
        high = a[(a[:, 0] >= cut) & ~flags["either"]]
        masks = previous["support"](common, r, project, data, day, high)
        window_union = masks[:, :3, :].any(axis=(1, 2)) | masks[:, 3, 1]
        original, role, removable = missing_by_role(graph, high)
        now = dict(Counter(role[window_union].tolist()))
        assert now == prior["support"][day]["8"]["parent_with_original_cum"]
        missing = ~window_union
        gap = high[missing]
        old[day] = original
        restored[day] = dict(total=len(high), by_role_missing_before=dict(Counter(role[missing])),
                             previously_measured=len(high)-len(gap))
        coverage = {s: window_union.copy() for s in scopes}
        measured, receipts = assess(day, gap, common["reader"](), r, project, data)
        if len(gap):
            vh, vv = measured["vh"], measured["vv"]
            combinations = (vh["3"], vh["8"], vh["16"], vv["0"], vh["3"] | vv["3"],
                            vh["8"] | vv["8"], vh["16"] | vv["16"])
            restored[day]["by_pol"] = receipts
            for name, recovered in zip(scopes[1:], combinations, strict=True):
                coverage[name][missing] = recovered
        records[day] = {s: dict(Counter(role[m].tolist())) for s, m in coverage.items()}
        for name, measured_mask in coverage.items():
            outcomes[name][day] = graph.mark(high[~(measured_mask & removable)])
        print(phase, day, restored[day], flush=True)
    score = common["score"]
    base = score(r, cfar, old, old, cut, n, area)
    assert base == prior["baseline"]
    upper = {s: score(r, cfar, marking, old, cut, n, area) for s, marking in outcomes.items()}
    assert upper["baseline_8"] == prior["ideal_parent_and_original"]["8"]
    results = dict(baseline=base, missing_support=restored, covered_by_role=records,
                   ideal_after_removing_observed_nonship_edges_only=upper,
                   protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
                   parent_result_sha256=digest(prior_file), official_confirmation_scored=False)
    if not early:
        results["lock_sha256"] = digest(folder / FILES[0])
    r.engine.save(folder / FILES[not early], results)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    params = parser.parse_args()
    if any((HERE / name).exists() != params.verify for name in FILES):
        raise FileExistsError("Check ordinary historical evidence")
    runner = runpy.run_path(str(STACK / "study.py"))["run"]
    previous = runpy.run_path(str(PARENT / "study.py"))
    common = runpy.run_path(str(SHARED / "study.py"))
    with TemporaryDirectory(prefix="west_last_short_support_", dir=params.data) as scratch:
        folder = Path(scratch)
        runner(params.project, params.data, folder, observer=lambda *v: observe(
            folder, previous, common, params.project, params.data, *v))
        for name in FILES:
            path = folder / name
            if params.verify:
                assert path.read_bytes() == (HERE / name).read_bytes()
            else:
                path.replace(HERE / name)
        if params.verify:
            (HERE / "verification.json").write_text(json.dumps(dict(
                byte_exact={name: digest(folder / name) for name in FILES},
                official_confirmation_scored=False), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
