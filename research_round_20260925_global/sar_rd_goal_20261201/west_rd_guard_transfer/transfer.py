"""Exact 33-column guard transfer on independent ordinary West candidate proposals."""

import argparse
from collections import defaultdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.fft import fft, fftshift

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_joshi_rd_cfar_baseline"))
import cfar


def paired_export(stem, symbol):
    """Keep paired-window helpers out of the legacy evaluator's flat imports."""
    source = PUBLIC / "native_rd_parent_teacher" / (stem + ".py")
    spec = spec_from_file_location("paired_crop_" + stem, source)
    module = module_from_spec(spec)
    path = sys.path[:]
    previous = sys.modules.get("admit")
    try:
        spec.loader.exec_module(module)
        return getattr(module, symbol)
    finally:
        sys.path[:] = path
        if previous is None:
            sys.modules.pop("admit", None)
        else:
            sys.modules["admit"] = previous


relative_db = paired_export("materialize", "relative_db")
guard_scores = paired_export("models", "guard_scores")

RANGE = np.arange(-16, 17)
PULSES = 128
HALF = PULSES // 2
ARM_NAMES = (*cfar.ARMS, "guard_peak_static_vh", "guard_pool3_static_vh",
             "guard_peak_steered_vh", "guard_pool3_steered_vh")
ALL_RANKS = ("original", *ARM_NAMES)
DAYS = ("20200719", "20200724", "20200824", "20200910")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def score_windows(samples):
    """Match the measured paired-crop preprocessing before the published score."""
    tapered = samples.astype(np.complex128) * np.hanning(PULSES)[None, :, None]
    spectra = fftshift(fft(tapered, axis=1, norm="ortho"), axes=1)
    power = np.square(np.abs(spectra))
    normalized = np.stack([relative_db(row) for row in power])
    return guard_scores(normalized).T


def capture_guard(raw, par, xyz, radar, *, steered):
    center, row, col = xyz.T
    time = center.astype(int)[:, None] + np.arange(-HALF, HALF)
    midpoint = center - .5
    geo = par[0]
    result = np.full((len(xyz), 2), np.nan)
    inside_time = (time[:, 0] >= 0) & (time[:, -1] < len(raw))

    if steered:
        ranges = col[:, None] + RANGE
        track, _, _ = radar.phase_coordinates(par, time[:, :, None], row[:, None, None], ranges[:, None, :])
        good = inside_time & np.all((track >= 0) & (track < raw.shape[1] - 1), axis=(1, 2))
        good &= np.all(geo.valid(time[:, :, None], track), axis=(1, 2))
        if not np.any(good):
            return result
        native = track[good]
        left = native.astype(int)
        frac = native - left
        observed = (1 - frac) * raw[time[good, :, None], left] + frac * raw[time[good, :, None], left + 1]
        _, frequency, rate = radar.phase_coordinates(par, midpoint[good, None], row[good, None], ranges[good])
        lag = time[good, :, None] - midpoint[good, None, None]
        phase = lag * (frequency[:, None, :] + .5 * rate[:, None, :] * lag)
        observed *= np.exp(-2j * np.pi * phase)
    else:
        raw_center, _, _ = radar.phase_coordinates(par, midpoint, row, col)
        native = np.floor(raw_center + .5).astype(int)[:, None] + RANGE
        good = inside_time & np.all((native >= 0) & (native < raw.shape[1]), axis=1)
        good &= np.all(geo.valid(time[:, :, None], native[:, None, :]), axis=(1, 2))
        if not np.any(good):
            return result
        observed = raw[time[good, :, None], native[good, None, :]]

    material = np.all(np.isfinite(observed), axis=(1, 2)) & np.any(observed[:, 1:-1] != 0, axis=(1, 2))
    result[np.flatnonzero(good)[material]] = score_windows(observed[material]) if material.any() else np.empty((0, 2))
    return result


def measure(r, data, day, scopes):
    original = {scope: r.engine.original(data, day, scope) for scope in scopes}
    high = {scope: a[a[:, 0] >= r.CUT] for scope, a in original.items()}
    points = np.vstack([obs[:, 1:] for obs in high.values()]).astype(int)
    unique, inv = np.unique(points, axis=0, return_inverse=True)
    values = np.full((len(unique), len(ARM_NAMES)), np.nan)
    if day != DAYS[0]:
        native = r.native
        files, _ = native.radar.raw_paths(day)
        crops, sensors = native.choose_crops(day, unique, files)
        jobs = defaultdict(list)
        for index, (key, xyz, _) in crops.items():
            jobs[key].append((index, xyz))
        for key, rows in jobs.items():
            _, _, vv, vh, _ = files[key]
            vv = np.load(vv, mmap_mode="r", allow_pickle=False)
            vh = np.load(vh, mmap_mode="r", allow_pickle=False)
            par_vv, par_vh = sensors[key]
            for start in range(0, len(rows), 16):
                ix, xyz = map(np.asarray, zip(*rows[start:start + 16]))
                left, left_refs = cfar.take(vv, par_vv, xyz, native)
                right, right_refs = cfar.take(vh, par_vh, xyz, native)
                old = (left_refs >= 12) & (right_refs >= 12) & np.isfinite(left).all(1) & np.isfinite(right).all(1)
                values[ix[old], :4] = .5 * (left[old] + right[old])
                values[ix[old], 4] = right[old, 3]
                for steered, columns in ((False, slice(5, 7)), (True, slice(7, 9))):
                    values[ix, columns] = capture_guard(vh, par_vh, xyz, native.radar, steered=steered)
    old = np.isfinite(values[:, :5]).all(1)
    static = np.isfinite(values[:, 5:7]).all(1)
    steered = np.isfinite(values[:, 7:]).all(1)
    common = old & static & steered
    receipt = dict(unique_high_candidates=len(unique), legacy_known_support=int(old.sum()),
                   static_guard_support=int(static.sum()), steered_guard_support=int(steered.sum()),
                   common_support=int(common.sum()), legacy_minus_static=int((old & ~static).sum()),
                   legacy_minus_steered=int((old & ~steered).sum()))
    print(day, receipt, flush=True)
    bounds = np.cumsum([0, *[len(high[s]) for s in scopes]])
    views = {}
    for scope, start, end in zip(scopes, bounds[:-1], bounds[1:], strict=True):
        ix = inv[start:end]
        np.testing.assert_array_equal(unique[ix], high[scope][:, 1:])
        views[scope] = original[scope], high[scope], values[ix]
    return views, receipt


def rank(r, frames, arm="original", *, whole=False, gate=None):
    marked = {}
    for day, (graph, high, values) in frames.items():
        common = np.isfinite(values).all(1)
        if whole and gate is None:
            marked[day] = graph.mark(high)
        elif whole:
            selected = ~common | (values[:, ARM_NAMES.index(arm)] >= gate)
            marked[day] = graph.mark(high[selected])
        else:
            proposed = high[common].copy()
            if arm != "original":
                proposed[:, 0] = values[common, ARM_NAMES.index(arm)]
            marked[day] = graph.mark(proposed)
    return r.engine.rank_inputs(marked)


def at_hits(r, marks, target, n, area):
    if target <= 0:
        return None
    _, threshold = cfar.prefix_metrics(marks, target)
    return r.engine.earlier_score.snapshot(marks, threshold, n, area)


def calibrate(r, frames, receipts):
    s = r.engine.earlier_score
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    baseline = s.snapshot(rank(r, frames, whole=True), r.CUT, n, area)
    floor_early = {day: value["tp"] for day, value in baseline["days"].items()}
    assert floor_early == {"20200719": 22, "20200724": 49}
    visible = s.snapshot(rank(r, frames), r.CUT, n, area)["tp"]
    assert visible > 0
    conditions, veto = {}, {}
    for arm in ALL_RANKS:
        marks = rank(r, frames, arm)
        conditions[arm] = at_hits(r, marks, ceil(.8 * visible), n, area)
        kept = dict(cut=None, point=baseline)
        if arm != "original":
            scores = np.concatenate([x[np.isfinite(x).all(1), ARM_NAMES.index(arm)]
                                     for _, _, x in frames.values()])
            for gate in np.unique(np.quantile(scores, np.linspace(0, 1, 21))):
                mark = rank(r, frames, arm, whole=True, gate=gate)
                point = s.snapshot(mark, r.CUT, n, area)
                enough = all(point["days"][day].get("tp", 0) >= needed for day, needed in floor_early.items())
                if enough and point["fp"] < kept["point"]["fp"]:
                    kept = dict(cut=float(gate), point=point)
        veto[arm] = kept
    return dict(protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"), script_sha256=digest(Path(__file__)),
                source_guard_sha256=digest(PUBLIC / "native_rd_parent_teacher/models.py"),
                source_preprocessing_sha256=digest(PUBLIC / "native_rd_parent_teacher/materialize.py"),
                comparison_sha256=digest(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py"),
                early_measurement=receipts, early_target=ceil(.8 * visible), early_common_reachable=visible,
                full_score_threshold=r.CUT, per_day_min_hits=floor_early, locked_conditional=conditions,
                locked_full_veto=veto, late_references_read_before_lock=False)


def summarize(r, frames, lock, n, area):
    s = r.engine.earlier_score
    base = s.snapshot(rank(r, frames, whole=True), r.CUT, n, area)
    old = rank(r, frames)
    visible = s.snapshot(old, s.summarize(old, n, area)["all"], n, area)
    targets = {"60pct_shared": ceil(.6 * visible["tp"]), "70pct_shared": ceil(.7 * visible["tp"]),
               "80pct_shared": ceil(.8 * visible["tp"]), "90pct_shared": ceil(.9 * visible["tp"]),
               "100_ships": 100}
    table = {}
    for arm in ALL_RANKS:
        marks = old if arm == "original" else rank(r, frames, arm)
        cuts = s.summarize(marks, n, area)
        snapshot = lambda cut: s.snapshot(marks, cut, n, area)
        table[arm] = dict(common_candidate_ap=cfar.prefix_metrics(marks, 1)[0],
                          july_locked=snapshot(lock["locked_conditional"][arm]["threshold"]),
                          same_hit_dev={key: at_hits(r, marks, count, n, area) for key, count in targets.items()},
                          low_area_budget_dev=snapshot(cuts["area"]),
                          area_plus_precision90_dev=snapshot(cuts["area_precision90"]),
                          all_supported=snapshot(cuts["all"]),
                          whole_scope_july_veto=s.snapshot(rank(r, frames, arm, whole=True,
                                                               gate=lock["locked_full_veto"][arm]["cut"]),
                                                            r.CUT, n, area))
    return dict(area_km2=area, ship_references=n, shared_pool_roles=visible, common_support={
        d: int(np.isfinite(x).all(1).sum()) for d, (_, _, x) in frames.items()}, targets=targets,
        original_full_high=base, values=table)


def evaluate(data, project, folder):
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    if (*r.wind["EARLY"], *r.wind["LATE"]) != DAYS:
        raise ValueError("ordinary protocol dates changed")
    early, receipts = {}, {}
    for day in DAYS[:2]:
        pack, receipts[day] = measure(r, data, day, ("full",))
        early[day] = cfar.attach(r, data, project, day, "full", pack["full"], True)
    lock = calibrate(r, early, receipts)
    r.engine.save(folder / "lock.json", lock)
    lock_digest = digest(folder / "lock.json")
    print("July lock", lock_digest, lock["early_target"], flush=True)
    late, receipts = {}, {}
    for day in DAYS[2:]:
        late[day], receipts[day] = measure(r, data, day, tuple(r.engine.SCOPES))
    result = {}
    for scope, (area, ships) in r.engine.SCOPES.items():
        frames = {day: cfar.attach(r, data, project, day, scope, pack[scope], False) for day, pack in late.items()}
        result[scope] = summarize(r, frames, lock, ships, area)
        print(scope, result[scope]["common_support"], result[scope]["shared_pool_roles"]["tp"], flush=True)
    if digest(folder / "lock.json") != lock_digest:
        raise ValueError("July lock changed during late scoring")
    base = result["full"]["original_full_high"]
    assert (base["tp"], base["fp"]) == (136, 631)
    r.engine.save(folder / "results.json", dict(lock_sha256=lock_digest, late_measurements=receipts,
        results=result, orig_candidates_changed=False, formal_confirmation_scored=False,
        per_candidate_cache_written=False, downloaded_data=False))
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    sys.path[:0] = [str(args.project / p) for p in ("tools_local", "power_rd_projection", "")]
    if args.verify:
        with TemporaryDirectory(prefix="rd_guard_transfer_verify_") as work:
            stage = Path(work)
            r = evaluate(args.data, args.project, stage)
            names = ("lock.json", "results.json")
            assert all((stage / p).read_bytes() == (HERE / p).read_bytes() for p in names)
            r.engine.save(HERE / "verification.json", {"byte_exact": True,
                "sha256": {name: digest(stage / name) for name in names}, "formal_scored": False})
    else:
        assert not (HERE / "lock.json").exists()
        evaluate(args.data, args.project, HERE)


if __name__ == "__main__":
    main()
